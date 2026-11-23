"""Change the pitch and playback speed of a WAV by the same factor."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def read_audio(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, samples = wavfile.read(path)
    if sample_rate <= 0 or samples.size == 0:
        raise ValueError("输入 WAV 必须包含有效的采样率和音频样本")

    audio = samples.astype(np.float64)
    if samples.dtype == np.uint8:
        audio = (audio - 128) / 128
    elif np.issubdtype(samples.dtype, np.signedinteger):
        audio /= -np.iinfo(samples.dtype).min

    if not np.isfinite(audio).all():
        raise ValueError("输入 WAV 包含非有限样本")
    return sample_rate, audio


def change_voice(audio: np.ndarray, speed: Fraction) -> np.ndarray:
    return resample_poly(audio, speed.denominator, speed.numerator, axis=0)


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    # Scale the whole clip only if needed so peaks and stereo balance are preserved.
    peak = max(1.0, np.max(np.abs(audio)))
    return np.rint(audio / peak * 32767).astype(np.int16)


def parse_speed(value: str) -> Fraction:
    try:
        speed = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("倍率须为 0.5 到 2 之间的数") from exc
    if not Fraction(1, 2) <= speed <= 2:
        raise argparse.ArgumentTypeError("倍率须在 0.5 到 2 之间")
    return speed.limit_denominator(100)


def main() -> None:
    parser = argparse.ArgumentParser(description="用重采样实现汤姆猫式变声")
    parser.add_argument("input", type=Path, help="输入 WAV")
    parser.add_argument("output", type=Path, help="输出 WAV")
    parser.add_argument("--speed", type=parse_speed, default=Fraction(3, 2),
                        help="音高和语速倍率，范围 0.5–2，默认 1.5")
    args = parser.parse_args()

    try:
        if args.input.resolve() == args.output.resolve() or (
            args.output.exists() and args.input.samefile(args.output)
        ):
            parser.error("输入和输出必须是不同文件")
        sample_rate, audio = read_audio(args.input)
        changed = change_voice(audio, args.speed)
        wavfile.write(args.output, sample_rate, to_pcm16(changed))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"{sample_rate} Hz | 倍率 {float(args.speed):.4g} | "
          f"{len(audio) / sample_rate:.3f} s → {len(changed) / sample_rate:.3f} s")
    print(f"输出 {args.output}")


if __name__ == "__main__":
    main()
