"""Reproduce the figures and measurements for experiment 1."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, find_peaks, get_window

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
WINDOWS = ("boxcar", "hann", "hamming")
NFFT = 4096
SEGMENTS = {
    "see": (("s", 0.010, 0.100), ("i", 0.100, 0.405)),
    "zee": (("z", 0.010, 0.130), ("i", 0.130, 0.440)),
}


def db(amplitude):
    return 20 * np.log10(np.maximum(amplitude, 1e-8))


def read_sample(word):
    rate, pcm = wavfile.read(ROOT / "data" / f"{word}.wav")
    return rate, pcm.astype(float) / 32768


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.png", dpi=150)
    plt.close(figure)


def plot_windows(rate, samples):
    size = round(0.025 * rate)
    start = round(0.170 * rate)
    frame = samples[start : start + size]
    time = 1000 * np.arange(size) / rate
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for name in WINDOWS:
        window = get_window(name, size, fftbins=False)
        response = np.abs(np.fft.rfft(window, n=65536)) / window.sum()
        first_null = find_peaks(-response)[0][0]
        width = 2 * first_null * rate / 65536
        sidelobe = db(response[first_null:].max())
        print(f"{name}: main-lobe={width:.1f} Hz, max sidelobe={sidelobe:.1f} dB")
        axes[0, 0].plot(time, window, label=name)
        axes[0, 1].plot(np.fft.rfftfreq(65536, 1 / rate), db(response), label=name)
        axes[1, 0].plot(time, frame * window, label=name)
        spectrum = np.abs(np.fft.rfft(frame * window, n=NFFT)) / window.sum()
        axes[1, 1].plot(np.fft.rfftfreq(NFFT, 1 / rate), db(spectrum), label=name)
    axes[0, 0].set(title="Window coefficients", xlabel="Time (ms)")
    axes[0, 1].set(title="Window frequency response", xlabel="Frequency (Hz)",
                   ylabel="Relative magnitude (dB)", xlim=(0, 550), ylim=(-90, 3))
    axes[1, 0].set(title='Same vowel frame after weighting ("see")', xlabel="Time (ms)",
                   ylabel="Amplitude (FS)")
    axes[1, 1].set(title="Coherent-gain normalized frame spectrum", xlabel="Frequency (Hz)",
                   ylabel="Magnitude (dBFS)", xlim=(0, 4500), ylim=(-95, -15))
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend()
    save(figure, "windows")


def spectrogram(axis, audio, rate, frame_ms, hop_ms):
    size = round(rate * frame_ms / 1000)
    hop = round(rate * hop_ms / 1000)
    window = get_window("hann", size, fftbins=False)
    frames = np.lib.stride_tricks.sliding_window_view(audio, size)[::hop]
    spectrum = np.abs(np.fft.rfft(frames * window, n=NFFT, axis=1)) / window.sum()
    times = (np.arange(len(frames)) * hop + (size - 1) / 2) / rate
    frequencies = np.fft.rfftfreq(NFFT, 1 / rate)
    image = axis.pcolormesh(times, frequencies, db(spectrum.T), shading="auto",
                            cmap="magma", vmin=-78, vmax=-20)
    axis.set(xlim=(0, 0.46), ylim=(0, 10000), ylabel="Frequency (Hz)")
    return image, len(frames)


def plot_frame_settings(rate, audio):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, (length, hop) in zip(axes.flat, ((12, 3), (12, 10), (40, 3), (40, 10))):
        image, count = spectrogram(axis, audio, rate, length, hop)
        axis.set(title=f"Hann {length} ms / hop {hop} ms ({count} frames)", xlabel="Time (s)")
        print(f"frame={length} ms hop={hop} ms frames={count}")
    figure.colorbar(image, ax=axes, label="Magnitude (dBFS)")
    save(figure, "frame_settings")


def segment_metrics(audio, rate):
    centered = audio - np.mean(audio)
    acf = correlate(centered, centered, mode="full")[len(audio) - 1 :]
    periodicity = np.max(acf[round(rate / 350) : round(rate / 70) + 1]) / acf[0]
    zcr = np.mean(np.diff(np.signbit(audio)))
    rms = np.sqrt(np.mean(audio**2))
    return db(rms), zcr, periodicity


def plot_phonemes():
    figure, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    for column, (word, segments) in enumerate(SEGMENTS.items()):
        rate, audio = read_sample(word)
        wave, spec, detail = axes[:, column]
        time = np.arange(len(audio)) / rate
        wave.plot(time, audio, lw=0.65)
        wave.set(title=f'"{word}" waveform', xlim=(0, 0.46), ylim=(-0.8, 0.8),
                 ylabel="Amplitude (FS)")
        image, _ = spectrogram(spec, audio, rate, 25, 5)
        for index, (label, start, end) in enumerate(segments):
            clip = audio[round(start * rate) : round(end * rate)]
            rms, zcr, periodicity = segment_metrics(clip, rate)
            print(f"{word} /{label}/ {(end-start)*1000:.0f} ms: "
                  f"RMS={rms:.1f} dBFS ZCR={zcr:.3f} ACF={periodicity:.3f}")
            color = ("tab:blue", "tab:green")[index]
            wave.axvspan(start, end, color=color, alpha=0.14, label=f"/{label}/")
            for boundary in (start, end):
                spec.axvline(boundary, color="white", lw=0.7, alpha=0.65)
            middle = len(clip) // 2
            zoom = clip[middle : middle + round(0.030 * rate)]
            detail.plot(1000 * np.arange(len(zoom)) / rate, zoom, color=color,
                        label=f"/{label}/", lw=0.8)
        wave.legend(loc="upper right")
        spec.set_xlabel("Time (s)")
        detail.set(title="30 ms excerpts from the two segments", xlabel="Time (ms)",
                   ylabel="Amplitude (FS)", ylim=(-0.8, 0.8))
        detail.legend(loc="upper right")
    figure.colorbar(image, ax=axes[1], label="Magnitude (dBFS)")
    save(figure, "phonemes")


def main():
    FIGURES.mkdir(exist_ok=True)
    rate, audio = read_sample("see")
    plot_windows(rate, audio)
    plot_frame_settings(rate, audio)
    plot_phonemes()


if __name__ == "__main__":
    main()
