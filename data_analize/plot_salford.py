from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import spectrogram


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/Salford"
OUTPUT = ROOT / "data_analize/results/salford_plots"

FILES = [
    "Ed_3p_10_F15_N_W_dw_ev1_M5.wav",
    "Ed_Fp_10_F15_N_W_dw_ev1_M5.wav",
    "Ed_M3_10_F15_N_E_dw_ev1_M5.wav",
    "Ed_Yn_10_F15_Y_W_dw_ev1_M5.wav",
    "Ed_M3_10_H00_N_C_nw_ev1_M5.wav",
]


def plot_file(path):
    signal, rate = sf.read(path, dtype="float64", always_2d=True)
    if signal.shape[1] != 1:
        raise ValueError(f"Ожидалась монозапись: {path.name}")

    signal = signal[:, 0]
    if len(signal) == 0 or not np.isfinite(signal).all():
        raise ValueError(f"Пустой или некорректный сигнал: {path.name}")

    duration = len(signal) / rate

    # Огибающая минимум–максимум: сохраняем пики при уменьшении
    # числа отображаемых точек. Само аудио не изменяем.
    block = max(1, rate // 200)
    starts = np.arange(0, len(signal), block)
    ends = np.minimum(starts + block, len(signal))
    times = (starts + ends) / (2 * rate)
    lower = np.minimum.reduceat(signal, starts)
    upper = np.maximum.reduceat(signal, starts)

    # RMS в неперекрывающихся секундных интервалах.
    rms_starts = np.arange(0, len(signal), rate)
    rms_ends = np.minimum(rms_starts + rate, len(signal))
    rms_times = (rms_starts + rms_ends) / (2 * rate)
    rms = np.sqrt(
        np.add.reduceat(signal ** 2, rms_starts)
        / (rms_ends - rms_starts)
    )

    # Спектрограмма: окно 40 мс, шаг 10 мс.
    window_size = min(round(0.040 * rate), len(signal))
    hop = min(round(0.010 * rate), window_size)
    frequencies, spec_times, power = spectrogram(
        signal,
        fs=rate,
        window="hann",
        nperseg=window_size,
        noverlap=window_size - hop,
        detrend=False,
        scaling="density",
        mode="psd",
    )

    # Ограничиваем только отображаемый диапазон.
    visible = frequencies <= min(8000, rate / 2)
    power = power[visible]
    reference = max(float(power.max()), np.finfo(float).tiny)
    relative_db = 10 * np.log10(
        np.maximum(power / reference, 1e-8)
    )

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 9), sharex=True,
        layout="constrained",
    )
    fig.suptitle(path.name, fontsize=11)

    axes[0].fill_between(
        times, lower, upper, color="steelblue", linewidth=0
    )
    axes[0].set_title("Огибающая сигнала")
    axes[0].set_ylabel("Амплитуда\nв единицах WAV")
    axes[0].grid(alpha=0.25)

    axes[1].plot(rms_times, rms, marker="o", markersize=3)
    axes[1].set_title("RMS по секундным интервалам")
    axes[1].set_ylabel("RMS")
    axes[1].set_ylim(bottom=0)
    axes[1].grid(alpha=0.25)

    image = axes[2].pcolormesh(
        spec_times,
        frequencies[visible] / 1000,
        relative_db,
        shading="auto",
        cmap="magma",
        vmin=-70,
        vmax=0,
    )
    axes[2].set_title("Спектрограмма: отображение до 8 кГц")
    axes[2].set_ylabel("Частота, кГц")
    axes[2].set_xlabel("Время, с")
    fig.colorbar(
        image, ax=axes[2],
        label="дБ относительно максимума показанного спектра",
    )

    axes[2].set_xlim(0, duration)
    destination = OUTPUT / f"{path.stem}.png"
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    print(destination.relative_to(ROOT))


def main():
    missing = [name for name in FILES if not (DATA / name).is_file()]
    if missing:
        raise FileNotFoundError("Не найдены файлы: " + ", ".join(missing))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        plot_file(DATA / name)


if __name__ == "__main__":
    main()
