import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import spectrogram


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/Salford"
RESULTS = ROOT / "data_analize/results"
AUDIT = RESULTS / "salford_signal_audit.csv"
PLOTS = RESULTS / "salford_band_plots"

BANDS = [
    ("0_200", 0, 200),
    ("200_1000", 200, 1000),
    ("1000_4000", 1000, 4000),
    ("4000_8000", 4000, 8000),
    ("8000_nyquist", 8000, None),
]

EXAMPLES = {
    "Ed_3p_10_F15_N_W_dw_ev1_M5.wav",
    "Ed_Fp_10_F15_N_W_dw_ev1_M5.wav",
    "Ed_M3_10_F15_N_E_dw_ev1_M5.wav",
    "Ed_Yn_10_F15_Y_W_dw_ev1_M5.wav",
    "Ed_M3_10_H00_N_C_nw_ev1_M5.wav",
}


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_files():
    selected = []
    seen = set()
    skipped = 0

    with AUDIT.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["role"] != "audio":
                continue
            if row["error"] or int(row["nonfinite_samples"]) != 0:
                continue
            if not row["signal_sha256"]:
                raise ValueError(f"Нет хеша: {row['file']}")

            key = (
                row["sample_rate"], row["channels"],
                row["frames"], row["signal_sha256"],
            )
            if key in seen:
                skipped += 1
                continue

            seen.add(key)
            selected.append(DATA / row["file"])

    print(f"Выбрано основных файлов: {len(selected)}")
    print(f"Пропущено полных дублей: {skipped}")
    return selected


def analyze(path):
    signal, rate = sf.read(path, dtype="float64", always_2d=True)
    if signal.shape[1] != 1:
        raise ValueError(f"Ожидалась монозапись: {path.name}")
    signal = signal[:, 0]

    if not len(signal) or not np.isfinite(signal).all():
        raise ValueError(f"Некорректный сигнал: {path.name}")

    # PSD: окно 40 мс, шаг 20 мс. Аудио не фильтруется.
    size = min(round(rate * 0.040), len(signal))
    frequencies, times, psd = spectrogram(
        signal,
        fs=rate,
        window="hann",
        nperseg=size,
        noverlap=size // 2,
        detrend=False,
        scaling="density",
        mode="psd",
    )
    df = frequencies[1] - frequencies[0]

    # Интеграл PSD по диапазону даёт оценку мощности.
    # Диапазоны не пересекаются и вместе покрывают весь спектр.
    band_power = {}
    for name, low, high in BANDS:
        mask = frequencies >= low
        if high is not None:
            mask &= frequencies < high
        band_power[name] = psd[mask].sum(axis=0) * df

    rows = []
    for start in range(0, len(signal), rate):
        end = min(start + rate, len(signal))
        begin_s, end_s = start / rate, end / rate
        selected = (times >= begin_s) & (times < end_s)

        if not selected.any():
            continue

        row = {
            "file": path.name,
            "start_s": begin_s,
            "end_s": end_s,
            "full_rms": float(np.sqrt(np.mean(signal[start:end] ** 2))),
        }
        for name, _, _ in BANDS:
            row[f"rms_{name}"] = float(
                np.sqrt(band_power[name][selected].mean())
            )
        rows.append(row)

    total_power = sum(
        float(power.mean()) for power in band_power.values()
    )
    summary = {
        "file": path.name,
        "duration_s": len(signal) / rate,
        "low_band_power_fraction": (
            float(band_power["0_200"].mean()) / total_power
            if total_power > 0 else 0.0
        ),
    }
    for name, _, _ in BANDS:
        values = np.array([row[f"rms_{name}"] for row in rows])
        summary[f"median_rms_{name}"] = float(np.median(values))
        summary[f"max_rms_{name}"] = float(values.max())

    return rows, summary


def plot(path, rows):
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    times = [(row["start_s"] + row["end_s"]) / 2 for row in rows]

    for name, low, high in BANDS:
        label = f"{low}–{high} Гц" if high else f"выше {low} Гц"
        values = [max(row[f"rms_{name}"], 1e-15) for row in rows]
        ax.plot(times, values, marker=".", label=label)

    ax.set(
        title=path.name,
        xlabel="Время, с",
        ylabel="Оценка RMS по диапазонам, единицы WAV",
        yscale="log",
    )
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.savefig(PLOTS / f"{path.stem}.png", dpi=150)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    files = select_files()
    if not files:
        raise SystemExit("Нет файлов для анализа.")

    all_rows = []
    summaries = []

    for index, path in enumerate(files, start=1):
        rows, summary = analyze(path)
        all_rows.extend(rows)
        summaries.append(summary)

        if path.name in EXAMPLES:
            plot(path, rows)
            share = summary["low_band_power_fraction"]
            print(f"{path.name}: доля мощности 0–200 Гц = {share:.1%}")

        if index % 25 == 0 or index == len(files):
            print(f"Обработано: {index}/{len(files)}")

    save_csv(RESULTS / "salford_bands_seconds.csv", all_rows)
    save_csv(RESULTS / "salford_bands_summary.csv", summaries)
    print("\nТаблицы сохранены в data_analize/results/")
    print("Графики: data_analize/results/salford_band_plots/")


if __name__ == "__main__":
    main()
