"""События-зависания по микрофонам: уровень, доля низких частот и пропуски моделей.

В отчёте 04 пропуски на val и test сидели на зависании дрона M3, причём на
отдельных микрофонах (M4, M5). Здесь для каждого события-зависания × микрофон
считаются: медианный уровень окна, медианная доля энергии ниже 150 Гц и доля
пропусков базовых моделей (среднее по seed). Так видно, чем трудные микрофоны
отличаются от лёгких, и как на них выглядят окна без дрона (пробник).

Запуск из корня проекта: .venv-gpu/bin/python learning/v3/diagnostics/hover_mics.py
Результат: learning/v3/results/hover_mics.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent          # learning/v3/diagnostics
V3 = HERE.parent
sys.path.insert(0, str(V3))

import data  # noqa: E402


OUT = V3 / "results" / "hover_mics.csv"
RUNS = V3 / "runs"
MODELS = ("base_1d", "base_2d", "base_crnn")
SEEDS = (42, 7, 123, 2024, 31337)
LOW_HZ = 150
RATE = data.SAMPLE_RATE


def level_db(windows):
    """Медианный уровень каждого окна, dBFS."""
    power = (windows.astype(np.float64) ** 2).mean(axis=1)
    return 20 * np.log10(np.sqrt(power) + 1e-12)


def low_share(windows):
    """Доля энергии окна ниже LOW_HZ (по БПФ всего окна)."""
    spectrum = np.abs(np.fft.rfft(windows.astype(np.float64), axis=1)) ** 2
    frequencies = np.fft.rfftfreq(RATE, 1 / RATE)
    return spectrum[:, frequencies < LOW_HZ].sum(axis=1) / spectrum.sum(axis=1)


def miss_rate(model, rows):
    """Доля прогонов (по seed), в которых окно не распознано: массив по строкам манифеста."""
    misses = np.zeros(len(rows))
    for seed in SEEDS:
        seed_dir = RUNS / model / f"seed{seed}"
        if not (seed_dir / "summary.json").exists():
            return None
        summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
        with np.load(seed_dir / "scores.npz") as scores:
            misses += scores["p"].astype(np.float64) < summary["threshold"]
    return misses / len(SEEDS)


def main():
    store = data.Store()
    rows = store.rows
    levels = level_db(store.windows)
    shares = low_share(store.windows)
    misses = {model: miss_rate(model, rows) for model in MODELS}
    events = np.array([data.event_of(row) for row in rows])
    mics = np.array([row["mic"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])

    train_drone = np.array([row["split"] == "train" for row in rows]) & is_drone
    probe_levels = level_db(store.probe_windows)
    probe_shares = low_share(store.probe_windows)
    print(f"уровень, dBFS: train-дрон медиана {np.median(levels[train_drone]):.1f} "
          f"(5–95 %: {np.percentile(levels[train_drone], 5):.1f}…{np.percentile(levels[train_drone], 95):.1f}); "
          f"пробник медиана {np.median(probe_levels):.1f}")
    print(f"доля энергии ниже {LOW_HZ} Гц: train-дрон медиана {np.median(shares[train_drone]):.3f}; "
          f"пробник медиана {np.median(probe_shares):.3f}")

    table = []
    for event in sorted(set(events[is_drone])):
        if "_H00_" not in event:
            continue
        for mic in sorted(set(mics[events == event])):
            mask = (events == event) & (mics == mic)
            row = {"event": event, "mic": mic, "split": rows[int(np.flatnonzero(mask)[0])]["split"],
                   "windows": int(mask.sum()), "level_db": float(np.median(levels[mask])),
                   "low_share": float(np.median(shares[mask]))}
            for model in MODELS:
                row[f"miss_{model}"] = (float(np.nanmean(misses[model][mask]))
                                        if misses[model] is not None else None)
            table.append(row)
            print(f"  {event} {mic}: уровень {row['level_db']:6.1f} дБ, НЧ-доля {row['low_share']:.3f}, "
                  + ", ".join(f"{model} {row[f'miss_{model}']:.2f}" for model in MODELS))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"готово → {OUT.relative_to(V3)}")


if __name__ == "__main__":
    main()
