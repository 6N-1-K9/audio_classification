"""Где сидит энергия окон: доли по полосам частот для источников и режимов полёта.

Зачем: базовые модели принимают за дрона 100 % окон Salford без дрона. Таблица
показывает механизм: в записях Salford почти вся энергия секундного окна лежит
ниже 20 Гц (гул/ветер на измерительных микрофонах), в клипах ESC-50 её нет.
Доля — отношение энергии полосы к полной энергии окна (БПФ с окном Ханна),
приводятся медиана по окнам группы.

Запуск из корня проекта: .venv-gpu/bin/python learning/v3/diagnostics/low_frequency.py
Результат: learning/v3/results/low_frequency_bands.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent          # learning/v3/diagnostics
V3 = HERE.parent
sys.path.insert(0, str(V3))

import data  # noqa: E402


OUT = V3 / "results" / "low_frequency_bands.csv"
RATE = data.SAMPLE_RATE
EDGES = (0, 20, 50, 100, 150, 300, 1000, 4000, 8001)
BANDS = [f"{low}-{high}" for low, high in zip(EDGES[:-1], EDGES[1:])]


def band_shares(windows):
    """(окна, полосы) — доля энергии окна в каждой полосе."""
    samples = windows.astype(np.float64) * np.hanning(windows.shape[1])
    spectrum = np.abs(np.fft.rfft(samples, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(windows.shape[1], 1 / RATE)
    total = spectrum.sum(axis=1)
    return np.stack([spectrum[:, (frequencies >= low) & (frequencies < high)].sum(axis=1) / total
                     for low, high in zip(EDGES[:-1], EDGES[1:])], axis=1)


def groups(store):
    """Группы окон: (имя, массив окон)."""
    rows = store.rows
    labels = np.array([row["label"] for row in rows])
    is_hover = np.array(["_H00_" in row["group_id"] for row in rows])
    is_flyby = np.array(["_F15_" in row["group_id"] for row in rows])
    table = [
        ("Salford, дрон: пролёты", (labels == "drone") & is_flyby),
        ("Salford, дрон: зависание 3p", (labels == "drone") & is_hover
         & np.array(["_3p_" in row["group_id"] for row in rows])),
        ("Salford, дрон: зависание Yn", (labels == "drone") & is_hover
         & np.array(["_Yn_" in row["group_id"] for row in rows])),
        ("Salford, дрон: зависание M3", (labels == "drone") & is_hover
         & np.array(["_M3_" in row["group_id"] for row in rows])),
        ("ESC-50, фон", labels == "no_drone"),
    ]
    return [(name, store.windows[mask]) for name, mask in table] + [
        ("Salford, без дрона (пробник)", store.probe_windows)]


def main():
    store = data.Store()
    table = []
    for name, windows in groups(store):
        shares = band_shares(windows)
        row = {"group": name, "windows": len(windows)}
        for index, band in enumerate(BANDS):
            row[f"median_{band}"] = float(np.median(shares[:, index]))
            row[f"p95_{band}"] = float(np.percentile(shares[:, index], 95))
        table.append(row)
        print(f"{name:32s} окон {len(windows):5d}: "
              + " ".join(f"{band} Гц — {100 * row[f'median_{band}']:6.2f} %" for band in BANDS))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"готово → {OUT.relative_to(V3)}")


if __name__ == "__main__":
    main()
