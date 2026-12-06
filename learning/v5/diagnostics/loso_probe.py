"""Кросс-валидация по сериям (план 03_loso): честная метрика на незнакомой серии.

Прогоны learning/v5/runs/loso_* обучены без серии проверки (data.fold). Для
каждого прогона считаются:
* метрика протокола на отложенной серии — дрон против фона ESC-50 (из summary.json,
  поле fold);
* честная метрика — AUC «окна дрона отложенной серии против окон без дрона той же
  серии» (пробник), по вероятностям из scores.npz.

Окна без дрона есть только у серий с частичными интервалами; у серий с дроном на
всю запись (зависания) честная метрика неприменима — в таблицу они не попадают.
Серии с девятью окнами дают грубую оценку: в таблице есть число окон.

Запуск из корня проекта: .venv-gpu/bin/python learning/v5/diagnostics/loso_probe.py
Результат: learning/v5/results/loso_probe.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent          # learning/v5/diagnostics
V5 = HERE.parent
sys.path.insert(0, str(V5.parent / "v3"))

import data  # noqa: E402
import metrics  # noqa: E402


OUT = V5 / "results" / "loso_probe.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(V5 / "runs"))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    rows = data.load_manifest()
    probe_rows = data.load_probe(rows)
    series_of = np.array([data.series_of(row) for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    probe_series = np.array([data.series_of(row) for row in probe_rows])

    table = []
    for run_dir in sorted(Path(args.runs).glob("loso_*")):
        for seed_dir in sorted(run_dir.glob("seed*")):
            if not (seed_dir / "summary.json").exists():
                continue   # оборванный seed
            summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
            protocol = json.loads((seed_dir / "protocol.json").read_text(encoding="utf-8"))
            holdout = protocol["config"]["data"]["fold"]["holdout"]
            if len(holdout) != 1:
                raise SystemExit(f"{seed_dir}: ожидалась одна отложенная серия, получено {holdout}")
            drone = np.flatnonzero((series_of == holdout[0]) & is_drone)
            probe = np.flatnonzero(probe_series == holdout[0])
            with np.load(seed_dir / "scores.npz") as scores:
                probabilities, probe_probabilities = scores["p"], scores["probe_p"]
            fold = summary["fold"]
            table.append({
                "series_run": run_dir.name, "seed": summary["seed"], "holdout": holdout[0],
                "drone_windows": len(drone), "probe_windows": len(probe),
                "fold_f1_vs_esc50": fold["f1"], "fold_roc_auc_vs_esc50": fold["roc_auc"],
                "probe_auc": (metrics.roc_auc(np.r_[np.ones(len(drone)), np.zeros(len(probe))],
                                              np.r_[probabilities[drone], probe_probabilities[probe]])
                              if len(probe) else float("nan")),
                "probe_alarm_share": (float((probe_probabilities[probe] >= summary["threshold"]).mean())
                                      if len(probe) else float("nan")),
            })
    if not table:
        raise SystemExit("Готовых прогонов loso_* не найдено")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"{len(table)} прогонов → {out.relative_to(V5.parent)}")
    for row in table:
        print(f"  {row['series_run']:34s} seed {row['seed']:>5}: F1 против ESC-50 {row['fold_f1_vs_esc50']:.3f}, "
              f"пробник {row['probe_windows']:3d} окон — AUC {row['probe_auc']:.3f}, "
              f"тревоги {100 * row['probe_alarm_share']:.0f} %")


if __name__ == "__main__":
    main()
