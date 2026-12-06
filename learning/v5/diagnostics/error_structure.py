"""Структура ошибок готовых прогонов: seed, архитектуры, ансамбли — без нового обучения.

Критерий K3 (learning/v3/README.md): ошибки систематические — одни и те же окна
пропускают разные seed и разные архитектуры — или это шум инициализации. Здесь:
1. сколько окон дрона пропущено всеми seed сразу против ожидения при независимых
   ошибках (при независимости доля пропущенных всеми seed — произведение долей
   по seed);
2. пересечение пропусков между архитектурами (Жаккард по окнам, пропущенным не
   менее чем тремя seed из пяти);
3. помогает ли усреднение вероятностей по seed (ансамбль): случайные ошибки
   ансамбль сглаживает, систематические — нет;
4. где сидят пропуски «все seed»: событие × микрофон.

Вероятности читаются из scores.npz готовых серий (все окна манифеста v2 и
пробник), порог seed — его рабочий порог из summary.json. Датасет и протокол не
меняются. Метрики ансамблей считаются на полных сплитах (все окна дрона и весь
фон сплита), порог — аргмакс F1 на полном val; у одиночного seed — так же,
поэтому различие между строками только в усреднении.

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v5/diagnostics/error_structure.py
        [--runs learning/v3/runs] [--series base_1d:1D-CNN base_2d:2D-CNN base_crnn:CRNN]
Результаты: learning/v5/results/error_structure_{seed,models,ensembles,events}.csv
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


OUT = V5 / "results"
SPLITS = ("val", "test")
DEFAULT_SERIES = ["base_1d:1D CNN", "base_2d:2D CNN", "base_crnn:CRNN"]


def load_series(runs, name):
    """Итоги, вероятности окон манифеста (seed × окно) и пробника (seed × окно) одной серии."""
    folder = runs / name
    if not folder.is_dir():
        raise SystemExit(f"Нет серии {folder}")
    summaries, probabilities, probe = [], [], []
    for seed_dir in sorted(folder.glob("seed*"), key=lambda path: int(path.name[4:])):
        if not (seed_dir / "summary.json").exists():
            continue   # оборванный seed без итогов не учитывается
        summaries.append(json.loads((seed_dir / "summary.json").read_text(encoding="utf-8")))
        with np.load(seed_dir / "scores.npz") as scores:
            probabilities.append(scores["p"].astype(np.float64))
            probe.append(scores["probe_p"].astype(np.float64))
    if len(summaries) < 2:
        raise SystemExit(f"Серия {name}: готовых seed меньше двух ({len(summaries)})")
    return summaries, np.stack(probabilities), np.stack(probe)


def write_csv(path, rows):
    """Таблица в csv; пустой список — ошибка (тихий пустой файл скрыл бы сбой расчёта)."""
    if not rows:
        raise SystemExit(f"Пустая таблица для {path.name}: расчёт не удался")
    keys = list(rows[0])
    for row in rows:
        if list(row) != keys:
            raise SystemExit(f"Разный набор столбцов в {path.name}")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  {path.name}: {len(rows)} строк")


def auc_vs_probe(drone_probabilities, probe_probabilities):
    """AUC «окно с дроном против окна без дрона той же записи»."""
    return metrics.roc_auc(np.r_[np.ones(len(drone_probabilities)), np.zeros(len(probe_probabilities))],
                           np.r_[drone_probabilities, probe_probabilities])


def evaluate(targets, test_targets, val_probabilities, test_probabilities,
             val_probe, test_probe, val_drone, test_drone):
    """Метрики одного набора вероятностей: порог — аргмакс F1 на полном val."""
    threshold = metrics.best_f1_threshold(targets, val_probabilities)
    val_confusion = metrics.confusion(targets, val_probabilities, threshold)
    test_confusion = metrics.confusion(test_targets, test_probabilities, threshold)
    return {
        "threshold": threshold,
        "val_f1": val_confusion[6], "val_recall": val_confusion[5],
        "test_f1": test_confusion[6], "test_recall": test_confusion[5],
        "val_probe_auc": auc_vs_probe(val_drone, val_probe),
        "test_probe_auc": auc_vs_probe(test_drone, test_probe),
        "val_probe_alarm_share": float((val_probe >= threshold).mean()),
        "test_probe_alarm_share": float((test_probe >= threshold).mean()),
    }


METRICS = ("val_f1", "val_recall", "test_f1", "test_recall", "val_probe_auc", "test_probe_auc",
           "val_probe_alarm_share", "test_probe_alarm_share")


def mean_std(evaluations):
    """Среднее и σ (популяционное) по набору оценок — по каждой метрике."""
    numbers = {}
    for key in METRICS:
        values = np.array([item[key] for item in evaluations])
        numbers[key] = float(values.mean())
        numbers[f"{key}_std"] = float(values.std())
    return numbers


def ensemble_row(model, name, variant, runs, numbers):
    """Строка таблицы ансамблей: число и σ по каждой метрике (у ансамбля σ — 0)."""
    row = {"model": model, "series": name, "variant": variant, "runs": runs}
    for key in METRICS:
        row[key] = float(numbers[key])
        row[f"{key}_std"] = float(numbers.get(f"{key}_std", 0.0))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(V5.parent / "v3" / "runs"),
                        help="каталог прогонов (серии лежат в <runs>/<имя серии>)")
    parser.add_argument("--series", nargs="*", default=DEFAULT_SERIES,
                        help="серии вида «имя:подпись»; в подписи двоеточий быть не должно")
    parser.add_argument("--out", default=str(OUT), help="каталог результатов")
    args = parser.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    series = {}
    for item in args.series:
        name, _, label = item.partition(":")
        if not label or ":" in label or name in series or label in series.values():
            raise SystemExit(f"--series: ожидалось «имя:подпись» без повторов, получено {item!r}")
        series[name] = label

    rows = data.load_manifest()
    probe_rows = data.load_probe(rows)
    split_of = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    probe_split = np.array([row["split"] for row in probe_rows])
    index = {split: np.flatnonzero((split_of == split) & is_drone) for split in SPLITS}
    background = {split: np.flatnonzero((split_of == split) & ~is_drone) for split in SPLITS}
    probe_index = {split: np.flatnonzero(probe_split == split) for split in SPLITS}
    # Полные сплиты: сначала дрон, потом фон; цели — те же для одиночного seed и ансамбля.
    val_set = np.r_[index["val"], background["val"]]
    test_set = np.r_[index["test"], background["test"]]
    targets = np.r_[np.ones(len(index["val"])), np.zeros(len(background["val"]))]
    test_targets = np.r_[np.ones(len(index["test"])), np.zeros(len(background["test"]))]
    n_val_drone, n_test_drone = len(index["val"]), len(index["test"])
    print(f"серий {len(series)}: " + ", ".join(f"{label} ({name})" for name, label in series.items()))

    seed_table, model_table, ensemble_table, event_table = [], [], [], []
    loaded = {name: load_series(runs, name) for name in series}
    firm_sets = {}   # (модель, сплит) → маска окон дрона сплита, пропущенных «твёрдо»

    for name, label in series.items():
        summaries, probabilities, probe = loaded[name]
        count = len(summaries)
        firm = int(np.ceil(0.6 * count))   # 3 из 5: окно пропущено моделью, а не одним seed
        thresholds = np.array([summary["threshold"] for summary in summaries])

        for split in SPLITS:
            drone = index[split]
            missed = probabilities[:, drone] < thresholds[:, None]       # seed × окно дрона
            miss_counts = missed.sum(axis=0)
            firm_sets[(label, split)] = miss_counts >= firm
            seed_table.append({
                "model": label, "series": name, "split": split, "seeds": count,
                "drone_windows": len(drone), "miss_rate": float(missed.mean()),
                "share_all_seeds": float((miss_counts == count).mean()),
                "share_all_seeds_if_independent": float(np.prod(missed.mean(axis=1))),
                "share_firm_not_all": float(((miss_counts >= firm) & (miss_counts < count)).mean()),
                "share_single_seeds": float(((miss_counts > 0) & (miss_counts < firm)).mean()),
                "share_never": float((miss_counts == 0).mean()),
            })
            print(f"  {label:8s} {split}: пропусков {missed.mean():.4f}; всеми seed — "
                  f"{100 * (miss_counts == count).mean():.2f} % "
                  f"(при независимых ошибках было бы {100 * np.prod(missed.mean(axis=1)):.2f} %)")

            # Где сидят пропуски «все seed»: событие × микрофон.
            keys = [(data.event_of(rows[i]), rows[i]["mic"]) for i in drone]
            for key in sorted(set(keys)):
                mask = np.array([item == key for item in keys])
                event_table.append({
                    "model": label, "series": name, "split": split, "event": key[0], "mic": key[1],
                    "windows": int(mask.sum()),
                    "share_all_seeds": float((miss_counts[mask] == count).mean()),
                    "miss_rate": float(missed[:, mask].mean()),
                })

        # Ансамбли: одиночные seed и усреднение вероятностей по seed — один и тот же расчёт.
        def evaluation_of(p_val, p_test, q_val, q_test):
            return evaluate(targets, test_targets, p_val, p_test, q_val, q_test,
                            p_val[:n_val_drone], p_test[:n_test_drone])

        singles = [evaluation_of(p[val_set], p[test_set], q[probe_index["val"]], q[probe_index["test"]])
                   for p, q in zip(probabilities, probe)]
        ensemble_table.append(ensemble_row(label, name, "одиночный seed", 1, mean_std(singles)))
        if count > 1:
            mean_p, mean_q = probabilities.mean(axis=0), probe.mean(axis=0)
            ensemble = evaluation_of(mean_p[val_set], mean_p[test_set],
                                     mean_q[probe_index["val"]], mean_q[probe_index["test"]])
            ensemble_table.append(ensemble_row(label, name, f"ансамбль {count} seed", count, ensemble))

    # Ансамбль всех прогонов всех моделей: усреднение вероятностей по seed и моделям.
    all_probabilities = np.concatenate([loaded[name][1] for name in series], axis=0).mean(axis=0)
    all_probe = np.concatenate([loaded[name][2] for name in series], axis=0).mean(axis=0)
    everything = evaluate(targets, test_targets, all_probabilities[val_set], all_probabilities[test_set],
                          all_probe[probe_index["val"]], all_probe[probe_index["test"]],
                          all_probabilities[val_set][:n_val_drone], all_probabilities[test_set][:n_test_drone])
    total_runs = sum(len(loaded[name][0]) for name in series)
    ensemble_table.append(ensemble_row(" + ".join(series.values()), " + ".join(series),
                                       f"ансамбль всех {total_runs} прогонов", total_runs, everything))

    # Пересечение пропусков между моделями.
    labels = list(series.values())
    for split in SPLITS:
        for position, first in enumerate(labels):
            for second in labels[position + 1:]:
                a, b = firm_sets[(first, split)], firm_sets[(second, split)]
                union = int((a | b).sum())
                model_table.append({
                    "split": split, "model_a": first, "model_b": second,
                    "firm_windows_a": int(a.sum()), "firm_windows_b": int(b.sum()),
                    "common": int((a & b).sum()), "union": union,
                    "jaccard": float((a & b).sum() / union) if union else float("nan"),
                })
        every = np.logical_and.reduce([firm_sets[(label, split)] for label in labels])
        any_model = np.logical_or.reduce([firm_sets[(label, split)] for label in labels])
        model_table.append({
            "split": split, "model_a": "все модели", "model_b": "любая из моделей",
            "firm_windows_a": int(every.sum()), "firm_windows_b": int(any_model.sum()),
            "common": int(every.sum()), "union": int(any_model.sum()),
            "jaccard": float(every.sum() / any_model.sum()) if any_model.sum() else float("nan"),
        })
        print(f"  {split}: «твёрдых» пропусков у какой-либо модели — {int(any_model.sum())}, "
              f"у всех моделей сразу — {int(every.sum())}")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "error_structure_seed.csv", seed_table)
    write_csv(out / "error_structure_models.csv", model_table)
    write_csv(out / "error_structure_ensembles.csv", ensemble_table)
    write_csv(out / "error_structure_events.csv", event_table)
    print(f"готово → {out.relative_to(V5.parent)}")


if __name__ == "__main__":
    main()
