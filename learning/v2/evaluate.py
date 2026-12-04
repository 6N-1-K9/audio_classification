"""Оценка выбранной архитектуры на val и test (датасет v2).

Метрики считаются по строкам манифеста, вероятности — сырой волной (1D CNN)
или по Log-Mel картам с совмещением по пути окна (2D CNN, CRNN). Баланс 1:1
применён к val/test тем же списком выброшенных окон, что при обучении
(data.positive_drop_paths) — иначе метрики считались бы не по тем данным,
на которых выбирался порог.

Рабочий порог — аргмакс F1 на val по сетке 0,05; test в выборе не участвует.
Результаты в выходном каталоге seed: summary.json (метрики, баланс, среда),
pr_curve.csv, window_scores_<split>.csv.

Запуск: evaluate.py --arch {1d_cnn,2d_cnn,rnn} [--tag СУФФИКС]
        [--checkpoint ПУТЬ --output ПУТЬ]   # иначе — все seed каталога runs/<арх>[_tag]
"""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
import features
from metrics import THRESHOLDS, confusion, false_alarm_stats, roc_auc
from models import DroneCNN1D, DroneCNN2D, DroneCRNN


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ARCHS = {"1d_cnn": DroneCNN1D, "2d_cnn": DroneCNN2D, "rnn": DroneCRNN}
RAW_ARCHS = {"1d_cnn"}
EVAL_BATCH = 64


def predict(arch, model, rows):
    """Вероятности «дрон» для строк-окон (порядок rows сохраняется)."""
    if arch in RAW_ARCHS:
        dataset = data.AudioWindows(rows)
    else:
        dataset = features.MelFeatures(rows)
    loader = DataLoader(dataset, batch_size=EVAL_BATCH)
    probabilities = []
    model.eval()

    with torch.inference_mode():
        for inputs, _ in loader:
            logits = model(inputs)
            probabilities.extend(torch.sigmoid(logits).tolist())

    return np.array(probabilities)


def aligned_probabilities(arch, model, rows_metrics, dropped):
    """Вероятности, выровненные по строкам манифеста (после фильтра баланса)."""
    if arch in RAW_ARCHS:
        return predict(arch, model, rows_metrics)

    # Log-Mel: предсказываем по картам признаков и совмещаем с манифестом
    # по пути окна — порядок строк индекса и манифеста не обязан совпадать.
    feature_rows = features.load_feature_rows()
    probability_by_path = {}
    for split in ("val", "test"):
        kept = data.filter_dropped(
            feature_rows[split], dropped[split], path_key="window_path"
        )
        for row, probability in zip(kept, predict(arch, model, kept)):
            probability_by_path[row["window_path"]] = probability

    missing = [row["path"] for row in rows_metrics if row["path"] not in probability_by_path]
    if missing:
        raise ValueError(f"Для {len(missing)} окон нет признаков, например: {missing[0]}")
    return np.array([probability_by_path[row["path"]] for row in rows_metrics])


def evaluate_model(arch, model_class, checkpoint_path, output_dir):
    """Оценка одного чекпойнта; возвращает summary-словарь."""
    device = torch.device("cpu")
    model = model_class().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Список выброшенных окон одинаков для манифеста и индекса признаков.
    splits_manifest = data.load_splits()
    metrics_dropped = data.positive_drop_paths(splits_manifest)
    rows_metrics = {
        split: data.filter_dropped(splits_manifest[split], metrics_dropped[split])
        for split in ("val", "test")
    }
    probabilities_by_split = {
        split: aligned_probabilities(arch, model, rows_metrics[split], metrics_dropped)
        for split in ("val", "test")
    }

    # Порог — аргмакс F1 на val; test в выборе не участвует.
    val_targets = np.array([data.LABELS[row["label"]] for row in rows_metrics["val"]])
    f1_by_threshold = {
        threshold: confusion(val_targets, probabilities_by_split["val"], threshold)[6]
        for threshold in THRESHOLDS
    }
    best_threshold = max(f1_by_threshold, key=f1_by_threshold.get)

    summary = {
        "arch": arch,
        "checkpoint": checkpoint_path.resolve().as_posix(),
        "best_epoch": checkpoint.get("epoch"),
        "val_loss_stored": checkpoint.get("val_loss"),
        "operating_threshold": best_threshold,
        # Среда прогона — для отделения чисел разных машин и версий.
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "balance": {
            "method": "drop_positives",
            "seed": data.BALANCE_SEED,
            "windows": {
                split: {
                    "before": dict(data.class_counts(splits_manifest[split])),
                    "after": dict(data.class_counts(rows_metrics[split])),
                }
                for split in ("val", "test")
            },
        },
    }
    curve_rows = []

    for split in ("val", "test"):
        rows = rows_metrics[split]
        probabilities = probabilities_by_split[split]
        targets = np.array([data.LABELS[row["label"]] for row in rows])
        tp, fp, fn, tn, precision, recall, f1 = confusion(targets, probabilities, best_threshold)
        summary[split] = {
            "windows": len(rows),
            "drone_windows": int(targets.sum()),
            "no_drone_windows": int(len(targets) - targets.sum()),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc(targets, probabilities),
            "mean_probability_drone": float(probabilities[targets == 1].mean()),
            "mean_probability_no_drone": float(probabilities[targets == 0].mean()),
            "false_alarms": false_alarm_stats(rows, probabilities, best_threshold),
        }

        with (output_dir / f"window_scores_{split}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["path", "group_id", "label", "probability"])
            for row, probability in zip(rows, probabilities):
                writer.writerow(
                    [row["path"], row["group_id"], row["label"], f"{probability:.6f}"]
                )

        for threshold in THRESHOLDS:
            tp_i, fp_i, fn_i, tn_i, pr_i, rc_i, f1_i = confusion(
                targets, probabilities, threshold
            )
            curve_rows.append(
                [split, threshold, tp_i, fp_i, fn_i, tn_i,
                 f"{pr_i:.4f}", f"{rc_i:.4f}", f"{f1_i:.4f}"]
            )

    with (output_dir / "pr_curve.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "threshold", "tp", "fp", "fn", "tn",
                         "precision", "recall", "f1"])
        writer.writerows(curve_rows)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=ARCHS, help="архитектура")
    parser.add_argument("--tag", default="",
                        help="суффикс каталога результатов (как при обучении)")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="оценить один чекпойнт вместо всей серии")
    parser.add_argument("--output", type=Path, default=None,
                        help="выходной каталог (обязателен с --checkpoint)")
    args = parser.parse_args()

    if args.checkpoint is not None:
        if args.output is None:
            raise SystemExit("С --checkpoint нужно указать и --output.")
        jobs = [(args.checkpoint, args.output)]
    else:
        out_dir = RUNS / (args.arch + (f"_{args.tag}" if args.tag else ""))
        jobs = [
            (seed_dir / "model.pt", seed_dir)
            for seed_dir in sorted(out_dir.glob("seed*"))
            if (seed_dir / "model.pt").exists()
        ]
        if not jobs:
            raise SystemExit(f"В {out_dir} нет обученных seed (model.pt).")

    for checkpoint_path, output_dir in jobs:
        summary = evaluate_model(args.arch, ARCHS[args.arch], checkpoint_path, output_dir)
        print(
            f"{output_dir.name}: эпоха {summary['best_epoch']}, "
            f"порог {summary['operating_threshold']:.2f}, "
            f"F1 val/test = {summary['val']['f1']:.3f}/{summary['test']['f1']:.3f}, "
            f"ROC-AUC test = {summary['test']['roc_auc']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
