"""Оценка 2D CNN (Log-Mel) на val и test — та же схема, что у 1D.

Вероятности считаются по mel-признакам (dataset2d.py), а метрики
(confusion, ROC-AUC, вспышки/час) считаются по строкам dataset_manifest.csv,
совмещённым по пути окна, — там есть start_s/end_s для подсчёта серий фона.
Порог — аргмакс F1 на val; test в выборе не участвует.

Запуск: evaluate_cnn2d.py [--checkpoint cnn2d_baseline.pt] [--output 2d_cnn/baseline]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import read_splits
from dataset2d import MelFeatures, read_feature_rows
from evaluate_cnn1d import (
    THRESHOLDS,
    confusion,
    evaluate_split,
    false_alarm_stats,
    roc_auc,
)
from model2d import DroneCNN2D


HERE = Path(__file__).resolve().parent


def predict_split(model, rows, device):
    """Вероятности «дрон» для каждой карты признаков (порядок как в rows)."""
    loader = DataLoader(MelFeatures(rows), batch_size=64)
    probabilities = []
    model.eval()

    with torch.inference_mode():
        for mel, _ in loader:
            logits = model(mel.to(device))
            probabilities.extend(torch.sigmoid(logits).tolist())

    return np.array(probabilities)


def evaluate(checkpoint_path, output_dir, model_class=DroneCNN2D):
    device = torch.device("cpu")
    model = model_class().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = read_splits()
    feature_rows = {
        split: sorted(rows, key=lambda row: row["window_path"])
        for split, rows in read_feature_rows().items()
    }
    # Вероятности и манифест совмещаем по пути исходного окна.
    probabilities_by_split = {}
    for split in ("val", "test"):
        probabilities = predict_split(model, feature_rows[split], device)
        by_window = {
            row["window_path"]: probability
            for row, probability in zip(feature_rows[split], probabilities)
        }
        # Пересортируем строки манифеста по пути окна: порядок совпадает с by_window.
        rows = sorted(splits[split], key=lambda row: row["path"])
        missing = [row["path"] for row in rows if row["path"] not in by_window]
        if missing:
            raise ValueError(f"Для {len(missing)} окон нет признаков, например: {missing[0]}")
        probabilities_by_split[split] = (rows, np.array([by_window[row["path"]] for row in rows]))

    # Порог — аргмакс F1 на val.
    val_rows, val_probabilities = probabilities_by_split["val"]
    val_targets = np.array([1 if row["label"] == "drone" else 0 for row in val_rows])
    f1_by_threshold = {
        threshold: confusion(val_targets, val_probabilities, threshold)[6]
        for threshold in THRESHOLDS
    }
    best_threshold = max(f1_by_threshold, key=f1_by_threshold.get)

    summary = {
        "checkpoint": checkpoint_path.resolve().as_posix(),
        "best_epoch": checkpoint.get("epoch"),
        "val_loss_stored": checkpoint.get("val_loss"),
        "operating_threshold": best_threshold,
    }
    curve_rows = []

    for split in ("val", "test"):
        rows, probabilities = probabilities_by_split[split]
        targets = np.array([1 if row["label"] == "drone" else 0 for row in rows])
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

        for threshold_i in THRESHOLDS:
            tp_i, fp_i, fn_i, tn_i, pr_i, rc_i, f1_i = confusion(
                targets, probabilities, threshold_i
            )
            curve_rows.append(
                [split, threshold_i, tp_i, fp_i, fn_i, tn_i,
                 f"{pr_i:.4f}", f"{rc_i:.4f}", f"{f1_i:.4f}"]
            )

    with (output_dir / "pr_curve.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "threshold", "tp", "fp", "fn", "tn",
                         "precision", "recall", "f1"])
        writer.writerows(curve_rows)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "cnn2d_baseline.pt")
    parser.add_argument("--output", type=Path, default=HERE / "2d_cnn" / "baseline")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
