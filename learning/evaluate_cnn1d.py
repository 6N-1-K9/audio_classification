"""Оценка 1D CNN на val и test.

Считает по каждому сплиту: confusion matrix на пороге 0.5, precision/recall/F1,
вероятности всех окон, развёртку метрик по порогу, ROC-AUC и ложные
срабатывания на фоне в пересчёте на час. Окна перекрываются на 50%, поэтому
ложные срабатывания считаем «вспышками» — сериями подряд идущих ложных окон
одного источника, иначе одна вспышка в звуке считалась бы несколько раз.

Рабочая точка выбирается честно: порог = аргмакс F1 на val, метрики test
считаются на этом пороге и не влияют на выбор.

Результаты пишутся в выходной каталог: summary.json, pr_curve.csv,
window_scores_<split>.csv.

Запуск: evaluate_cnn1d.py [--checkpoint cnn1d_baseline.pt] [--output 1d_cnn/baseline]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import AudioWindows, read_splits
from model import DroneCNN1D


HERE = Path(__file__).resolve().parent
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]


def predict_split(model, rows, device):
    """Вероятности «дрон» для каждого окна сплита."""
    loader = DataLoader(AudioWindows(rows), batch_size=64)
    probabilities = []
    model.eval()

    with torch.inference_mode():
        for audio, _ in loader:
            logits = model(audio.to(device))
            probabilities.extend(torch.sigmoid(logits).tolist())

    return np.array(probabilities)


def confusion(targets, probabilities, threshold):
    tp = int(np.sum((probabilities >= threshold) & (targets == 1)))
    fp = int(np.sum((probabilities >= threshold) & (targets == 0)))
    fn = int(np.sum((probabilities < threshold) & (targets == 1)))
    tn = int(np.sum((probabilities < threshold) & (targets == 0)))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return tp, fp, fn, tn, precision, recall, f1


def roc_auc(targets, probabilities):
    """AUC через средние ранги (Манн–Уитни): доля пар (дрон, фон),
    где дрон оценён строго выше фона, плюс половина ничьих."""
    order = np.argsort(probabilities, kind="mergesort")
    ranks = np.empty(len(probabilities))
    ranks[order] = np.arange(1, len(probabilities) + 1)

    # Одинаковые вероятности получают средний ранг.
    values = probabilities[order]
    start = 0
    for stop in range(1, len(values) + 1):
        if stop == len(values) or values[stop] != values[start]:
            ranks[order[start:stop]] = (start + 1 + stop) / 2
            start = stop

    n_pos = int(targets.sum())
    n_neg = len(targets) - n_pos
    return float((ranks[targets == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def background_runs(rows):
    """Серии подряд идущих фоновых окон одного источника (шаг нарезки 0.5 с)."""
    negatives = sorted(
        (row for row in rows if row["label"] == "no_drone"),
        key=lambda row: (row["group_id"], float(row["start_s"])),
    )
    runs = []
    current = []

    for row in negatives:
        starts_new = current and (
            row["group_id"] != current[-1]["group_id"]
            or abs(float(row["start_s"]) - float(current[-1]["start_s"]) - 0.5) > 1e-6
        )
        if starts_new:
            runs.append(current)
            current = []
        current.append(row)

    if current:
        runs.append(current)
    return runs


def false_alarm_stats(rows, probabilities, threshold):
    """Ложные срабатывания на фоне: окна, вспышки, часы прослушивания."""
    probability_by_path = {
        row["path"]: probability for row, probability in zip(rows, probabilities)
    }
    fp_windows = 0
    flashes = 0
    monitored_seconds = 0.0

    for run in background_runs(rows):
        monitored_seconds += float(run[-1]["end_s"]) - float(run[0]["start_s"])
        was_false = False
        for row in run:
            is_false = bool(probability_by_path[row["path"]] >= threshold)
            fp_windows += is_false
            # Новая вспышка — первое ложное окно после спокойного или начала серии.
            if is_false and not was_false:
                flashes += 1
            was_false = is_false

    hours = monitored_seconds / 3600
    return {
        "monitored_hours": hours,
        "fp_windows": fp_windows,
        "flashes": flashes,
        "fp_windows_per_hour": fp_windows / hours,
        "flashes_per_hour": flashes / hours,
    }


def evaluate_split(model, rows, device, threshold):
    targets = np.array([1 if row["label"] == "drone" else 0 for row in rows])
    probabilities = predict_split(model, rows, device)

    tp, fp, fn, tn, precision, recall, f1 = confusion(targets, probabilities, threshold)
    result = {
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
        "false_alarms": false_alarm_stats(rows, probabilities, threshold),
    }
    return result, probabilities, targets


def evaluate(checkpoint_path, output_dir):
    device = torch.device("cpu")
    model = DroneCNN1D().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = read_splits()
    _, val_probabilities, val_targets = evaluate_split(model, splits["val"], device, 0.5)

    # Рабочий порог выбираем только по val — test не участвует в выборе.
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
        result, probabilities, targets = evaluate_split(
            model, splits[split], device, best_threshold
        )
        summary[split] = result

        with (output_dir / f"window_scores_{split}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["path", "group_id", "label", "probability"])
            for row, probability in zip(splits[split], probabilities):
                writer.writerow(
                    [row["path"], row["group_id"], row["label"], f"{probability:.6f}"]
                )

        for threshold_i in THRESHOLDS:
            tp, fp, fn, tn, precision, recall, f1 = confusion(
                targets, probabilities, threshold_i
            )
            curve_rows.append(
                [split, threshold_i, tp, fp, fn, tn,
                 f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"]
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
    parser.add_argument("--checkpoint", type=Path, default=HERE / "cnn1d_baseline.pt")
    parser.add_argument("--output", type=Path, default=HERE / "1d_cnn" / "baseline")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
