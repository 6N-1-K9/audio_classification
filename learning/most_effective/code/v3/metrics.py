"""Метрики оценки: матрица ошибок, ROC-AUC, режим с редкими тревогами, фон.

Рабочая пороговая точка и правила «вспышек» — как в learning/v2/metrics.py
(чтобы числа v3 были сравнимы с отчётом 04). Новое: доля найденных дронов при
ограниченной доле ложных тревог (в v2 её считал ноутбук отчёта).
"""

import numpy as np


THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]


def confusion(targets, probabilities, threshold):
    """TP, FP, FN, TN, precision, recall, F1 при данном пороге."""
    tp = int(np.sum((probabilities >= threshold) & (targets == 1)))
    fp = int(np.sum((probabilities >= threshold) & (targets == 0)))
    fn = int(np.sum((probabilities < threshold) & (targets == 1)))
    tn = int(np.sum((probabilities < threshold) & (targets == 0)))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return tp, fp, fn, tn, precision, recall, f1


def best_f1_threshold(targets, probabilities, thresholds=THRESHOLDS):
    """Аргмакс F1 по сетке порогов; при равенстве — меньший порог (как в v2)."""
    scores = {threshold: confusion(targets, probabilities, threshold)[6] for threshold in thresholds}
    return max(scores, key=scores.get)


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
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[targets == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def recall_at_fpr(targets, probabilities, max_fpr):
    """Наибольшая доля найденных дронов при доле ложных тревог не выше max_fpr.

    Порог — чуть выше (allowed+1)-й по высоте вероятности фона: тогда тревог ровно
    не больше allowed и равные вероятности не добавляют лишних.
    """
    positives = probabilities[targets == 1]
    negatives = np.sort(probabilities[targets == 0])[::-1]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    allowed = int(np.floor(max_fpr * len(negatives)))
    if allowed >= len(negatives):
        return 1.0
    threshold = np.nextafter(negatives[allowed], np.inf)
    return float(np.mean(positives >= threshold))


def background_runs(rows):
    """Серии подряд идущих фоновых окон одной исходной записи (шаг нарезки 0.5 с).

    Группируем по source_path, а не по group_id: у ESC-50 в одной группе бывает
    несколько клипов, и их окна чередуются.
    """
    negatives = sorted(
        (row for row in rows if row["label"] == "no_drone"),
        key=lambda row: (row["source_path"], float(row["start_s"])),
    )
    runs = []
    current = []

    for row in negatives:
        starts_new = current and (
            row["source_path"] != current[-1]["source_path"]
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


def set_metrics(rows, probabilities, threshold):
    """Метрики набора окон при данном пороге: всё, что пишется в summary.json."""
    targets = np.array([1 if row["label"] == "drone" else 0 for row in rows])
    tp, fp, fn, tn, precision, recall, f1 = confusion(targets, probabilities, threshold)
    return {
        "windows": len(rows),
        "drone_windows": int(targets.sum()),
        "no_drone_windows": int(len(targets) - targets.sum()),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc(targets, probabilities),
        "recall_at_fpr": {
            "0.01": recall_at_fpr(targets, probabilities, 0.01),
            "0.05": recall_at_fpr(targets, probabilities, 0.05),
        },
        "false_alarms": false_alarm_stats(rows, probabilities, threshold),
        "mean_probability_drone": float(probabilities[targets == 1].mean()) if targets.any() else None,
        "mean_probability_no_drone": float(probabilities[targets == 0].mean()) if (1 - targets).any() else None,
    }


def group_recall(rows, probabilities, threshold, key):
    """Доля найденных дронов по группам (событие, микрофон, режим): {группа: доля}."""
    found = {}
    total = {}
    for row, probability in zip(rows, probabilities):
        if row["label"] != "drone":
            continue
        name = key(row)
        total[name] = total.get(name, 0) + 1
        found[name] = found.get(name, 0) + (probability >= threshold)
    return {name: found[name] / total[name] for name in sorted(total)}
