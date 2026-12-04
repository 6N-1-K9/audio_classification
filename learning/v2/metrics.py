"""Метрики оценки: confusion, ROC-AUC, ложные срабатывания на фоне.

Рабочая точка выбирается по val (аргмакс F1 по сетке порогов), test в выборе
не участвует. Окна перекрываются на 50 %, поэтому ложные срабатывания
считаем «вспышками» — сериями подряд идущих ложных окон одной исходной
записи, иначе одна вспышка в звуке считалась бы несколько раз.
"""

import numpy as np


THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]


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
    """Серии подряд идущих фоновых окон одной исходной записи (шаг нарезки 0.5 с).

    Группируем по source_path, а не по group_id: у ESC-50 в одной группе
    (исходная запись) бывает несколько клипов, и их окна чередуются —
    группировка по group_id склеивала чужие клипы в одну серию и завышала
    и часы фона, и число вспышек (замечание из итерации 1, здесь исправлено).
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
