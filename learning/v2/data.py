"""Данные датасета v2: манифест, строгий баланс 1:1, окна-тензоры.

Манифест — data_labeling/v2/dataset_manifest_v2.csv (нарезка 04.12.2026,
аннотация в reports/03_dataset_v2_cut.md). Окна v2 детерминированы, QC закрыт
прослушиванием (все вердикты «y»), манифест финален и не пересэмплируется.

Баланс 1:1 — зафиксированное решение протокола v2 (обсуждено с пользователем):
в КАЖДОМ сплите позитивы «дрон» урезаются до числа негативов. Состав
отбрасываемых окон определяется один раз с фиксированным BALANCE_SEED и не
зависит от seed обучения — все прогоны серии видят одни и те же данные,
«в серии меняется только seed» не нарушается.
"""

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data_labeling" / "v2" / "dataset_manifest_v2.csv"
SAMPLE_RATE = 16_000
SPLITS = ("train", "val", "test")
LABELS = {"no_drone": 0, "drone": 1}
BALANCE_SEED = 42


def load_splits():
    """Строки манифеста по сплитам: {split: [строка csv, ...]}."""
    splits = {split: [] for split in SPLITS}
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] not in splits or row["label"] not in LABELS:
                raise ValueError(f"Неизвестная выборка или метка: {row}")
            splits[row["split"]].append(row)
    return splits


def event_of(row):
    """Имя события Salford из group_id — для контроля отброса по событиям."""
    return row["group_id"].removeprefix("salford:")


def class_counts(rows):
    """Счётчик {drone: n, no_drone: n} по строкам сплита."""
    return Counter(row["label"] for row in rows)


def positive_drop_paths(splits, seed=BALANCE_SEED):
    """Пути позитивов, отбрасываемых ради строгого 1:1 в каждом сплите.

    Возвращает {split: set(path)}. Отброс равномерно случайный, но состав
    фиксирован один раз (seed не меняется между прогонами и машинами).
    """
    drop = {}
    rng = random.Random(seed)
    for split in SPLITS:
        counts = class_counts(splits[split])
        positives = [row["path"] for row in splits[split] if row["label"] == "drone"]
        excess = counts["drone"] - counts["no_drone"]
        if excess < 0:
            raise ValueError(
                f"В {split} негативов больше позитивов "
                f"({counts['no_drone']} > {counts['drone']}) — правило 1:1 неприменимо"
            )
        drop[split] = set(rng.sample(positives, excess)) if excess else set()
    return drop


def filter_dropped(rows, dropped, path_key="path"):
    """Убирает окна из списка выброшенных.

    path_key различает источники строк: в манифесте путь окна лежит в "path",
    в индексе mel-признаков — в "window_path".
    """
    return [row for row in rows if row[path_key] not in dropped]


def drop_by_event(rows, dropped):
    """Сколько окон каждого события попало в отброс — контроль перекоса."""
    counter = Counter()
    for row in rows:
        if row["path"] in dropped:
            counter[event_of(row)] += 1
    return counter


class AudioWindows:
    """Сырые волны окон из манифеста: элемент — сигнал (1, 16000) и метка."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = ROOT / row["path"]
        audio, sample_rate = sf.read(path, dtype="float32")

        if sample_rate != SAMPLE_RATE or audio.shape != (SAMPLE_RATE,):
            raise ValueError(f"Ожидалось секундное моноокно на 16 кГц: {path}")
        if audio.dtype != np.float32 or not np.isfinite(audio).all():
            raise ValueError(f"Ожидались конечные отсчёты float32: {path}")

        # Ось канала: форма элемента (1, 16000).
        signal = audio[np.newaxis, :]
        target = np.float32(LABELS[row["label"]])
        return signal, target


if __name__ == "__main__":
    splits = load_splits()
    dropped = positive_drop_paths(splits)
    for split in SPLITS:
        before = class_counts(splits[split])
        kept = filter_dropped(splits[split], dropped[split])
        after = class_counts(kept)
        print(
            f"{split}: до {before['drone']}/{before['no_drone']} → "
            f"после {after['drone']}/{after['no_drone']} (отброшено {len(dropped[split])})"
        )
        by_event = drop_by_event(splits[split], dropped[split])
        for event, count in sorted(by_event.items()):
            total = sum(1 for row in splits[split] if event_of(row) == event
                        and row["label"] == "drone")
            print(f"  {event}: −{count} из {total} позитивов")

    # Читаем по одному окну каждого класса — проверка путей и формата.
    dataset = AudioWindows(splits["train"])
    for label in LABELS:
        index = next(i for i, row in enumerate(splits["train"]) if row["label"] == label)
        signal, target = dataset[index]
        print(f"окно {label}: форма {tuple(signal.shape)}, тип {signal.dtype}, метка {int(target)}")
