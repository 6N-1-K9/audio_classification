"""Загрузчик готовых Log-Mel признаков датасета v2 для 2D CNN и CRNN.

Признаки считает make_mel_features.py из этого же каталога (один раз офлайн;
`--verify` пересчитывает карты в памяти и сверяет с сохранёнными):
data_labeling/v2/mel_features/<split>/<окно>.npy + mel_features.csv.
Каждая карта — 64 mel-полосы x 32 кадра; элемент датасета — (1, 64, 32).

Баланс 1:1 применяется к строкам индекса по ключу window_path — тот же
список выброшенных окон, что и для манифеста (data.positive_drop_paths).
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data_labeling" / "v2" / "mel_features"
SPLITS = ("train", "val", "test")
LABELS = {"no_drone": 0, "drone": 1}


def load_feature_rows():
    """Строки индекса признаков по сплитам: {split: [строка csv, ...]}."""
    rows = {split: [] for split in SPLITS}
    with (FEATURES / "mel_features.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] not in rows or row["label"] not in LABELS:
                raise ValueError(f"Неизвестная выборка или метка: {row}")
            rows[row["split"]].append(row)
    return rows


class MelFeatures:
    """Log-Mel карты из индекса: элемент — (1, 64, 32) и метка."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features = np.load(FEATURES / row["feature_path"])
        if features.shape != (64, 32):
            raise ValueError(f"Ожидалась карта 64x32: {row['feature_path']}")
        if not np.isfinite(features).all():
            raise ValueError(f"Нефинитные значения признаков: {row['feature_path']}")

        signal = features[np.newaxis, :, :]
        target = np.float32(LABELS[row["label"]])
        return signal, target


if __name__ == "__main__":
    for split, rows in load_feature_rows().items():
        counts = Counter(row["label"] for row in rows)
        signal, target = MelFeatures(rows)[0]
        print(f"{split}: drone={counts['drone']}, no_drone={counts['no_drone']}, "
              f"первая карта {tuple(signal.shape)}, метка {int(target)}")
