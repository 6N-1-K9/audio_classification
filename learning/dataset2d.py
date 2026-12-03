"""Загрузчик готовых Log-Mel признаков для 2D CNN.

Читает mel_features.csv (создаётся make_mel_features.py) и отдаёт карты
(N_MELS, кадры) с осью канала: (1, 64, 32).
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data_labeling" / "mel_features"
SPLITS = ("train", "val", "test")
LABELS = {"no_drone": 0, "drone": 1}


def read_feature_rows():
    rows = {split: [] for split in SPLITS}
    with (FEATURES / "mel_features.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] not in rows or row["label"] not in LABELS:
                raise ValueError(f"Неизвестная выборка или метка: {row}")
            rows[row["split"]].append(row)
    return rows


class MelFeatures:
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
    for split, rows in read_feature_rows().items():
        counts = Counter(row["label"] for row in rows)
        dataset = MelFeatures(rows)
        signal, target = dataset[0]
        print(f"{split}: drone={counts['drone']}, no_drone={counts['no_drone']}, "
              f"первая карта {signal.shape}, метка {int(target)}")
