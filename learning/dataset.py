import csv
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_labeling" / "dataset_manifest.csv"
SAMPLE_RATE = 16_000
SPLITS = ("train", "val", "test")
LABELS = {"no_drone": 0, "drone": 1}


def read_splits():
    splits = {split: [] for split in SPLITS}
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] not in splits or row["label"] not in LABELS:
                raise ValueError(f"Неизвестная выборка или метка: {row}")
            splits[row["split"]].append(row)
    return splits


class AudioWindows:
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

        # Добавляем ось канала. Одно окно имеет форму (1, 16000).
        signal = audio[np.newaxis, :]
        target = np.float32(LABELS[row["label"]])
        return signal, target


if __name__ == "__main__":
    for split, rows in read_splits().items():
        dataset = AudioWindows(rows)
        counts = Counter(row["label"] for row in rows)
        print(f"{split}: drone={counts['drone']}, no_drone={counts['no_drone']}")

        # Читаем по одному WAV каждого класса в каждой выборке.
        for label in LABELS:
            index = next((i for i, row in enumerate(rows) if row["label"] == label), None)
            if index is None:
                raise ValueError(f"В выборке {split} нет окон класса {label}")

            signal, target = dataset[index]
            print(f"  {label}: форма {signal.shape}, тип {signal.dtype}, метка {int(target)}")
