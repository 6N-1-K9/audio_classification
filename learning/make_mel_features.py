"""Log-Mel спектрограммы всех окон датасета.

Читает окна из dataset_manifest.csv и сохраняет признаки в
data_labeling/mel_features/<split>/<окно>.npy + mel_features.csv.
Модель 2D CNN обучается уже по готовым признакам — ресемплинг и спектры
считаются один раз, а не каждую эпоху.

Параметры спектрограммы (выбраны с прицелом на дешёвый инференс на ESP32):
n_fft=1024, hop=512 (16 мс), 64 mel-полосы → карта 64x32 на секундное окно.

Запуск: make_mel_features.py
"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import soundfile as sf


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "data_labeling" / "dataset_manifest.csv"
OUTPUT = ROOT / "data_labeling" / "mel_features"

RATE = 16_000
N_FFT = 1024
HOP = 512
N_MELS = 64


def log_mel(audio):
    """Log-Mel спектрограмма окна: карта (N_MELS, кадры)."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def main():
    if OUTPUT.exists():
        raise SystemExit(f"Папка уже существует: {OUTPUT}. Переименуй её для нового прогона.")

    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    with TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        stage = Path(temporary) / OUTPUT.name
        stage.mkdir()
        for split in ("train", "val", "test"):
            (stage / split).mkdir()
        csv_path = stage / "mel_features.csv"

        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "feature_path", "split", "label", "window_path",
                "group_id", "dataset", "category",
            ])

            for index, row in enumerate(rows):
                audio, sample_rate = sf.read(ROOT / row["path"], dtype="float32")
                if sample_rate != RATE or audio.shape != (RATE,):
                    raise ValueError(f"Ожидалось секундное моноокно на 16 кГц: {row['path']}")

                features = log_mel(audio)
                out_path = Path(row["split"]) / f"{Path(row['path']).stem}.npy"
                np.save(stage / out_path, features)
                writer.writerow([
                    out_path.as_posix(), row["split"], row["label"], row["path"],
                    row["group_id"], row["dataset"], row["category"],
                ])

                if (index + 1) % 500 == 0:
                    print(f"{index + 1}/{len(rows)}", flush=True)

        stage.rename(OUTPUT)

    print(f"Признаки: {OUTPUT.relative_to(ROOT)} ({len(rows)} окон, карта {N_MELS}x{1 + RATE // HOP})")


if __name__ == "__main__":
    main()
