"""Log-Mel спектрограммы окон датасета v2 — офлайн, один раз.

Читает окна из манифеста v2 и сохраняет признаки в
data_labeling/v2/mel_features/<split>/<окно>.npy + mel_features.csv. Модели на
Log-Mel (2D CNN, CRNN) обучаются по готовым картам: FFT и mel-фильтры
считаются здесь один раз, а не каждую эпоху.

Параметры спектрограммы — те же, что в итерации 1 (выбраны с прицелом на
дешёвый инференс на ESP32): n_fft=1024, hop=512 (32 мс), 64 mel-полосы,
нормировка dB на максимум окна → карта 64x32 на секундное окно.

Запуск: make_mel_features.py            # посчитать (отказывается, если каталог есть)
        make_mel_features.py --verify   # пересчитать в памяти и побитово сверить с готовым
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import soundfile as sf

import data


HERE = Path(__file__).resolve().parent
OUTPUT = data.ROOT / "data_labeling" / "v2" / "mel_features"
RATE = 16_000
N_FFT = 1024
HOP = 512
N_MELS = 64
SHAPE = (N_MELS, 1 + RATE // HOP)   # 64x32
COLUMNS = ["feature_path", "split", "label", "window_path", "group_id", "dataset", "category"]


def log_mel(audio):
    """Log-Mel спектрограмма окна: карта (N_MELS, кадры)."""
    mel = librosa.feature.melspectrogram(y=audio, sr=RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def load_window(path):
    """Секундное моноокно на 16 кГц; иначе — ошибка, а не молчаливое пересчитывание."""
    audio, sample_rate = sf.read(data.ROOT / path, dtype="float32")
    if sample_rate != RATE or audio.shape != (RATE,):
        raise ValueError(f"Ожидалось секундное моноокно на 16 кГц: {path}")
    return audio


def feature_path(row):
    return Path(row["split"]) / f"{Path(row['path']).stem}.npy"


def load_rows():
    """Строки манифеста в порядке файла: индекс признаков должен воспроизводиться бит в бит."""
    with data.MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["split"] not in data.SPLITS or row["label"] not in data.LABELS:
            raise ValueError(f"Неизвестная выборка или метка: {row}")
    return rows


def verify(rows):
    """Пересчитать карты в памяти и сравнить с сохранёнными; индекс — с манифестом."""
    if not (OUTPUT / "mel_features.csv").exists():
        raise SystemExit(f"Нет готовых признаков: {OUTPUT / 'mel_features.csv'}")

    with (OUTPUT / "mel_features.csv").open(encoding="utf-8", newline="") as file:
        saved_index = list(csv.DictReader(file))
    expected = [
        dict(zip(COLUMNS, [feature_path(row).as_posix(), row["split"], row["label"], row["path"],
                           row["group_id"], row["dataset"], row["category"]]))
        for row in rows
    ]
    if saved_index != expected:
        raise SystemExit("Индекс mel_features.csv не совпадает с манифестом (состав или порядок строк).")

    mismatched = []
    for index, row in enumerate(rows):
        saved = np.load(OUTPUT / feature_path(row))
        if saved.shape != SHAPE or not np.array_equal(saved, log_mel(load_window(row["path"]))):
            mismatched.append(row["path"])
        if (index + 1) % 2000 == 0:
            print(f"сверено {index + 1}/{len(rows)}", flush=True)

    if mismatched:
        raise SystemExit(f"Расхождение с сохранёнными картами у {len(mismatched)} окон, например: {mismatched[0]}")
    print(f"Сверка пройдена: {len(rows)} карт побитово совпадают, индекс соответствует манифесту.")


def build(rows):
    """Посчитать признаки во временном каталоге и атомарно объявить готовым."""
    if OUTPUT.exists():
        raise SystemExit(f"Папка уже существует: {OUTPUT}. Переименуй её для нового прогона.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        stage = Path(temporary) / OUTPUT.name
        stage.mkdir()
        for split in data.SPLITS:
            (stage / split).mkdir()

        with (stage / "mel_features.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            for index, row in enumerate(rows):
                out_path = feature_path(row)
                np.save(stage / out_path, log_mel(load_window(row["path"])))
                writer.writerow([out_path.as_posix(), row["split"], row["label"], row["path"],
                                 row["group_id"], row["dataset"], row["category"]])
                if (index + 1) % 2000 == 0:
                    print(f"{index + 1}/{len(rows)}", flush=True)

        stage.rename(OUTPUT)

    print(f"Признаки: {OUTPUT.relative_to(data.ROOT)} ({len(rows)} окон, карта {SHAPE[0]}x{SHAPE[1]})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="ничего не записывать: пересчитать и сверить с готовыми картами")
    args = parser.parse_args()

    rows = load_rows()
    verify(rows) if args.verify else build(rows)


if __name__ == "__main__":
    main()
