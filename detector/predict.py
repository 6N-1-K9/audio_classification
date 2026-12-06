"""Инференс тройки на произвольном wav: вероятности «дрон» по окнам файла.

Это тот же препроцессинг, что у обучающих данных, — до последней операции
(проверяет smoke.py): чтение float32, ресемплинг на 16 кГц
(scipy.signal.resample_poly, как в нарезчиках notebooks/03–04), окна 1 с с
шагом 0,5 с от начала файла на глобальной сетке 0,5 с, вычитание среднего из
каждого окна. Дальше — признаки из protocol.json чекпойнта и логит модели.

Нормировка по train (scale=global у 2D CNN) берётся из чекпойнта, если обучал
train.py; у архивных весов этапа пп.10–11 её в чекпойнте нет — тогда статистики
пересчитываются по train датасета (тот же код, что при обучении, — числа те же,
но датасет должен быть на месте).

Порог по умолчанию — рабочий порог чекпойнта (аргмакс F1 на val при обучении).

Запуск из корня проекта:
    .venv-gpu/bin/python detector/predict.py --checkpoint learning/most_effective/crnn/seed101 --files <wav> [каталог …]
"""

import argparse
import csv
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import configs
import data
import evaluate
import features
import train
from models import build_model, MODEL_SPECS


RATE = data.SAMPLE_RATE
WINDOW = RATE          # окно 1 с
HOP = RATE // 2        # шаг 0,5 с — сетка нарезки датасета
PREDICT_BATCH = 512    # как оценка в train.collect_logits


def cut_windows(path):
    """Окна одного wav-файла: (N, 16000) float32, старт в секундах.

    Ровно конвейер нарезки датасета (notebooks/03_cut_salford.ipynb):
    resample_poly(x, 16000//gcd(16000, sr), sr//gcd(16000, sr)) на всей записи,
    окна на глобальной сетке 0,5 с, из каждого вычтено среднее. Моно и не короче
    секунды — иначе ошибка: инференс повторяет правила обучающих данных, а не
    подстраивается под вход.
    """
    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim != 1:
        raise ValueError(f"Ожидался монозвук, у {Path(path).name} {audio.shape[1]} каналов")
    if not np.isfinite(audio).all():
        raise ValueError(f"Неконечные отсчёты: {path}")
    divisor = gcd(RATE, sample_rate)
    audio16 = resample_poly(audio, RATE // divisor, sample_rate // divisor)
    if len(audio16) < WINDOW:
        raise ValueError(
            f"{Path(path).name} короче секунды после ресемплинга ({len(audio16)} отсчётов) "
            f"— окно не нарезать"
        )

    windows, starts = [], []
    for offset in range(0, len(audio16) - WINDOW + 1, HOP):
        window = audio16[offset:offset + WINDOW]
        window = window - window.mean()   # уход постоянного смещения, масштаб не трогаем
        windows.append(window)
        starts.append(offset / RATE)
    return np.stack(windows), np.array(starts, dtype=np.float64)


def window_probabilities(model, inputs, batch_size=PREDICT_BATCH):
    """Вероятности «дрон» для всех окон Inputs — батчами, в порядке окон."""
    model.eval()
    collected = []
    with torch.inference_mode():
        for start in range(0, len(inputs.X), batch_size):
            batch = inputs.X[start:start + batch_size]
            if inputs.transform is not None:
                batch = inputs.transform(batch)
            logits = model(batch)
            collected.append(logits.detach().float().cpu())
    return train.probabilities_of(torch.cat(collected).numpy())


def scaling_of_checkpoint(checkpoint, config, log=train.log_print):
    """Статистики нормировки: из чекпойнта или пересчётом по train датасета.

    Архивные веса (learning/most_effective) писались до появления поля scaling —
    для них пересчёт повторяет обучение (тот же features.scaling_stats по тем же
    train-окнам после баланса) и требует датасета на диске.
    """
    params = config["input"]["mel"]
    if MODEL_SPECS[config["model"]][0] != "mel" or params["scale"] == "none":
        return None
    if checkpoint.get("scaling") is not None:
        return checkpoint["scaling"]
    log("нормировка по train: в чекпойнте нет статистик, пересчитываю по датасету (как при обучении)")
    store = data.Store()
    roles = data.role_indices(store)
    mel = features.mel_matrix(store.windows, features.mel_params(params))
    return features.scaling_stats(mel[roles["train"]], params["scale"])


def predict_files(model, config, device, files, scaling, collect=lambda rows: None):
    """Вероятности по окнам всех файлов; строки (файл, старт, вероятность) — в collect."""
    train.set_determinism(device)
    for path in files:
        windows, starts = cut_windows(path)
        inputs = features.Inputs(config, device, windows=windows, scaling=scaling)
        probabilities = window_probabilities(model, inputs)
        for start, probability in zip(starts, probabilities):
            collect((path, start, probability))
        del inputs


def load_model(checkpoint, config, device):
    """Модель из чекпойнта на устройстве, в режиме инференса."""
    model, _ = build_model(config["model"], config["model_params"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(torch.device(device))


def expand_files(arguments):
    """Аргументы-пути → список wav: каталоги раскрываются, порядок стабилен."""
    files = []
    for argument in arguments:
        path = Path(argument)
        if path.is_dir():
            found = sorted(path.glob("*.wav"))
            if not found:
                raise ValueError(f"В каталоге {path} нет wav-файлов")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"Нет такого файла или каталога: {path}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="model.pt или каталог прогона (рядом нужен protocol.json)")
    parser.add_argument("--files", nargs="+", required=True,
                        help="wav-файлы и/или каталоги с wav")
    parser.add_argument("--threshold", type=float, default=None,
                        help="порог тревоги (по умолчанию — рабочий порог чекпойнта)")
    parser.add_argument("--device", default=None,
                        help="cpu или cuda (по умолчанию — из protocol.json)")
    parser.add_argument("--out", type=Path, default=None,
                        help="csv с колонками file, start_s, probability, alarm")
    args = parser.parse_args()

    checkpoint, config, seed_dir = evaluate.load_checkpoint(args.checkpoint)
    if args.device is not None:
        config["device"] = args.device
    threshold = args.threshold if args.threshold is not None else checkpoint["threshold"]
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Порог вне [0, 1]: {threshold}")

    files = expand_files(args.files)
    scaling = scaling_of_checkpoint(checkpoint, config)
    model = load_model(checkpoint, config, config["device"])

    rows = []

    def collect(row):
        rows.append(row)

    predict_files(model, config, config["device"], files, scaling, collect)
    print(f"чекпойнт {seed_dir.parent.name}/{seed_dir.name}, порог {threshold:.2f}, "
          f"окон {len(rows)}")
    for path, start, probability in rows:
        print(f"  {Path(path).name:40s} {start:6.1f} с  p(дрон) = {probability:.4f}"
              f"{'  ТРЕВОГА' if probability >= threshold else ''}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent, prefix=".tmp-predict-") as temporary:
            stage = Path(temporary) / args.out.name
            with stage.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["file", "start_s", "probability", "alarm"])
                writer.writerows([[str(path), f"{start:.1f}", f"{probability:.6f}",
                                   int(probability >= threshold)]
                                  for path, start, probability in rows])
            stage.replace(args.out)
        print(f"таблица: {args.out}")


if __name__ == "__main__":
    main()
