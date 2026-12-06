"""Данные датасета v2 для кода исполнения: манифест, баланс 1:1, все окна в памяти.

Порт learning/v3/data.py (снимок — learning/most_effective/code/v3/data.py) без
механики экспериментов этапа пп.10–11: фолды кросс-валидации, отбор train по
событиям и микрофонам и случайные метки были диагностическими ветками v5 и в код
исполнения не входят. Всё, что влияет на числа, перенесено без изменений:
манифест data_labeling/v2/dataset_manifest_v2.csv (11 361 окно), пробник
probe_salford_negatives (603 окна Salford вне интервалов дрона), правило баланса
1:1 «отбросить позитивы» (состав отброса фиксирован seed 42, от seed обучения не
зависит). Данные, сплит и баланс — решения пользователя от 04.12.2026, не меняются.

Как в v3, модуль не импортирует torch: окна — обычный массив float32, тензор
из него собирает features.Inputs.
"""

import csv
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data_labeling" / "v2"
MANIFEST = V2 / "dataset_manifest_v2.csv"
PROBE_MANIFEST = V2 / "probe_salford_negatives" / "manifest.csv"
MEL_DIR = V2 / "mel_features"
SAMPLE_RATE = 16_000
SPLITS = ("train", "val", "test")
LABELS = {"no_drone": 0, "drone": 1}
BALANCE_SEED = 42
REQUIRED = ("path", "source_path", "group_id", "split", "label", "start_s", "end_s", "mic")
# Пробник устроен так же, но без служебных столбцов датасета (dataset, category).
DATASET_ONLY = ("dataset", "category")


def read_rows(path, required=REQUIRED):
    """Строки csv-манифеста с проверкой обязательных столбцов."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = [column for column in required if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"В {path.name} нет столбцов: {missing}")
        return list(reader)


def load_manifest():
    """Строки манифеста v2 в порядке файла; проверяет сплиты, метки и дубликаты."""
    rows = read_rows(MANIFEST, REQUIRED + DATASET_ONLY)
    seen = set()
    for row in rows:
        if row["split"] not in SPLITS or row["label"] not in LABELS:
            raise ValueError(f"Неизвестная выборка или метка: {row}")
        if row["path"] in seen:
            raise ValueError(f"Дубль окна в манифесте: {row['path']}")
        seen.add(row["path"])
    return rows


def load_probe(manifest_rows):
    """Строки пробника; пересечение с манифестом — ошибка, а не молчаливое склеивание."""
    rows = read_rows(PROBE_MANIFEST)
    dataset_paths = {row["path"] for row in manifest_rows}
    overlap = [row["path"] for row in rows if row["path"] in dataset_paths]
    if overlap:
        raise ValueError(f"Пробник пересекается с датасетом, например: {overlap[0]}")
    for row in rows:
        if row["split"] not in SPLITS or row["label"] != "no_drone":
            raise ValueError(f"Неизвестная выборка или метка пробника: {row}")
    return rows


def event_of(row):
    """Имя события Salford без префикса источника: Ed_<дрон>_10_<режим>_..._ev<N>."""
    return row["group_id"].removeprefix("salford:")


def positive_drop_paths(rows, seed=BALANCE_SEED):
    """Пути позитивов, отбрасываемых ради строгого 1:1 в каждом сплите.

    Алгоритм порождает тот же список, что learning/v2/data.py (один Random на все
    сплиты в порядке train → val → test, позитивы в порядке манифеста); проверка
    совпадения — checks.py в архиве. Отброс фиксирован один раз и от seed
    обучения не зависит.
    """
    drop = {}
    rng = random.Random(seed)
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        positives = [row["path"] for row in split_rows if row["label"] == "drone"]
        negatives = sum(row["label"] == "no_drone" for row in split_rows)
        excess = len(positives) - negatives
        if excess < 0:
            raise ValueError(
                f"В {split} негативов больше позитивов ({negatives} > {len(positives)}) "
                f"— правило 1:1 неприменимо"
            )
        drop[split] = set(rng.sample(positives, excess)) if excess else set()
    return drop


def load_windows(rows, workers=8):
    """Все окна одним массивом (N, 16000) float32 в порядке строк.

    Чтение в пуле потоков: soundfile отдаёт GIL во время чтения с диска.
    Формат каждого окна проверяется — иначе молчаливая пересборка сломала бы
    воспроизведение чисел этапа пп.10–11.
    """
    def read(row):
        audio, sample_rate = sf.read(ROOT / row["path"], dtype="float32")
        if sample_rate != SAMPLE_RATE or audio.shape != (SAMPLE_RATE,):
            raise ValueError(f"Ожидалось секундное моноокно на 16 кГц: {row['path']}")
        if not np.isfinite(audio).all():
            raise ValueError(f"Неконечные отсчёты: {row['path']}")
        return audio

    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(read, rows)))


def class_counts(rows):
    """Счётчик {drone: n, no_drone: n} по строкам."""
    return Counter(row["label"] for row in rows)


def role_indices(store):
    """Индексы строк манифеста по ролям прогона (в порядке манифеста).

    Роли протокола v2, без экспериментальных веток v3/v5:
      train  — train после отброса лишних позитивов (баланс 1:1, seed 42);
      select — val после отброса: по нему выбираются порог (аргмакс F1);
      val, test — те же сплиты после отброса: метрики протокола;
      val_full, test_full — полные сплиты (отброшенные окна тоже дроны);
      probe_<split> — строки пробника того же сплита.

    train дополнительно нужен признакам: статистики нормировки (scale у 2D CNN)
    считаются только по train — статистика val/test в нормировке была бы утечкой.
    """
    rows = store.rows
    split = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    drop = positive_drop_paths(rows)
    dropped = np.array([row["path"] in drop[row["split"]] for row in rows])

    def indices(mask):
        return np.flatnonzero(mask).astype(np.int64)

    roles = {
        "train": indices((split == "train") & ~dropped),
        "select": indices((split == "val") & ~dropped),
        "val": indices((split == "val") & ~dropped),
        "test": indices((split == "test") & ~dropped),
        "val_full": indices(split == "val"),
        "test_full": indices(split == "test"),
    }
    for probe_split in SPLITS:
        roles[f"probe_{probe_split}"] = np.array(
            [index for index, row in enumerate(store.probe_rows) if row["split"] == probe_split],
            dtype=np.int64,
        )
    return roles


class Store:
    """Манифест, пробник и окна в памяти; индекс строки манифеста — общий ключ всех наборов."""

    def __init__(self, manifest_rows=None):
        self.rows = manifest_rows if manifest_rows is not None else load_manifest()
        self.probe_rows = load_probe(self.rows)
        self.windows = load_windows(self.rows)
        self.probe_windows = load_windows(self.probe_rows)
        self.path_index = {row["path"]: index for index, row in enumerate(self.rows)}
        if len(self.windows) != len(self.rows) or len(self.probe_windows) != len(self.probe_rows):
            raise ValueError("Число окон не совпадает с числом строк манифеста")

    def split_indices(self, split):
        """Индексы строк сплита в порядке манифеста."""
        return [index for index, row in enumerate(self.rows) if row["split"] == split]


if __name__ == "__main__":
    store = Store()
    print(f"окон датасета: {len(store.rows)}, окон пробника: {len(store.probe_rows)}")
    for split in SPLITS:
        counts = class_counts([row for row in store.rows if row["split"] == split])
        print(f"  {split}: drone={counts['drone']}, no_drone={counts['no_drone']}")
    roles = role_indices(store)
    print(f"  train после баланса: {len(roles['train'])}, select: {len(roles['select'])}")
    print(f"массив окон: {store.windows.shape}, {store.windows.dtype}")
