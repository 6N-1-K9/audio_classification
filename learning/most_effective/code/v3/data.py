"""Данные датасета v2 для движка v3: манифест, баланс 1:1, все окна в памяти.

Источники те же, что в learning/v2: манифест data_labeling/v2/dataset_manifest_v2.csv
(11 361 окно) и пробник probe_salford_negatives (603 окна Salford вне интервалов
дрона — для пробы «дрон или характер записи»). Данные, сплит и правило баланса 1:1
(отбросить позитивы; состав отброса фиксирован seed 42) не меняются — это решения
пользователя от 04.12.2026.

Отличие от v2 — только подача: все окна один раз читаются с диска и лежат в памяти
одним массивом float32. Модуль намеренно не импортирует torch: массив загружает
родительский процесс sweep.py, а дочерние получают его через fork общей копией —
а не по 727 МБ на каждый прогон.
"""

import csv
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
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


def series_of(row):
    """Серия — события с общим стволом до «_evN» (один дрон в одном режиме полёта)."""
    return event_of(row).rsplit("_ev", 1)[0]


def is_hover(row):
    """Зависание (H00) или пролёт (F15) — по имени события."""
    return "_H00_" in row["group_id"]


def positive_drop_paths(rows, seed=BALANCE_SEED):
    """Пути позитивов, отбрасываемых ради строгого 1:1 в каждом сплите.

    Алгоритм порождает тот же список, что learning/v2/data.py (один Random на все
    сплиты в порядке train → val → test, позитивы в порядке манифеста); проверка
    совпадения — checks.py. Отброс фиксирован один раз и от seed обучения не зависит.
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
    сверку с v2.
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


def select_train_rows(rows, events=None, mics=None):
    """Позитивы train, ограниченные списком событий и микрофонов; негативы не трогаем.

    Нужно для кривых обучения «сколько данных хватит»: события задают разнообразие,
    микрофоны — количество записей тех же полётов. None — ограничений нет.
    """
    selected = []
    for row in rows:
        if row["split"] != "train" or row["label"] != "drone":
            continue
        if events is not None and event_of(row) not in events:
            continue
        if mics is not None and row["mic"] not in mics:
            continue
        selected.append(row)
    return selected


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
    drop = positive_drop_paths(store.rows)
    for split in SPLITS:
        print(f"  {split}: отброшено позитивов {len(drop[split])}")
    print(f"массив окон: {store.windows.shape}, {store.windows.dtype}")
