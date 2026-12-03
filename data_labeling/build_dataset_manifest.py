import csv
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "dataset_manifest.csv"
SPLITS = ("train", "val", "test")
FIELDS = (
    "path", "source_path", "group_id", "dataset", "split", "label",
    "start_s", "end_s", "category", "src_file", "fold",
    "audibility_min", "audibility_max",
)


def load_windows(folder, dataset, label):
    with (HERE / folder / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        if row["split"] not in SPLITS or row["label"] != label:
            raise ValueError(f"Неожиданная выборка или метка в {folder}: {row}")
        path = HERE / folder / row["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Не найдено окно: {path}")
        row["path"] = path.relative_to(ROOT).as_posix()
        row["dataset"] = dataset
    return rows


def sample_train_negatives(rows, count):
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    # Фиксированный seed позволяет повторить отбор.
    # Квоты категорий отличаются максимум на одно окно.
    random = Random(42)
    categories = sorted(by_category)
    random.shuffle(categories)
    quota, remainder = divmod(count, len(categories))
    selected = []

    for index, category in enumerate(categories):
        size = quota + int(index < remainder)
        pool = sorted(by_category[category], key=lambda row: row["path"])
        if len(pool) < size:
            raise ValueError(f"Мало окон train в категории {category}: {len(pool)} из {size}")
        selected.extend(random.sample(pool, size))
    return selected


def main():
    positives = load_windows("salford_windows", "Salford", "drone")
    negatives = load_windows("esc50_windows", "ESC-50", "no_drone")

    # Проверяем исходные группы до отбора окон для train.
    group_splits = defaultdict(set)
    for row in positives + negatives:
        group_splits[row["group_id"]].add(row["split"])
    overlaps = [group for group, splits in group_splits.items() if len(splits) > 1]
    if overlaps:
        raise ValueError(f"Группы попали в разные выборки: {', '.join(sorted(overlaps))}")

    counts = Counter((row["split"], row["label"]) for row in positives + negatives)
    for split in SPLITS:
        if not counts[split, "drone"] or not counts[split, "no_drone"]:
            raise ValueError(f"Для {split} нужны окна обоих классов.")

    train_negatives = [row for row in negatives if row["split"] == "train"]
    selected = sample_train_negatives(train_negatives, counts["train", "drone"])
    rows = positives + selected + [row for row in negatives if row["split"] != "train"]
    rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["path"]))

    # Заменяем итоговый CSV после того, как он целиком записан.
    with TemporaryDirectory(dir=HERE) as temporary:
        path = Path(temporary) / OUTPUT.name
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        path.replace(OUTPUT)

    counts = Counter((row["split"], row["label"]) for row in rows)
    for split in SPLITS:
        print(f"{split}: drone={counts[split, 'drone']}, no_drone={counts[split, 'no_drone']}")
    print(f"Всего: {len(rows)} окон. Таблица: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
