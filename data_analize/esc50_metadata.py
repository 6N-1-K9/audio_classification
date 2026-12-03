import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/ESC-50-master"


def main():
    with (DATA / "meta/esc50.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        print("Столбцы:", reader.fieldnames)
        rows = list(reader)

    classes = Counter()
    folds = Counter()
    sources_by_class = {}
    folds_by_source = {}
    filenames = []

    for row in rows:
        category = row["category"]
        source = row["src_file"]
        fold = row["fold"]

        classes[category] += 1
        folds[fold] += 1
        filenames.append(row["filename"])

        if category not in sources_by_class:
            sources_by_class[category] = set()
        sources_by_class[category].add(source)

        if source not in folds_by_source:
            folds_by_source[source] = set()
        folds_by_source[source].add(fold)

    print(f"\nСтрок метаданных: {len(rows)}")
    print(f"Классов: {len(classes)}")
    print(f"Исходных записей по src_file: {len(folds_by_source)}")
    print(f"Повторных имён файлов: {len(filenames) - len(set(filenames))}")
    print("Файлов по fold:", dict(sorted(folds.items())))

    print("\nКлассы: число файлов / число исходных записей")
    for category in sorted(classes):
        source_count = len(sources_by_class[category])
        print(f"{category}: {classes[category]} / {source_count}")

    print("\nПроверка наличия аудио:")
    listed = set(filenames)
    actual = set()
    for path in (DATA / "audio").glob("*.wav"):
        actual.add(path.name)

    missing = listed - actual
    extra = actual - listed

    print(f"Указаны в CSV, но отсутствуют: {len(missing)}")
    print(f"Есть в audio, но отсутствуют в CSV: {len(extra)}")

    for name in sorted(missing):
        print("  Нет файла:", name)
    for name in sorted(extra):
        print("  Нет строки CSV:", name)

    print("\nИсходные записи, попавшие в несколько fold:")
    conflicts = 0
    for source, source_folds in sorted(folds_by_source.items()):
        if len(source_folds) > 1:
            conflicts += 1
            print(source, sorted(source_folds))

    print(f"Всего таких исходных записей: {conflicts}")


if __name__ == "__main__":
    main()
