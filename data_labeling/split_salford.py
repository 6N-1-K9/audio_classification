import csv
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE_MANIFEST = ROOT / "data_analize" / "results" / "source_manifest.csv"
SECOND_LABELS = HERE / "salford_second_labels.csv"
OUTPUT = HERE / "salford_split_manifest.csv"

# Серия — события с одинаковым ID до суффикса _ev1, _ev2 и т. д.
# Все повторы одной серии отправляем в одну часть выборки.
SERIES_SPLIT = {
    "salford:Ed_3p_10_F15_N_W_dw": "val",
    "salford:Ed_3p_10_H00_N_C_nw": "train",
    "salford:Ed_Fp_10_F15_N_W_dw": "train",
    "salford:Ed_M3_10_F15_N_E_dw": "train",
    "salford:Ed_M3_10_H00_N_C_nw": "val",
    "salford:Ed_M3_10_H00_Y_C_nw": "test",
    "salford:Ed_Yn_10_F15_Y_W_dw": "test",
    "salford:Ed_Yn_10_H00_Y_C_nw": "train",
}
EXPECTED_EVENTS = {"train": 12, "val": 4, "test": 4}


def main():
    with SOURCE_MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = [*reader.fieldnames, "series_id", "split"]
        rows = [row for row in reader if row["dataset"] == "Salford"]

    events = {}
    for row in rows:
        group_id = row["group_id"]
        series_id = group_id.rsplit("_ev", 1)[0]
        if group_id in events:
            raise ValueError(f"Повтор события в списке исходников: {group_id}")
        if series_id not in SERIES_SPLIT:
            raise ValueError(f"Неизвестная серия Salford: {series_id}")

        row["series_id"] = series_id
        row["split"] = SERIES_SPLIT[series_id]
        events[group_id] = row

    event_counts = Counter(row["split"] for row in rows)
    if event_counts != EXPECTED_EVENTS:
        raise ValueError(f"Ожидалось {EXPECTED_EVENTS}, получено {dict(event_counts)}")

    # Секундные метки нужны для сводки по слышимости в каждой части.
    seconds = defaultdict(Counter)
    labeled_events = set()
    with SECOND_LABELS.open(encoding="utf-8-sig", newline="") as file:
        for label in csv.DictReader(file):
            group_id = label["group_id"]
            event = events.get(group_id)
            if event is None or event["path"] != label["path"]:
                raise ValueError(f"Метка не соответствует списку исходников: {group_id}")
            labeled_events.add(group_id)
            seconds[event["split"]][label["label"]] += 1

    missing = events.keys() - labeled_events
    if missing:
        raise ValueError(f"Нет секундных меток для событий: {', '.join(sorted(missing))}")

    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    for split in EXPECTED_EVENTS:
        hover = sum(row["split"] == split and "_H00_" in row["series_id"] for row in rows)
        flyovers = event_counts[split] - hover
        marks = ", ".join(f"{label}: {seconds[split][label]}" for label in ("1", "2", "3"))
        print(f"{split:5} | пролёты: {flyovers}, зависания: {hover} | секунды по меткам {marks}")

    print(f"Таблица: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
