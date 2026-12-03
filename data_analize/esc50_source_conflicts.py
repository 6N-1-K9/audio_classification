import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/raw/ESC-50-master/meta/esc50.csv"


def main():
    with METADATA.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    sources = {}
    for row in rows:
        source = row["src_file"]
        if source not in sources:
            sources[source] = []
        sources[source].append(row)

    for source, items in sorted(sources.items()):
        folds = set()
        for row in items:
            folds.add(row["fold"])

        if len(folds) <= 1:
            continue

        print(f"\nsrc_file={source}, folds={sorted(folds)}")
        for row in items:
            print(
                f"  {row['filename']} | "
                f"class={row['category']} | "
                f"fold={row['fold']} | take={row['take']}"
            )


if __name__ == "__main__":
    main()
