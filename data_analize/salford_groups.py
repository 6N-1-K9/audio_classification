import csv
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data_analize/results/audio_inventory.csv"
OUTPUT = ROOT / "data_analize/results/salford_groups.csv"


def main():
    groups = defaultdict(list)
    unmatched = []

    with REPORT.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["dataset"] != "Salford":
                continue
            if row["role"] == "calibration" or row["error"]:
                continue

            name = Path(row["path"]).stem
            match = re.fullmatch(r"(.+)_M(\d+)", name)
            if match is None:
                unmatched.append(name)
                continue

            group, microphone = match.groups()
            groups[group].append((int(microphone), row))

    results = []
    for group, items in sorted(groups.items()):
        durations = [float(row["duration_s"]) for _, row in items]
        microphones = sorted(mic for mic, _ in items)
        result = {
            "name_group": group,
            "files": len(items),
            "microphone_suffixes": ",".join(map(str, microphones)),
            "min_duration_s": min(durations),
            "max_duration_s": max(durations),
        }
        results.append(result)

        print(
            f"{group}: файлов={len(items)}, "
            f"M={microphones}, "
            f"длительность={min(durations):.3f}–"
            f"{max(durations):.3f} с"
        )

    print(f"\nПредварительных групп: {len(groups)}")
    print(f"Файлов в группах: {sum(map(len, groups.values()))}")
    print(f"Не подошли под шаблон: {len(unmatched)}")
    for name in unmatched:
        print("  ", name)

    if results:
        with OUTPUT.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"Таблица: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
