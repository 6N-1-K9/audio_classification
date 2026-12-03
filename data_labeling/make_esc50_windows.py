import csv
from collections import Counter
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE_MANIFEST = ROOT / "data_analize" / "results" / "source_manifest.csv"
OUTPUT = HERE / "esc50_windows"

CATEGORIES = {
    "helicopter", "airplane", "engine", "chainsaw", "insects", "vacuum_cleaner",
    "wind", "rain", "chirping_birds", "crickets", "dog", "footsteps",
    "train", "siren", "car_horn",
}
FOLD_SPLIT = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
RATE = 16_000
WINDOW = RATE
HOP = RATE // 2


def main():
    if OUTPUT.exists():
        raise SystemExit(f"Папка уже существует: {OUTPUT}. Переименуй её для нового прогона.")

    with SOURCE_MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        sources = [
            row for row in csv.DictReader(file)
            if row["dataset"] == "ESC-50" and row["category"] in CATEGORIES
        ]

    missing = CATEGORIES - {row["category"] for row in sources}
    if missing:
        raise ValueError(f"В списке исходников нет категорий: {', '.join(sorted(missing))}")

    # Все клипы одного src_file идут в одну выборку.
    # При конфликте берём наименьший исходный fold группы.
    group_folds = {}
    for row in sources:
        src_file = row["src_file"]
        fold = int(row["fold"])
        group_folds[src_file] = min(fold, group_folds.get(src_file, fold))

    file_counts = Counter()
    window_counts = Counter()
    silent_counts = Counter()

    # Сначала собираем результат во временной папке, затем переносим целиком.
    with TemporaryDirectory(dir=HERE) as temporary:
        stage = Path(temporary) / OUTPUT.name
        stage.mkdir()
        with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "path", "source_path", "group_id", "split", "label",
                "start_s", "end_s", "category", "src_file", "fold",
            ])

            for row in sources:
                split = FOLD_SPLIT[group_folds[row["src_file"]]]
                source_path = Path(row["path"])
                original, original_rate = sf.read(ROOT / source_path, dtype="float32")
                if original.ndim != 1 or not np.isfinite(original).all():
                    raise ValueError(f"Ожидался корректный моносигнал: {source_path}")

                divisor = gcd(RATE, original_rate)
                audio = resample_poly(original, RATE // divisor, original_rate // divisor)
                (stage / split).mkdir(exist_ok=True)
                file_counts[split] += 1

                for offset in range(0, len(audio) - WINDOW + 1, HOP):
                    stop = offset + WINDOW
                    original_start = offset * original_rate // RATE
                    original_stop = stop * original_rate // RATE

                    # Проверяем цифровую тишину по исходным отсчётам окна.
                    if not np.any(original[original_start:original_stop]):
                        silent_counts[split] += 1
                        continue

                    window = audio[offset:stop]
                    window = window - window.mean()
                    path = Path(split) / f"{source_path.stem}_{offset:07d}.wav"
                    sf.write(stage / path, window, RATE, subtype="FLOAT")
                    writer.writerow([
                        path.as_posix(), row["path"], row["group_id"], split, "no_drone",
                        offset / RATE, stop / RATE, row["category"], row["src_file"], row["fold"],
                    ])
                    window_counts[split] += 1

        stage.rename(OUTPUT)

    for split in ("train", "val", "test"):
        print(
            f"{split}: {file_counts[split]} клипов, {window_counts[split]} окон, "
            f"пропущено нулевых: {silent_counts[split]}"
        )
    print(f"Таблица: {(OUTPUT / 'manifest.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
