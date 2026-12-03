import csv
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INTERVALS = HERE / "salford_intervals.csv"
OUTPUT = HERE / "salford_windows"

RATE = 16_000
WINDOW = RATE       # 1 секунда
HOP = RATE // 2     # 0,5 секунды


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    if OUTPUT.exists():
        raise SystemExit(f"Папка уже существует: {OUTPUT}. Переименуй её для нового прогона.")

    sources = read_rows(HERE / "salford_split_manifest.csv")
    marks = {
        (row["group_id"], int(row["start_s"])): row["label"]
        for row in read_rows(HERE / "salford_second_labels.csv")
    }
    intervals = defaultdict(list)
    for row in read_rows(INTERVALS):
        if row["status"] == "confirmed":
            intervals[row["group_id"]].append(row)

    if intervals.keys() != {row["group_id"] for row in sources}:
        raise ValueError("События в подтверждённых интервалах и таблице разбиения различаются.")

    counts = Counter()
    # Переносим готовую папку на постоянное место после обработки всех файлов.
    with TemporaryDirectory(dir=HERE) as temporary:
        stage = Path(temporary) / OUTPUT.name
        stage.mkdir()

        with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "path", "source_path", "group_id", "split", "label",
                "start_s", "end_s", "audibility_min", "audibility_max",
            ])

            for source in sources:
                group = source["group_id"]
                split = source["split"]
                source_path = Path(source["path"])
                audio, original_rate = sf.read(ROOT / source_path, dtype="float32")
                if audio.ndim != 1 or not np.isfinite(audio).all():
                    raise ValueError(f"Ожидался корректный моносигнал: {source_path}")

                # Приводим всю запись к 16 кГц с фильтрацией перед снижением частоты.
                divisor = gcd(RATE, original_rate)
                audio = resample_poly(audio, RATE // divisor, original_rate // divisor)
                (stage / split).mkdir(exist_ok=True)

                for interval in intervals[group]:
                    start = int(interval["start_s"]) * RATE
                    end = int(interval["end_s"]) * RATE
                    if interval["path"] != source["path"] or not 0 <= start < end <= len(audio):
                        raise ValueError(f"Некорректный интервал для {group}: {interval}")

                    # Берём только окна, целиком помещающиеся в интервал.
                    for offset in range(start, end - WINDOW + 1, HOP):
                        stop = offset + WINDOW
                        seconds = range(offset // RATE, (stop - 1) // RATE + 1)
                        labels = [marks.get((group, second)) for second in seconds]
                        if any(label not in {"1", "2", "3"} for label in labels):
                            raise ValueError(
                                f"Интервал расходится с разметкой: {group}, {offset / RATE} с"
                            )

                        # Убираем постоянное смещение, сохраняя масштаб сигнала.
                        window = audio[offset:stop]
                        window = window - window.mean()
                        path = Path(split) / f"{source_path.stem}_{offset:07d}.wav"
                        sf.write(stage / path, window, RATE, subtype="FLOAT")
                        writer.writerow([
                            path.as_posix(), source_path.as_posix(), group, split, "drone",
                            offset / RATE, stop / RATE, min(labels), max(labels),
                        ])
                        counts[split] += 1

        stage.rename(OUTPUT)

    for split in ("train", "val", "test"):
        print(f"{split}: {counts[split]} окон")
    print(f"Всего: {sum(counts.values())} окон. Папка: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
