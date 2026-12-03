import csv
from collections import Counter
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data_analize" / "results"
DATASETS = {
    "Salford": ROOT / "data/raw/Salford",
    "ESC-50": ROOT / "data/raw/ESC-50-master/audio",
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset, directory in DATASETS.items():
        files = sorted(
            path for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        print(f"\n{dataset}: найдено WAV — {len(files)}")

        dataset_rows = []
        for path in files:
            row = {
                "dataset": dataset,
                "path": str(path.relative_to(ROOT)),
                "role": (
                    "calibration"
                    if dataset == "Salford"
                    and path.name.lower().startswith("calib")
                    else "audio"
                ),
                "sample_rate": "",
                "channels": "",
                "frames": "",
                "duration_s": "",
                "subtype": "",
                "error": "",
            }

            try:
                info = sf.info(path)
                row.update(
                    sample_rate=info.samplerate,
                    channels=info.channels,
                    frames=info.frames,
                    duration_s=info.duration,
                    subtype=info.subtype,
                )
            except (RuntimeError, ValueError, OSError) as error:
                row["error"] = str(error)

            dataset_rows.append(row)

        rows.extend(dataset_rows)
        valid = [row for row in dataset_rows if not row["error"]]

        print(f"Заголовки прочитаны: {len(valid)}")
        print(f"Ошибок чтения заголовков: {len(files) - len(valid)}")
        print("Назначение:", dict(Counter(
            row["role"] for row in dataset_rows
        )))

        for field in ("sample_rate", "channels", "subtype"):
            print(f"{field}:", dict(Counter(
                row[field] for row in valid
            )))

        if valid:
            durations = [row["duration_s"] for row in valid]
            print(
                "Длительность файлов: "
                f"{min(durations):.3f}–{max(durations):.3f} с"
            )
            print(
                "Сумма длительностей файлов: "
                f"{sum(durations) / 3600:.3f} ч"
            )

    if not rows:
        raise SystemExit("WAV не найдены. Проверь расположение данных.")

    report = OUTPUT / "audio_inventory.csv"
    with report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nТаблица сохранена: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
