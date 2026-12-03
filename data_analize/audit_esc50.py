import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/ESC-50-master"
OUTPUT = ROOT / "data_analize/results/esc50_signal_audit.csv"


def main():
    with (DATA / "meta/esc50.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        metadata = list(csv.DictReader(file))

    rows = []
    duplicates = defaultdict(list)

    for index, item in enumerate(metadata, start=1):
        path = DATA / "audio" / item["filename"]
        row = {
            "file": path.name,
            "category": item["category"],
            "src_file": item["src_file"],
            "fold": item["fold"],
            "sample_rate": "",
            "frames": "",
            "channels": "",
            "subtype": "",
            "duration_s": "",
            "nonfinite_samples": "",
            "peak_abs": "",
            "rms": "",
            "mean": "",
            "zero_fraction": "",
            "pcm16_limit_fraction": "",
            "signal_sha256": "",
            "error": "",
        }

        try:
            with sf.SoundFile(path) as file:
                rate = file.samplerate
                subtype = file.subtype
                signal = file.read(dtype="float64", always_2d=True)

            row.update(
                sample_rate=rate,
                frames=len(signal),
                channels=signal.shape[1],
                subtype=subtype,
                duration_s=len(signal) / rate,
                nonfinite_samples=int(
                    np.count_nonzero(~np.isfinite(signal))
                ),
            )

            digest = hashlib.sha256(
                signal.astype("<f8", copy=False).tobytes()
            ).hexdigest()
            row["signal_sha256"] = digest
            key = (rate, signal.shape, digest)
            duplicates[key].append(path.name)

            if signal.size and row["nonfinite_samples"] == 0:
                row.update(
                    peak_abs=float(np.max(np.abs(signal))),
                    rms=float(np.sqrt(np.mean(signal ** 2))),
                    mean=float(np.mean(signal)),
                    zero_fraction=float(np.mean(signal == 0)),
                )

                if subtype == "PCM_16":
                    at_limit = (
                        (signal == -1.0)
                        | (signal == 32767 / 32768)
                    )
                    row["pcm16_limit_fraction"] = float(
                        np.mean(at_limit)
                    )

        except (RuntimeError, ValueError, OSError) as error:
            row["error"] = str(error)

        rows.append(row)

        if index % 500 == 0:
            print(f"Обработано: {index}/{len(metadata)}")

    if not rows:
        raise SystemExit("Метаданные не содержат записей.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nПроблемные записи:")
    problems = []
    for row in rows:
        if (
            row["error"]
            or row["nonfinite_samples"]
            or row["frames"] == 0
            or row["peak_abs"] == 0
        ):
            problems.append(row)
            print(
                row["file"],
                "error:", row["error"],
                "nonfinite:", row["nonfinite_samples"],
                "frames:", row["frames"],
                "peak:", row["peak_abs"],
            )

    if not problems:
        print("Пустых, полностью нулевых и нечисловых сигналов нет.")

    print("\nПолностью совпадающие сигналы:")
    repeated = []
    for names in duplicates.values():
        if len(names) > 1:
            repeated.append(names)
            print(" / ".join(names))

    if not repeated:
        print("Не найдены.")

    valid = []
    for row in rows:
        if (
            not row["error"]
            and row["nonfinite_samples"] == 0
            and row["rms"] != ""
        ):
            valid.append(row)

    if valid:
        print("\nДиапазоны показателей:")
        for field in ("peak_abs", "rms", "mean", "zero_fraction"):
            values = [row[field] for row in valid]
            print(f"{field}: {min(values):.6g} … {max(values):.6g}")

        print("\nПять файлов с наибольшей долей нулей:")
        ordered = sorted(
            valid, key=lambda row: row["zero_fraction"], reverse=True
        )
        for row in ordered[:5]:
            print(
                row["file"], row["category"],
                f"zero_fraction={row['zero_fraction']:.2%}"
            )

        pcm16 = []
        for row in valid:
            if row["pcm16_limit_fraction"] != "":
                pcm16.append(row)

        print("\nПять PCM16-файлов с наибольшей долей граничных значений:")
        ordered = sorted(
            pcm16,
            key=lambda row: row["pcm16_limit_fraction"],
            reverse=True,
        )
        for row in ordered[:5]:
            print(
                row["file"], row["category"],
                f"limit_fraction={row['pcm16_limit_fraction']:.4%}"
            )

    print(f"\nОтчёт: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
