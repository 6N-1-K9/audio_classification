import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/Salford"
OUTPUT = ROOT / "data_analize/results/salford_signal_audit.csv"


def main():
    rows = []
    duplicates = defaultdict(list)
    files = sorted(
        path for path in DATA.iterdir()
        if path.is_file() and path.suffix.lower() == ".wav"
    )

    for path in files:
        row = {
            "file": path.name,
            "role": (
                "calibration"
                if path.name.lower().startswith("calib")
                else "audio"
            ),
            "sample_rate": "",
            "channels": "",
            "frames": "",
            "duration_s": "",
            "nonfinite_samples": "",
            "peak_abs": "",
            "rms": "",
            "mean": "",
            "zero_fraction": "",
            "signal_sha256": "",
            "error": "",
        }

        try:
            signal, rate = sf.read(
                path, dtype="float64", always_2d=True
            )
            row.update(
                sample_rate=rate,
                channels=signal.shape[1],
                frames=len(signal),
                duration_s=len(signal) / rate,
                nonfinite_samples=int(
                    np.count_nonzero(~np.isfinite(signal))
                ),
            )

            digest = hashlib.sha256(
                signal.astype("<f8", copy=False).tobytes()
            ).hexdigest()
            row["signal_sha256"] = digest
            duplicates[
                (rate, signal.shape, digest)
            ].append(path.name)

            if signal.size and row["nonfinite_samples"] == 0:
                row.update(
                    peak_abs=float(np.max(np.abs(signal))),
                    rms=float(np.sqrt(np.mean(signal ** 2))),
                    mean=float(np.mean(signal)),
                    zero_fraction=float(np.mean(signal == 0)),
                )

        except (RuntimeError, ValueError, OSError) as error:
            row["error"] = str(error)

        rows.append(row)

    if not rows:
        raise SystemExit("WAV-файлы не найдены.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Проверено файлов: {len(rows)}")
    print("Ошибок чтения:", sum(bool(r["error"]) for r in rows))

    print("\nПроблемные записи:")
    problems = [
        r for r in rows
        if r["error"]
        or r["nonfinite_samples"]
        or r["frames"] == 0
        or r["peak_abs"] == 0
    ]
    for row in problems:
        print(row["file"], {
            key: row[key]
            for key in (
                "error", "nonfinite_samples", "frames", "peak_abs"
            )
        })
    if not problems:
        print("Пустых, полностью нулевых или нечисловых сигналов нет.")

    print("\nПолностью совпадающие сигналы:")
    repeated = [names for names in duplicates.values() if len(names) > 1]
    for names in repeated:
        print(" / ".join(names))
    if not repeated:
        print("Не найдены.")

    valid = [
        r for r in rows
        if r["role"] == "audio"
        and not r["error"]
        and r["nonfinite_samples"] == 0
        and r["rms"] != ""
    ]
    print("\nОсновные записи:")
    if valid:
        for field in ("peak_abs", "rms", "mean", "zero_fraction"):
            values = [r[field] for r in valid]
            print(f"{field}: {min(values):.6g} … {max(values):.6g}")

    print(f"\nОтчёт: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
