import hashlib
from collections import defaultdict
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/Salford"


def main():
    groups = defaultdict(list)
    files = sorted(
        path for path in DATA.iterdir()
        if path.suffix.lower() == ".wav"
        and "Ed_3p_10_H00_N_C_nw_ev" in path.name
        and path.stem.endswith("_M5")
    )

    for path in files:
        signal, sample_rate = sf.read(
            path, dtype="float64", always_2d=True
        )
        digest = hashlib.sha256(signal.tobytes()).hexdigest()
        key = (sample_rate, signal.shape, digest)
        groups[key].append(path.name)

        print(path.name)
        print(
            f"  частота={sample_rate}, "
            f"длительность={len(signal) / sample_rate:.3f} с"
        )
        print(f"  хеш сигнала={digest}")

    print("\nГруппы полностью совпадающих сигналов:")
    found = False
    for names in groups.values():
        if len(names) > 1:
            found = True
            print("\n".join(f"  {name}" for name in names))
            print()

    if not found:
        print("Полных совпадений не найдено.")


if __name__ == "__main__":
    main()
