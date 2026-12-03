"""Собрать список исходных записей и заготовку разметки Salford."""

import csv
import re
from pathlib import Path


# Пути считаются от расположения скрипта, поэтому запускать его можно из любой папки.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "data_analize" / "results"

# В предыдущем аудите сигналы этих файлов совпали. Сохраняем первый экземпляр.
SALFORD_KEEP = "46212081_Ed_3p_10_H00_N_C_nw_ev1_M5.wav"
SALFORD_DUPLICATE = "46212195_Ed_3p_10_H00_N_C_nw_ev1_M5.wav"

QUALITY_FIELDS = ("zero_fraction", "pcm16_limit_fraction", "mean", "rms")
MANIFEST_FIELDS = (
    "path", "dataset", "label", "group_id", "category", "src_file", "fold",
    *QUALITY_FIELDS,
)
INTERVAL_FIELDS = ("group_id", "path", "start_s", "end_s", "status")


def salford_sources():
    folder = RAW_DIR / "Salford"
    files = sorted(folder.glob("Ed_*_M5.wav")) + sorted(folder.glob("[0-9]*_Ed_*_M5.wav"))
    filenames = {path.name for path in files}
    if not filenames:
        raise ValueError(f"Не найдены записи M5 в {folder}")

    sources = {}
    for path in files:
        if path.name == SALFORD_DUPLICATE and SALFORD_KEEP in filenames:
            print(f"Пропущен подтверждённый дубль Salford: {path.name}")
            continue

        # Префикс архива и суффикс микрофона убираем только из ID события.
        event_id = re.sub(r"^[0-9]+_", "", path.stem).removesuffix("_M5")
        if event_id in sources:
            previous = sources[event_id]["path"]
            raise ValueError(f"Два файла M5 для события {event_id}: {previous}, {path.name}")

        sources[event_id] = {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "dataset": "Salford",
            "label": "drone",
            "group_id": f"salford:{event_id}",
        }

    return list(sources.values())


def esc50_sources():
    folder = RAW_DIR / "ESC-50-master"
    audio_dir = folder / "audio"
    # Если отчёт аудита есть, переносим измерения для последующего разбора ошибок.
    audit_path = RESULTS_DIR / "esc50_signal_audit.csv"
    audit = {}
    if audit_path.is_file():
        with audit_path.open(encoding="utf-8-sig", newline="") as file:
            audit = {row["file"]: row for row in csv.DictReader(file)}

    sources = []
    filenames = set()
    with (folder / "meta" / "esc50.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            filename = row["filename"]
            path = audio_dir / filename
            if filename in filenames:
                raise ValueError(f"Повтор имени в esc50.csv: {filename}")
            if not path.is_file():
                raise FileNotFoundError(f"Нет WAV из esc50.csv: {path}")
            if not row["src_file"]:
                raise ValueError(f"Нет src_file для {filename}")
            filenames.add(filename)

            sources.append({
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "dataset": "ESC-50",
                "label": "no_drone",
                # fold сохраняем для справки, группировать будем по исходной записи.
                "group_id": f"esc50:{row['src_file']}",
                "category": row["category"],
                "src_file": row["src_file"],
                "fold": row["fold"],
                **{field: audit.get(filename, {}).get(field, "") for field in QUALITY_FIELDS},
            })

    if not sources:
        raise ValueError("В esc50.csv нет записей")
    return sources


def write_csv(path, fields, rows, mode="w"):
    with path.open(mode, encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Сначала проверяем оба источника, затем записываем таблицы.
    salford = salford_sources()
    esc50 = esc50_sources()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RESULTS_DIR / "source_manifest.csv"
    write_csv(manifest_path, MANIFEST_FIELDS, salford + esc50)

    intervals_path = RESULTS_DIR / "salford_intervals.csv"
    # Пустые границы означают, что запись ещё не размечена.
    interval_rows = [
        {"group_id": row["group_id"], "path": row["path"], "status": "pending"}
        for row in salford
    ]
    try:
        # Режим x создаёт файл только один раз и защищает ручные правки.
        write_csv(intervals_path, INTERVAL_FIELDS, interval_rows, mode="x")
        print(f"Создан шаблон разметки: {intervals_path.relative_to(PROJECT_ROOT)}")
    except FileExistsError:
        print(f"Сохранён существующий файл разметки: {intervals_path.relative_to(PROJECT_ROOT)}")

    print(f"Salford: {len(salford)} событий")
    print(f"ESC-50: {len(esc50)} файлов, {len({row['src_file'] for row in esc50})} источников")
    print(f"Список исходных записей: {manifest_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка: {error}") from None