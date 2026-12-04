"""Прослушивание QC-списков нарезки v2: файлы подряд через ffplay, вердикт y/n.

Запуск из корня проекта:
    .venv/bin/python data_labeling/qc_listen.py

После каждого файла: y — дрон/фон на месте, n — не то, r — проиграть ещё раз,
q — выйти (набранный прогресс уже сохранён). Вердикты пишутся сразу после ввода
в reports/tables/qc_verdicts.csv; уже оценённые файлы при повторном запуске
пропускаются — можно продолжать с места обрыва.

Тихие записи Salford могут потребовать громкости: --gain 10 поднимет
громкость проигрывания на 10 дБ (на сами файлы не влияет).
"""
import argparse
import csv
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DEFAULT_LISTS = (
    ROOT / "reports/tables/salford_qc_listening_short.csv",  # suspect-отрезки: M5 + 2 микрофона
    ROOT / "reports/tables/salford_qc_listening.csv",        # из полного берём только выборки
    ROOT / "reports/tables/esc50_cow_listening.csv",         # клипы новой категории cow
)
# В полном списке 1623 suspect-окна — их покрывает компактный план, иначе не повторяем
KEEP_REASONS = {"full_interval_vyborka", "control"}


def load_tasks(lists):
    """Пути файлов из списков (колонка path или window), без повторов."""
    tasks, seen = [], set()
    for list_path in lists:
        with list_path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                reason = row.get("reason")
                if reason is not None and reason not in KEEP_REASONS:
                    continue
                path = row.get("path") or row.get("window")
                if not path or path in seen:
                    continue
                seen.add(path)
                tasks.append(path)
    return tasks


def load_verdicts(out_path):
    judged = {}
    if out_path.exists():
        with out_path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                judged[row["path"]] = row["verdict"]
    return judged


def main():
    parser = argparse.ArgumentParser(description="QC-прослушивание: ffplay подряд, вердикт y/n.")
    parser.add_argument("--lists", nargs="*", type=Path, default=list(DEFAULT_LISTS),
                        help="csv-списки (колонка path или window); по умолчанию — все три")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/tables/qc_verdicts.csv",
                        help="куда писать вердикты (appended, прогресс сохраняется)")
    parser.add_argument("--gain", type=float, default=0.0,
                        help="подъём громкости проигрывания, дБ (файлы не меняются)")
    args = parser.parse_args()

    if not shutil.which("ffplay"):
        raise SystemExit("Нет ffplay. На Ubuntu: sudo apt install ffmpeg")

    tasks = load_tasks(args.lists)
    judged = load_verdicts(args.out)
    todo = [p for p in tasks if judged.get(p) not in ("y", "n")]
    print(f"файлов в списках: {len(tasks)} | уже оценено: {len(tasks) - len(todo)} "
          f"| к прослушиванию: {len(todo)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    need_header = not args.out.exists()
    out = args.out.open("a", encoding="utf-8", newline="")
    writer = csv.writer(out)
    if need_header:
        writer.writerow(["path", "verdict"])

    try:
        for i, path in enumerate(todo, start=1):
            full = ROOT / path
            if not full.exists():
                print(f"[{i}/{len(todo)}] файла нет, пропускаю: {path}")
                continue
            name = f"{Path(path).parent.name}/{Path(path).name}"
            while True:
                cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
                if args.gain:
                    cmd += ["-af", f"volume={args.gain}dB"]
                subprocess.run([*cmd, str(full)], check=False)
                answer = input(f"[{i}/{len(todo)}] {name} — y/n (r ещё раз, q выход): ").strip().lower()
                if answer == "r":
                    continue
                if answer in ("y", "n", "q"):
                    break
                print("  нужен y, n, r или q")
            if answer == "q":
                break
            writer.writerow([path, answer])
            out.flush()   # вердикт живёт на диске сразу: обрыв не теряет прогресс
    finally:
        out.close()

    judged = load_verdicts(args.out)
    bad = sorted(p for p, v in judged.items() if v == "n")
    print(f"итог: оценено {len(judged)} из {len(tasks)} | 'n': {len(bad)}")
    for p in bad:
        print("  n:", p)


if __name__ == "__main__":
    main()
