"""Консольная разметка записей Salford по секундам."""

import csv
import fcntl
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "data_analize" / "results" / "source_manifest.csv"
LABELS_PATH = HERE / "salford_second_labels.csv"
FIELDS = ("group_id", "path", "start_s", "end_s", "label")
LABELS = {"0", "1", "2", "3", "?"}


@dataclass(frozen=True)
class Recording:
    group_id: str
    path: str
    frames: int
    sample_rate: int

    @property
    def seconds(self):
        # Округляем вверх, чтобы включить неполную последнюю секунду.
        return (self.frames + self.sample_rate - 1) // self.sample_rate


def load_recordings():
    recordings = []
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["dataset"] != "Salford":
                continue
            info = sf.info(ROOT / row["path"])
            if info.channels != 1 or info.frames == 0:
                raise ValueError(f"Ожидалась непустая монозапись: {row['path']}")
            recordings.append(Recording(
                row["group_id"], row["path"], info.frames, info.samplerate
            ))

    if not recordings:
        raise ValueError("В списке исходников нет записей Salford.")
    return recordings


def label_key(row):
    return row["group_id"], row["path"], int(row["start_s"])


def load_labels():
    if not LABELS_PATH.exists():
        return {}
    with LABELS_PATH.open(encoding="utf-8-sig", newline="") as file:
        return {label_key(row): row for row in csv.DictReader(file)}


def save_labels(labels):
    # Сначала полностью записываем временный файл, затем заменяем CSV.
    # При прерывании записи предыдущая версия таблицы сохраняется.
    temporary = LABELS_PATH.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(labels):
            writer.writerow(labels[key])
    temporary.replace(LABELS_PATH)


def play(audio, sample_rate):
    # Передаём проигрывателю ровно те отсчёты, которые нужно услышать.
    # Формат f32le сохраняет исходный масштаб и частоту WAV.
    result = subprocess.run(
        [
            "ffplay", "-nodisp", "-autoexit", "-loglevel", "error",
            "-f", "f32le", "-sample_rate", str(sample_rate),
            "-ch_layout", "mono", "-i", "pipe:0",
        ],
        input=audio.astype("<f4", copy=False).tobytes(),
        stderr=subprocess.PIPE,
    )
    if result.returncode or result.stderr:
        details = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Ошибка проигрывания (ffplay): {details or result.returncode}")


def label_recording(recording, labels):
    prefix = (recording.group_id, recording.path)
    second = next(
        (s for s in range(recording.seconds) if (*prefix, s) not in labels),
        0,
    )
    audio, sample_rate = sf.read(ROOT / recording.path, dtype="float32")
    print(f"\n{Path(recording.path).name}")

    # При первом открытии слушаем запись целиком. При продолжении сразу
    # переходим к первой секунде без метки. Команда w повторяет всю запись.
    if (*prefix, 0) not in labels:
        print("Прослушивание всей записи…", flush=True)
        play(audio, sample_rate)

    print("0 — не слышно, 1 — слабо, 2 — отчётливо, 3 — выделяется, ? — сомнение")
    print("r — повтор, b — назад, w — вся запись, q — список записей")

    while second < recording.seconds:
        start = second * sample_rate
        end = min(start + sample_rate, len(audio))
        end_s = f"{end / sample_rate:.9f}".rstrip("0").rstrip(".")
        key = (*prefix, second)
        current = labels.get(key, {}).get("label", "—")
        print(f"\n{second}–{end_s} с  |  сохранённая метка: {current}", flush=True)
        play(audio[start:end], sample_rate)

        while True:
            command = input("Метка или команда > ").strip().lower()
            if command in LABELS | {"r", "b", "w", "q"}:
                break
            print("Введи 0, 1, 2, 3, ?, r, b, w или q.")

        if command == "q":
            return
        if command == "b":
            second = max(0, second - 1)
        elif command == "w":
            play(audio, sample_rate)
        elif command in LABELS:
            labels[key] = {
                "group_id": recording.group_id,
                "path": recording.path,
                "start_s": second,
                "end_s": end_s,
                "label": command,
            }
            save_labels(labels)
            second += 1
        # При r индекс не меняется, поэтому цикл повторяет ту же секунду.

    print("Дошли до конца записи. Метки сохранены.")


def run_menu(recordings, labels):
    while True:
        next_recording = None
        print("\nЗаписи Salford")
        for number, recording in enumerate(recordings, start=1):
            marked = sum(
                (recording.group_id, recording.path, second) in labels
                for second in range(recording.seconds)
            )
            print(f"{number:2}. {Path(recording.path).name}  {marked}/{recording.seconds}")
            if next_recording is None and marked < recording.seconds:
                next_recording = recording

        choice = input("\nНомер, Enter — первая незавершённая, q — выход > ").strip().lower()
        if choice == "q":
            return
        if not choice:
            if next_recording is None:
                print("Все записи размечены. Введи номер для проверки или q для выхода.")
                continue
            recording = next_recording
        else:
            if not choice.isdecimal() or not 1 <= int(choice) <= len(recordings):
                print("Введи номер из списка.")
                continue
            recording = recordings[int(choice) - 1]

        label_recording(recording, labels)


def main():
    if not shutil.which("ffplay"):
        raise RuntimeError("Не найден ffplay. На Ubuntu: sudo apt install ffmpeg")

    # Блокировка не даёт двум запущенным копиям перезаписывать метки друг друга.
    with (HERE / ".labeling.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Разметочник уже запущен в другом терминале.") from None
        run_menu(load_recordings(), load_labels())


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nВыход. Последняя записанная метка сохранена.")
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Ошибка: {error}") from None
