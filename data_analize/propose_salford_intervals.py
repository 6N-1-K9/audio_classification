import csv
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data_analize" / "results"

FRAME_S = 0.5
HOP_S = 0.25
BANDS_HZ = [(200, 1000), (1000, 4000)]
BASELINE_PERCENTILE = 20
THRESHOLD_DB = 6
MIN_INTERVAL_S = 1.0


def find_intervals(audio, sr):
    frame_size = round(FRAME_S * sr)
    hop_size = round(HOP_S * sr)
    starts = np.arange(0, len(audio) - frame_size + 1, hop_size)
    if starts.size == 0:
        return []

    frequencies = np.fft.rfftfreq(frame_size, d=1 / sr)
    band_masks = [
        (frequencies >= low) & (frequencies < high)
        for low, high in BANDS_HZ
    ]
    hann = np.hanning(frame_size)
    band_power = []

    # Оцениваем энергию двух полос в каждом полусекундном кадре.
    for start in starts:
        frame = audio[start:start + frame_size]
        spectrum = np.fft.rfft(frame * hann)
        power = np.abs(spectrum) ** 2
        band_power.append([power[mask].sum() for mask in band_masks])

    # Для каждой полосы берём 20-й процентиль энергии по всей записи.
    # Нижний предел защищает от деления на ноль в цифровой тишине.
    power = np.maximum(np.asarray(band_power), 1e-20)
    baseline = np.percentile(power, BASELINE_PERCENTILE, axis=0)
    above_baseline_db = 10 * np.log10(power / baseline)
    active = np.all(above_baseline_db >= THRESHOLD_DB, axis=1)

    # Находим непрерывные серии активных кадров.
    # Нули по краям позволяют обработать серии у границ записи.
    changes = np.diff(np.r_[0, active.astype(int), 0])
    first_frames = np.flatnonzero(changes == 1)
    after_last_frames = np.flatnonzero(changes == -1)

    intervals = []
    for first, after_last in zip(first_frames, after_last_frames):
        start_s = starts[first] / sr
        end_s = (starts[after_last - 1] + frame_size) / sr
        if end_s - start_s >= MIN_INTERVAL_S:
            intervals.append((start_s, end_s))
    return intervals


def main():
    manifest_path = RESULTS / "source_manifest.csv"
    candidates_path = RESULTS / "salford_interval_candidates.csv"
    rows = []

    with manifest_path.open(encoding="utf-8-sig", newline="") as file:
        for source in csv.DictReader(file):
            if source["dataset"] != "Salford":
                continue

            path = Path(source["path"])
            common = [source["group_id"], source["path"]]

            # При зависании звук может быть слышен с начала до конца.
            # Отправляем такие записи сразу на ручную проверку.
            if "H00" in path.stem.split("_"):
                rows.append([*common, "", "", "review_hover"])
                continue

            audio, sr = sf.read(ROOT / path, dtype="float32")
            if audio.ndim != 1 or not np.isfinite(audio).all():
                raise ValueError(f"Ожидалась монозапись без NaN и Inf: {path}")

            intervals = find_intervals(audio, sr)
            if not intervals:
                rows.append([*common, "", "", "no_candidate"])

            for start_s, end_s in intervals:
                rows.append([*common, f"{start_s:.3f}", f"{end_s:.3f}", "candidate"])

    # Черновики храним отдельно от таблицы ручной разметки.
    with candidates_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group_id", "path", "start_s", "end_s", "status"])
        writer.writerows(rows)

    print(f"Событий Salford: {len({row[0] for row in rows})}")
    print(f"Предложено интервалов: {sum(row[-1] == 'candidate' for row in rows)}")
    print(f"Зависания на ручную проверку: {sum(row[-1] == 'review_hover' for row in rows)}")
    print(f"Пролёты без кандидата: {sum(row[-1] == 'no_candidate' for row in rows)}")
    print(f"Таблица: {candidates_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
