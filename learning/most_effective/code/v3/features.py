"""Признаки для моделей: варианты Log-Mel, фильтрация волны, общий кэш признаков.

В v2 параметры спектрограммы были зашиты в learning/v2/make_mel_features.py
(n_fft=1024, hop=512, 64 полосы, децибелы относительно максимума окна). Здесь
они — параметры конфигурации: карты считаются из окон в памяти по тем же
формулам librosa, поэтому вариант «по умолчанию» побитово совпадает с готовыми
картами v2 (проверка — checks.py).

Все преобразования детерминированные (одно окно всегда даёт один и тот же
результат) — это предобработка входа, а не аугментация.

Модуль не импортирует torch: массивы считает родительский процесс sweep.py
(каждый вариант один раз на весь план), дети получают их через fork.
"""

import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
from scipy import signal

import data


# fmin — нижняя граница mel-фильтров: отсекает низкие частоты, где сидит гул
# и ветер (вероятная примета записывающего тракта, а не дрона). 0 — как в v2.
DEFAULT_MEL = {"n_fft": 1024, "hop": 512, "n_mels": 64, "fmin": 0,
               "db_ref": "max", "pcen": False}
RATE = data.SAMPLE_RATE


def log_mel(audio, params):
    """Log-Mel карта одного окна: (n_mels, кадры) float32.

    db_ref="max" — децибелы относительно максимума окна (громкость отбрасывается,
    как в v2); db_ref="1.0" — абсолютные децибелы (громкость остаётся признаком);
    pcen — нормировка с бегущим усилением и сжатием динамического диапазона.
    """
    mel = librosa.feature.melspectrogram(
        y=audio, sr=RATE, n_fft=params["n_fft"], hop_length=params["hop"],
        n_mels=params["n_mels"], fmin=params["fmin"],
    )
    if params["pcen"]:
        return librosa.pcen(mel, sr=RATE, hop_length=params["hop"],
                            gain=0.98, power=0.5, bias=2.0, eps=1e-6).astype(np.float32)
    if params["db_ref"] == "max":
        return librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    if params["db_ref"] == "1.0":
        return librosa.power_to_db(mel, ref=1.0).astype(np.float32)
    raise ValueError(f"Неизвестная опорная мощность db_ref: {params['db_ref']}")


def mel_params(config):
    """Параметры спектрограммы: заданное поверх значений по умолчанию.

    «scale» — не параметр карты, а нормировка после неё; в ключ варианта
    признаков не входит (одна и та же карта, разные нормировки).
    """
    extra = {key: value for key, value in config.items() if key != "scale"}
    unknown = set(extra) - set(DEFAULT_MEL)
    if unknown:
        raise ValueError(f"Неизвестные параметры Log-Mel: {sorted(unknown)}")
    return {**DEFAULT_MEL, **extra}


def mel_key(config):
    """Ключ варианта признаков в общем кэше: полные параметры в канонической записи."""
    return json.dumps(mel_params(config), sort_keys=True)


_JOB = None   # (окна, параметры) для дочерних процессов: наследуются через fork


def _mel_chunk(bounds):
    start, stop = bounds
    windows, params = _JOB
    return np.stack([log_mel(audio, params) for audio in windows[start:stop]])


def mel_matrix(windows, params, workers=8):
    """Карты всех окон одним массивом (N, n_mels, кадры) float32 в порядке строк.

    Считаем пулом процессов (fork), а не потоков: librosa держит GIL, потоками
    один вариант признаков считается ~45 с на всех окнах, процессами — быстрее.
    Окна и параметры дети получают через fork (_JOB), а не через pickle.
    Родительский процесс к этому моменту не трогал torch (см. sweep.py).
    """
    global _JOB
    _JOB = (windows, params)
    if len(windows) < 256:
        return _mel_chunk((0, len(windows)))
    workers = max(1, min(workers, os.cpu_count() or 1, len(windows) // 64))
    size = -(-len(windows) // workers)
    bounds = [(start, min(start + size, len(windows))) for start in range(0, len(windows), size)]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return np.concatenate(pool.map(_mel_chunk, bounds, chunksize=1))


def highpass_matrix(windows, hz):
    """Окна после фильтра верхних частот (Баттерворт 4-го порядка, без фазового сдвига).

    Низкочастотный гул — вероятная примета записывающего тракта, а не дрона;
    фильтр убирает её из входа сырой волны. Фильтр фиксированный, результат
    детерминированный — это предобработка, а не аугментация.
    """
    if hz is None:
        return windows
    if not 0 < hz < RATE / 2:
        raise ValueError(f"Частота среза вне диапазона (0; {RATE / 2} Гц): {hz}")
    sos = signal.butter(4, hz, "highpass", fs=RATE, output="sos")
    return signal.sosfiltfilt(sos, windows, axis=-1).astype(np.float32)


def scaling_stats(mel_train, scale):
    """Коэффициенты нормировки по train-окнам: (среднее, ст.откл.) для вещания
    по осям (окно, 1, полоса, кадр), или (None, None) без нормировки.

    Только train: статистика val/test в нормировке — утечка. «global» — одно
    среднее и одно отклонение на всю карту; «band» — свои у каждой полосы.
    """
    if scale == "none":
        return None, None
    if scale == "global":
        mean = mel_train.mean(dtype=np.float64)
        std = mel_train.std(dtype=np.float64)
        return (np.full((1, 1, 1, 1), mean, dtype=np.float32),
                np.full((1, 1, 1, 1), std, dtype=np.float32))
    if scale == "band":
        axes = (0, 2)   # по окнам и кадрам
        mean = mel_train.mean(axis=axes, dtype=np.float64)[None, :, None]
        std = mel_train.std(axis=axes, dtype=np.float64)[None, :, None]
        return mean.astype(np.float32)[None], std.astype(np.float32)[None]
    raise ValueError(f"Неизвестная нормировка признаков: {scale}")


def v2_matrix(store):
    """Готовые карты v2 с диска одним массивом (N, 64, 32) в порядке манифеста.

    Это вход 2D CNN и CRNN протокола v2 — берём его, а не пересчитываем, чтобы
    базовые прогоны v3 видели те же числа, что отчёт 04.
    """
    def load(row):
        path = data.MEL_DIR / row["split"] / f"{Path(row['path']).stem}.npy"
        features = np.load(path)
        if features.shape != (64, 32) or not np.isfinite(features).all():
            raise ValueError(f"Ожидалась конечная карта 64x32: {path}")
        return features

    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(load, store.rows)))


class FeatureCache:
    """Массивы признаков, общие для всех прогонов плана: варианты Log-Mel и волны.

    Родительский процесс sweep.py заполняет кэш до fork — дети получают готовые
    массивы общей копией (copy-on-write). Отсутствующий вариант считается на лету
    (engine.py, запущенный в одиночку).
    """

    def __init__(self, store, workers=8):
        self.store = store
        self.workers = workers
        self._mel, self._mel_probe = {}, {}
        self._wave, self._wave_probe = {}, {}

    def mel(self, config, probe=False):
        """Карты Log-Mel датасета (или пробника) для параметров из input.mel."""
        params = mel_params(config)
        key = mel_key(params)
        storage = self._mel_probe if probe else self._mel
        if key not in storage:
            if not probe and params == DEFAULT_MEL:
                storage[key] = v2_matrix(self.store)   # протокол v2 — с диска
            else:
                windows = self.store.probe_windows if probe else self.store.windows
                storage[key] = mel_matrix(windows, params, self.workers)
        return storage[key]

    def wave(self, highpass_hz=None, probe=False):
        """Окна сырой волны (или пробника) после фильтра верхних частот; None — как есть."""
        storage = self._wave_probe if probe else self._wave
        if highpass_hz not in storage:
            windows = self.store.probe_windows if probe else self.store.windows
            storage[highpass_hz] = highpass_matrix(windows, highpass_hz)
        return storage[highpass_hz]

    def prepare(self, configs):
        """Посчитать всё, что понадобится плану: вызывается в родителе до fork.

        Вариант считается и для моделей на сырой волне — так проще, а стоит это
        несколько секунд на вариант один раз на весь план.
        """
        for config in configs:
            wave = config.get("input", {}).get("wave", {})
            if wave.get("highpass_hz") is not None:
                print(f"волна: фильтр верхних частот от {wave['highpass_hz']} Гц", flush=True)
                self.wave(wave["highpass_hz"])
                self.wave(wave["highpass_hz"], probe=True)
            mel = config.get("input", {}).get("mel", {})
            print(f"признаки: {mel_params(mel)}", flush=True)
            self.mel(mel)
            self.mel(mel, probe=True)
