"""Признаки и входы моделей: варианты Log-Mel, фильтрация волны, нормировка.

Порт learning/v3/features.py без v2-механики протокола (готовые карты 64x32 с
диска и общий кэш признаков свипов): тройке они не нужны — у 1D CNN сырая волна,
у CRNN полосы от 300 Гц, у 2D CNN 128 полос с абсолютными децибелами, и все
варианты считаются из окон по одним и тем же формулам librosa. Все
преобразования детерминированные (одно окно всегда даёт один и тот же результат)
— это предобработка входа, а не аугментация.

Класс Inputs — единая точка построения входов и нормировки: обучение, оценка и
инференс собирают тензоры одним и тем же кодом, поэтому препроцессинг train и
инференса совпадает бит-в-бит (это проверяет smoke.py на весах этапа пп.10–11).
"""

import multiprocessing
import os
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy import signal

import data
import models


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

    «scale» — не параметр карты, а нормировка после неё (см. scaling_stats).
    """
    extra = {key: value for key, value in config.items() if key != "scale"}
    unknown = set(extra) - set(DEFAULT_MEL)
    if unknown:
        raise ValueError(f"Неизвестные параметры Log-Mel: {sorted(unknown)}")
    return {**DEFAULT_MEL, **extra}


_JOB = None   # (окна, параметры) для дочерних процессов: наследуются через fork


def _mel_chunk(bounds):
    start, stop = bounds
    windows, params = _JOB
    return np.stack([log_mel(audio, params) for audio in windows[start:stop]])


def mel_matrix(windows, params, workers=8):
    """Карты всех окон одним массивом (N, n_mels, кадры) float32 в порядке строк.

    Считаем пулом процессов (fork), а не потоков: librosa держит GIL. Окна и
    параметры дети получают через fork (_JOB), а не через pickle. Дети не
    трогают torch, поэтому fork безопасен и после импорта torch — но во всех
    сценариях этого каталога карты считаются до первого тензора на CUDA.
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


def prepare_features(store, config):
    """Карты Log-Mel датасета и пробника — один раз на серию, до CUDA и fork-ов.

    В серии seed вход один и тот же; считать карту на каждый seed — минута
    лишней работы. Возвращаемые массивы передаются в Inputs(features=...).
    """
    input_kind, _ = models.MODEL_SPECS[config["model"]]
    if input_kind != "mel":
        return None, None
    params = mel_params(config["input"]["mel"])
    print(f"признаки: {params}", flush=True)
    dataset = mel_matrix(store.windows, params)
    probe = mel_matrix(store.probe_windows, params)
    print(f"  карт: {dataset.shape[0]} + пробник {probe.shape[0]}", flush=True)
    return dataset, probe


class Inputs:
    """Входы одного прогона: тензоры на устройстве, метки и нормировка.

    Датасет (store) или сторонние окна (windows) — с одними и теми же
    преобразованиями; probe=True адресует пробник, у него своих окон нет при
    внешних окнах. features/features_probe — готовые карты (prepare_features),
    иначе считаются здесь. train_indices нужен только при нормировке по train;
    scaling — готовые коэффициенты из чекпойнта (тогда датасет не нужен).
    """

    def __init__(self, config, device, store=None, windows=None,
                 train_indices=None, scaling=None, features=None, features_probe=None):
        if (store is None) == (windows is None):
            raise ValueError("Ровно один источник входа: store (датасет) или windows")
        self.config = config
        self.device = torch.device(device)
        input_kind, _ = models.MODEL_SPECS[config["model"]]
        self.input_kind = input_kind
        self.transform = None
        self.mel_shape = None
        # Коэффициенты нормировки прогона (или None): чекпойнт забирает их себе,
        # чтобы инференс работал без датасета.
        self.scaling = None

        if input_kind == "wave":
            hz = config["input"]["wave"]["highpass_hz"]
            source = (store.windows if store is not None else windows)
            probe_source = store.probe_windows if store is not None else None
            source = highpass_matrix(source, hz)
            self.X = torch.from_numpy(source).to(self.device).unsqueeze(1)
            self.X_probe = (torch.from_numpy(highpass_matrix(probe_source, hz))
                            .to(self.device).unsqueeze(1) if probe_source is not None else None)
            norm = config["input"]["wave"]["norm"]
            if norm == "rms":
                self.transform = lambda x: x / (x.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-8)
            elif norm == "peak":
                self.transform = lambda x: x / (x.abs().amax(dim=-1, keepdim=True) + 1e-8)
            elif norm != "none":
                raise ValueError(f"Неизвестная нормировка волны: {norm}")
        else:
            params = config["input"]["mel"]
            if features is not None:
                # prepare_features отдаёт кортеж (датасет, пробник) — для wave он (None, None).
                dataset, probe = features
            elif store is not None:
                dataset = mel_matrix(store.windows, mel_params(params))
                probe = mel_matrix(store.probe_windows, mel_params(params))
            else:
                dataset = mel_matrix(windows, mel_params(params))
                probe = None
            self.mel_shape = dataset.shape[1:]
            self.X = torch.from_numpy(dataset).to(self.device).unsqueeze(1)
            self.X_probe = (torch.from_numpy(probe).to(self.device).unsqueeze(1)
                             if probe is not None else None)
            # Нормировка карт: коэффициенты из чекпойнта (инференс без датасета),
            # иначе статистика train (только train — иначе утечка в нормировку).
            if params["scale"] == "none":
                mean = std = None
            elif scaling is not None:
                mean, std = scaling
                self.scaling = scaling
            elif train_indices is not None:
                mean, std = scaling_stats(dataset[train_indices], params["scale"])
                self.scaling = (mean, std)
            else:
                raise ValueError(
                    "Нормировка по train: нужны индексы train или готовые "
                    "коэффициенты (scaling) из чекпойнта"
                )
            if mean is not None:
                mean = torch.from_numpy(mean).to(self.device)
                std = torch.from_numpy(std).to(self.device)
                self.transform = lambda x: (x - mean) / std

        if store is not None:
            labels = np.array([data.LABELS[row["label"]] for row in store.rows], dtype=np.float32)
            self.y = torch.from_numpy(labels).to(self.device)
            # В пробнике нет дрона — метка 0 у всех окон.
            self.y_probe = torch.zeros(len(store.probe_rows), device=self.device)
        else:
            self.y = self.y_probe = None

    def index_tensor(self, indices):
        return torch.as_tensor(indices, dtype=torch.long, device=self.device)

    def targets(self, indices):
        """Истинные метки индексов как numpy-массив."""
        return self.y[self.index_tensor(indices)].cpu().numpy()
