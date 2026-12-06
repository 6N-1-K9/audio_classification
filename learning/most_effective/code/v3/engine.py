"""Один тренировочный цикл и одна оценка на любую модель (движок v3).

Что изменено по разбору кода learning/v2 (и почему):
* данные и признаки подаются из памяти по индексам, а не читаются с диска при
  каждом обращении — иначе сотни прогонов тратят большую часть времени на
  открытие файлов;
* порядок батчей задаётся отдельным генератором от seed: при одном seed все
  модели видят батчи в одном порядке, и варианты можно сравнивать попарно.
  (В v2 порядок зависел от того, сколько случайных чисел потратила
  инициализация модели.);
* ранняя остановка, расписания lr, вес класса, нормировка входа и устройство
  (cpu/cuda) — параметры конфигурации; протокол v2 остаётся значением по
  умолчанию;
* оценка считает не только val/test по протоколу v2, но и полные сплиты,
  ошибку на train (пригодность данных к запоминанию) и пробник Salford без
  дрона.

Протокол v2 (значения по умолчанию): Adam lr=1e-3, batch 32, 12 эпох,
BCEWithLogitsLoss, лучшая эпоха по val_loss, порог — аргмакс F1 на val по сетке
0,05; градиент — от среднего loss по батчу, логируемый loss — среднее двух
классовых средних. Данные и сплит — датасет v2 без изменений.

Запуск одной серии (мел-признаки считает на лету):
    engine.py --plan experiments/<план>.json --only <имя> [--device cuda]
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

import data
import features
import metrics
import plans
from models import MODEL_SPECS, build_model, cost


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
DEFAULT_SEEDS = [42, 7, 123, 2024, 31337]
EVAL_BATCH = 512
# Версия оценки: меняется при любой правке, влияющей на числа прогона. Пишется в
# summary.json; collect.py отказывается смешивать прогоны разных версий — после
# правки движка старые каталоги нужно пересчитать, а не оставить рядом с новыми.
ENGINE_VERSION = "3.1"

DEFAULTS = {
    "model": "1d_cnn",
    "model_params": {},
    "device": "cpu",
    "input": {
        # none — как в v2 (сырая амплитуда); rms / peak — громкость окна убирается;
        # highpass_hz — отсечь частоты ниже порога (фильтр фиксированный, без случайности)
        "wave": {"norm": "none", "highpass_hz": None},
        # параметры спектрограммы; scale — нормировка карт по статистике train;
        # fmin — нижняя граница mel-полос (0 — как в v2)
        "mel": {"n_fft": 1024, "hop": 512, "n_mels": 64, "fmin": 0, "db_ref": "max",
                "pcen": False, "scale": "none"},
    },
    "data": {
        "balance": "drop_1to1",   # drop_1to1 — протокол v2; none — все позитивы train
        "labels": "true",         # random — тест на запоминание (метки train броском монеты)
        "train_events": None,     # список событий-позитивов train или None (все)
        "train_mics": None,       # список микрофонов-позитивов train или None (все)
        "fold": None,             # {"holdout": [серии], "select": [серии]} — кросс-валидация по сериям
    },
    "train": {
        "optimizer": "adam",      # adam | adamw | sgd
        "lr": 0.001,
        "weight_decay": 0.0,
        "momentum": 0.9,
        "batch_size": 32,
        "epochs": 12,
        "patience": None,         # ранняя остановка: эпох без улучшения
        "min_delta": 0.0,
        "schedule": "none",       # none | cosine | onecycle
        "select_by": "val_loss",  # val_loss | val_auc
        "loss": "bce",            # bce | balanced | pos_weight
        "label_smoothing": 0.0,
        "grad_clip": None,
        "shuffle": "generator",   # generator | torch_global (только для сверки с v2)
    },
    "seeds": list(DEFAULT_SEEDS),
    "keep_checkpoint": False,
}


def merge_config(partial):
    """Полная конфигурация: заданное поверх умолчаний, с проверкой имён параметров.

    Неизвестный ключ — ошибка: опечатка в плане эксперимента не должна молча
    превращаться в «проверили, эффекта нет».
    """
    def merge(base, extra, prefix=""):
        if not isinstance(extra, dict):
            raise ValueError(f"Ожидался словарь конфигурации: {prefix.rstrip('.') or 'корень'}")
        result = dict(base)
        for key, value in extra.items():
            if not base:          # свободный словарь (model_params) — любые ключи
                result.update(extra)
                return result
            if key not in base:
                raise ValueError(f"Неизвестный параметр конфигурации: {prefix}{key}")
            if isinstance(base[key], dict) and isinstance(value, dict):
                result[key] = merge(base[key], value, f"{prefix}{key}.")
            else:
                result[key] = value
        return result

    return merge(DEFAULTS, partial)


def config_hash(config):
    """Короткий отпечаток конфигурации — серия результатов привязана к нему."""
    text = json.dumps(config, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _balanced(positives, negatives, seed=data.BALANCE_SEED):
    """Позитивы и негативы до одного числа — как баланс 1:1 в v2, для любого набора."""
    rng = np.random.default_rng(seed)
    count = min(len(positives), len(negatives))
    chosen = np.concatenate([
        rng.choice(positives, count, replace=False), rng.choice(negatives, count, replace=False)
    ])
    return np.sort(chosen.astype(np.int64))


def _val_background(store, half):
    """Половина фона val ESC-50: исходные записи по порядку имени, чётные или нечётные."""
    negatives = [index for index, row in enumerate(store.rows)
                 if row["split"] == "val" and row["label"] == "no_drone"]
    names = sorted({store.rows[index]["src_file"] for index in negatives})
    parity = {name: position % 2 for position, name in enumerate(names)}
    return np.array([index for index in negatives
                     if parity[store.rows[index]["src_file"]] == half], dtype=np.int64)


def role_indices(store, config):
    """Индексы строк манифеста по ролям прогона (в порядке манифеста).

    Обычный режим: train (с балансом протокола v2 или без), select = val после
    отброса (по нему выбираются эпоха и порог), val и test после отброса
    (метрики протокола v2), полные val и test.

    Режим фолда (кросс-валидация по сериям train+val): train — все события
    train+val кроме отложенных серий и фон train, select — серия выбора,
    fold — серия проверки; фон val делится пополам по исходным записям, чтобы
    порог не подбирался на том же фоне, на котором считаются тревоги фолда.
    """
    rows = store.rows
    dcfg = config["data"]
    split = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    drop = data.positive_drop_paths(rows)
    dropped = np.array([row["path"] in drop[row["split"]] for row in rows])

    def indices(mask):
        return np.flatnonzero(mask).astype(np.int64)

    roles = {
        "train": None, "select": None,
        "val": indices((split == "val") & ~dropped),
        "test": indices((split == "test") & ~dropped),
        "val_full": indices(split == "val"),
        "test_full": indices(split == "test"),
        "fold": None,
    }
    for probe_split in data.SPLITS:
        roles[f"probe_{probe_split}"] = np.array(
            [index for index, row in enumerate(store.probe_rows) if row["split"] == probe_split],
            dtype=np.int64,
        )

    fold = dcfg["fold"]
    if fold is None:
        if dcfg["balance"] == "drop_1to1":
            train_mask = (split == "train") & ~dropped
        elif dcfg["balance"] == "none":
            train_mask = split == "train"
        else:
            raise ValueError(f"Неизвестный баланс: {dcfg['balance']}")
        for key, name_of in (("train_events", data.event_of),
                             ("train_mics", lambda row: row["mic"])):
            allowed = dcfg[key]
            if allowed is not None:
                keep = np.array([name_of(row) in set(allowed) for row in rows])
                train_mask &= ~is_drone | keep
        roles["train"] = indices(train_mask)
        roles["select"] = roles["val"]
        return roles

    # Режим фолда: отложенные серии не участвуют ни в обучении, ни в выборе эпохи.
    if (dcfg["balance"] != "none" or dcfg["train_events"] is not None
            or dcfg["train_mics"] is not None):
        raise ValueError("В режиме фолда баланс, train_events и train_mics не задаются")
    known = {data.series_of(row) for row in rows}
    unknown = [name for name in fold["holdout"] + fold["select"] if name not in known]
    if unknown:
        raise ValueError(f"В данных нет таких серий: {unknown}")
    series = np.array([data.series_of(row) for row in rows])
    learn = (split == "train") | (split == "val")
    reserved = np.isin(series, fold["holdout"] + fold["select"])
    roles["train"] = indices(((split == "train") & ~is_drone) | (learn & is_drone & ~reserved))
    roles["select"] = _balanced(indices(np.isin(series, fold["select"]) & is_drone),
                                _val_background(store, half=0))
    roles["fold"] = _balanced(indices(np.isin(series, fold["holdout"]) & is_drone),
                              _val_background(store, half=1))
    # Серия val может оказаться в обучении — метрики val в режиме фолда не считаем.
    roles["val"] = np.zeros(0, dtype=np.int64)
    roles["val_full"] = np.zeros(0, dtype=np.int64)
    return roles


class Bundle:
    """Тензоры одного прогона: вход, метки и веса — всё по индексам манифеста.

    Пробник — отдельный набор с собственным манифестом: у него свои тензоры
    (X_probe, индексы — строки пробника) и своя нормировка входа та же, что у датасета.
    """

    def __init__(self, store, config, cache, seed, device):
        self.config = config
        self.device = torch.device(device)
        self.roles = role_indices(store, config)
        self.input_kind, _ = MODEL_SPECS[config["model"]]
        self.transform = None

        if self.input_kind == "wave":
            hz = config["input"]["wave"]["highpass_hz"]
            self.X = torch.from_numpy(cache.wave(hz)).to(self.device).unsqueeze(1)
            self.X_probe = torch.from_numpy(cache.wave(hz, probe=True)).to(self.device).unsqueeze(1)
            self.mel_shape = None
            norm = config["input"]["wave"]["norm"]
            if norm == "rms":
                self.transform = lambda x: x / (x.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-8)
            elif norm == "peak":
                self.transform = lambda x: x / (x.abs().amax(dim=-1, keepdim=True) + 1e-8)
            elif norm != "none":
                raise ValueError(f"Неизвестная нормировка волны: {norm}")
        else:
            params = config["input"]["mel"]
            matrix = cache.mel(params)
            self.mel_shape = matrix.shape[1:]
            self.X = torch.from_numpy(matrix).to(self.device).unsqueeze(1)
            self.X_probe = torch.from_numpy(cache.mel(params, probe=True)).to(self.device).unsqueeze(1)
            mean, std = features.scaling_stats(matrix[self.roles["train"]], params["scale"])
            if mean is not None:
                mean = torch.from_numpy(mean).to(self.device)
                std = torch.from_numpy(std).to(self.device)
                self.transform = lambda x: (x - mean) / std

        labels = np.array([data.LABELS[row["label"]] for row in store.rows], dtype=np.float32)
        self.y = torch.from_numpy(labels).to(self.device)
        # В пробнике нет дрона — метка 0 у всех окон.
        self.y_probe = torch.zeros(len(store.probe_rows), device=self.device)
        fit = labels.copy()
        train = self.roles["train"]
        if config["data"]["labels"] == "random":
            fit[train] = np.random.default_rng(seed).integers(0, 2, size=len(train))
        elif config["data"]["labels"] != "true":
            raise ValueError(f"Неизвестный режим меток: {config['data']['labels']}")
        self.y_fit = torch.from_numpy(fit.astype(np.float32)).to(self.device)

        # Веса окон в loss: bce — простое среднее (v2), balanced — равный вклад
        # классов, pos_weight — позитивы весят как neg/pos.
        kind = config["train"]["loss"]
        positives = int((labels[train] == 1).sum())
        negatives = len(train) - positives
        if positives == 0 or negatives == 0:
            raise ValueError(f"В train должны быть оба класса, а тут {positives}/{negatives}")
        self.weights = None
        if kind == "balanced":
            values = np.where(labels[train] == 1, len(train) / (2 * positives),
                              len(train) / (2 * negatives))
        elif kind == "pos_weight":
            values = np.where(labels[train] == 1, negatives / positives, 1.0)
        elif kind != "bce":
            raise ValueError(f"Неизвестная функция потерь: {kind}")
        if kind != "bce":
            weights = np.zeros(len(labels), dtype=np.float32)
            weights[train] = values.astype(np.float32)
            self.weights = torch.from_numpy(weights).to(self.device)

    def index_tensor(self, indices):
        return torch.as_tensor(indices, dtype=torch.long, device=self.device)

    def targets(self, indices):
        """Истинные метки индексов как numpy-массив."""
        return self.y[self.index_tensor(indices)].cpu().numpy()


def log_print(*parts):
    """Журнальная строка со сбросом буфера: лог серии пишется в файл и должен быть виден сразу."""
    print(*parts, flush=True)


def run_pass(model, bundle, indices, batch_size, optimizer=None, generator=None,
             fit_labels=False, collect=False, grad_clip=None, order=None, probe=False):
    """Один проход по набору: обучение (задан optimizer) или оценка.

    Возвращает loss — среднее двух классовых средних (как логировал v2),
    логиты всех окон в порядке индексов (если collect) и точность прохода.
    order — готовый порядок обхода (для режима сверки с v2); иначе порядок
    берётся из генератора. probe=True — проход по пробнику (индексы строк пробника).
    """
    training = optimizer is not None
    model.train(training)
    labels = bundle.y_probe if probe else (bundle.y_fit if fit_labels else bundle.y)
    source = bundle.X_probe if probe else bundle.X
    indices = bundle.index_tensor(indices)
    total = len(indices)
    if order is None:
        order = torch.randperm(total, generator=generator) if training else torch.arange(total)
    order = order.to(bundle.device)
    smoothing = bundle.config["train"]["label_smoothing"]

    drone_loss = background_loss = 0.0
    drone_count = background_count = 0
    correct = 0
    collected = []
    with torch.set_grad_enabled(training):
        for start in range(0, total, batch_size):
            idx = indices[order[start:start + batch_size]]
            inputs = source[idx]
            if bundle.transform is not None:
                inputs = bundle.transform(inputs)
            logits = model(inputs)
            target = labels[idx]

            if training:
                if smoothing:
                    target = target * (1 - smoothing) + smoothing / 2
                losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                loss = losses.mean() if bundle.weights is None else (losses * bundle.weights[idx]).mean()
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            else:
                losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")

            # Накапливаем ошибку отдельно для каждого класса.
            drone = target == 1
            batch_drone_count = int(drone.sum())
            drone_count += batch_drone_count
            background_count += target.numel() - batch_drone_count
            drone_loss += float(losses[drone].detach().sum())
            background_loss += float(losses[~drone].detach().sum())
            correct += int(((logits.detach() >= 0) == drone).sum())
            if collect:
                collected.append(logits.detach().float().cpu())

    # Классовое среднее имеет смысл, только если класс в проходе был: батч оценки
    # может целиком состоять из дронов (манифест начинается val-окнами дрона).
    def class_mean(total, count):
        return total / count if count else float("nan")

    return (class_mean(drone_loss, drone_count) + class_mean(background_loss, background_count)) / 2, \
        (torch.cat(collected).numpy() if collect else None), correct / total


def probabilities_of(logits):
    """Вероятности «дрон» из логитов: float32 → float64, как в оценке v2."""
    return torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float64)


def make_optimizer(model, tcfg):
    if tcfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    if tcfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    if tcfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=tcfg["lr"], momentum=tcfg["momentum"],
                               weight_decay=tcfg["weight_decay"])
    raise ValueError(f"Неизвестный оптимизатор: {tcfg['optimizer']}")


def make_scheduler(optimizer, tcfg):
    if tcfg["schedule"] == "none":
        return None
    if tcfg["schedule"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, tcfg["epochs"] - 1))
    if tcfg["schedule"] == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=tcfg["lr"],
                                                   total_steps=max(1, tcfg["epochs"]))
    raise ValueError(f"Неизвестное расписание lr: {tcfg['schedule']}")


def _loader_draw():
    """Одно число int64 из глобального генератора torch — как это делает DataLoader."""
    return int(torch.empty((), dtype=torch.int64).random_().item())


def _loader_order(total):
    """Порядок обхода, который порождает DataLoader(shuffle=True) кода v2.

    При каждом обходе DataLoader берёт из глобального генератора два числа:
    базовый seed загрузчика (_BaseDataLoaderIter.__init__) и seed семплера
    (RandomSampler.__iter__), и тасует уже отдельным генератором от второго.
    Простой randperm из глобального генератора даёт другой порядок — поэтому
    режим сверки повторяет именно эту последовательность (torch 2.15,
    torch/utils/data/dataloader.py и sampler.py).
    """
    _loader_draw()
    generator = torch.Generator().manual_seed(_loader_draw())
    return torch.randperm(total, generator=generator)


def fit(model, bundle, seed, log=log_print):
    """Обучение одного seed; возвращает лучшую и последнюю веса и историю эпох."""
    tcfg = bundle.config["train"]
    train, select = bundle.roles["train"], bundle.roles["select"]
    if tcfg["select_by"] not in ("val_loss", "val_auc"):
        raise ValueError(f"Неизвестное правило выбора эпохи: {tcfg['select_by']}")
    compat = tcfg["shuffle"] == "torch_global"
    if not compat and tcfg["shuffle"] != "generator":
        raise ValueError(f"Неизвестный порядок перемешивания: {tcfg['shuffle']}")
    # generator — свой генератор от seed: при одном seed все модели идут по одним батчам.
    generator = None if compat else torch.Generator().manual_seed(seed + 1_000_003)

    optimizer = make_optimizer(model, tcfg)
    scheduler = make_scheduler(optimizer, tcfg)

    best = {"epoch": None, "value": None, "state": None}
    history = []
    for epoch in range(1, tcfg["epochs"] + 1):
        train_order = _loader_order(len(train)) if compat else None
        train_loss, _, train_accuracy = run_pass(
            model, bundle, train, tcfg["batch_size"], optimizer=optimizer,
            generator=generator, fit_labels=True, grad_clip=tcfg["grad_clip"], order=train_order)
        if compat:
            _loader_draw()   # обход загрузчика val в v2 тоже берёт число из генератора
        select_loss, select_logits, _ = run_pass(
            model, bundle, select, tcfg["batch_size"], collect=True)
        select_auc = metrics.roc_auc(bundle.targets(select), probabilities_of(select_logits))

        # Меньше — лучше: loss берём как есть, AUC — со знаком минус.
        value = select_loss if tcfg["select_by"] == "val_loss" else -select_auc
        if best["value"] is None or value < best["value"] - tcfg["min_delta"]:
            best = {"epoch": epoch, "value": value,
                    "state": {name: tensor.detach().clone()
                              for name, tensor in model.state_dict().items()}}
        history.append([epoch, f"{train_loss:.6f}", f"{select_loss:.6f}", f"{select_auc:.6f}",
                        f"{train_accuracy:.6f}", f"{optimizer.param_groups[0]['lr']:.6g}"])
        log(f"[seed {seed}] эпоха {epoch:02} | train={train_loss:.4f} | select={select_loss:.4f} | "
            f"auc={select_auc:.4f}")
        if scheduler is not None:
            scheduler.step()
        if tcfg["patience"] is not None and epoch - best["epoch"] >= tcfg["patience"]:
            log(f"[seed {seed}] ранняя остановка: {tcfg['patience']} эпох без улучшения")
            break
    last_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    return best, last_state, history


def collect_logits(model, bundle, indices, probe=False):
    """Логиты для индексов (манифеста датасета или пробника) — батчами, без обучения."""
    if len(indices) == 0:
        return np.zeros(0, dtype=np.float32)
    return run_pass(model, bundle, indices, EVAL_BATCH, collect=True, probe=probe)[1]


def fit_details(logits, targets):
    """Ошибка и точность на train при данных весах — пригодность данных к запоминанию."""
    drone = targets == 1
    per_window = F.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(targets.astype(np.float32)), reduction="none")
    return {
        "loss": float((per_window[torch.from_numpy(drone)].mean()
                       + per_window[torch.from_numpy(~drone)].mean()) / 2),
        "accuracy": float(((logits >= 0) == drone).mean()),
        "drone_recall": float((logits[drone] >= 0).mean()),
        "background_recall": float((logits[~drone] < 0).mean()),
        "mean_probability_drone": float(probabilities_of(logits[drone]).mean()),
        "mean_probability_no_drone": float(probabilities_of(logits[~drone]).mean()),
    }


def set_details(store, rows, probabilities, threshold):
    """Метрики набора окон при пороге + разрезы по событию, микрофону и категории фона."""
    info = metrics.set_metrics(rows, probabilities, threshold)
    info["event_recall"] = metrics.group_recall(rows, probabilities, threshold, data.event_of)
    info["mic_recall"] = metrics.group_recall(rows, probabilities, threshold, lambda row: row["mic"])
    alarms, totals = {}, {}
    for row, probability in zip(rows, probabilities):
        if row["label"] != "no_drone":
            continue
        totals[row["category"]] = totals.get(row["category"], 0) + 1
        alarms[row["category"]] = alarms.get(row["category"], 0) + (probability >= threshold)
    info["category_alarm_share"] = {name: alarms[name] / totals[name] for name in sorted(totals)}
    return info


def probe_details(store, indices, probabilities, threshold, drone_probabilities):
    """Пробник: окна Salford без дрона. Доля тревог и AUC «дрон против фона той же записи».

    AUC близок к 0,5 — модель не отличает окна без дрона от окон с дроном той же
    записи, то есть опирается на характер записи, а не на звук дрона.
    """
    return {
        "windows": len(indices),
        "alarm_share": float((probabilities >= threshold).mean()),
        "mean_probability": float(probabilities.mean()),
        "roc_auc_vs_drone": metrics.roc_auc(
            np.concatenate([np.ones(len(drone_probabilities)), np.zeros(len(probabilities))]),
            np.concatenate([drone_probabilities, probabilities])),
    }


def run_one(name, config, store, cache, seed, log=log_print):
    """Обучение и оценка одного seed; возвращает содержимое каталога прогона."""
    config = merge_config(config)
    started = time.time()
    if config["device"].startswith("cuda"):
        # Воспроизводимость и честный float32: без автоподбора ядер и без TF32.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    # Инициализация весов идёт от CPU-генератора при любом устройстве: один seed
    # на cpu и на cuda стартует с одних и тех же весов.
    torch.manual_seed(seed)
    model, input_kind = build_model(config["model"], config["model_params"])
    bundle = Bundle(store, config, cache, seed, config["device"])
    model = model.to(bundle.device)
    best, last_state, history = fit(model, bundle, seed, log)
    roles, rows = bundle.roles, store.rows
    train_targets = bundle.y_fit[bundle.index_tensor(roles["train"])].cpu().numpy()

    # Лучшие веса: все окна манифеста и пробник одним проходом.
    model.load_state_dict(best["state"])
    logits = collect_logits(model, bundle, np.arange(len(rows)))
    probabilities = probabilities_of(logits)
    train_fit = fit_details(logits[roles["train"]], train_targets)
    model_cost = cost(model, input_kind, bundle.mel_shape)
    probe_probabilities = {
        split: probabilities_of(collect_logits(model, bundle, roles[f"probe_{split}"], probe=True))
        for split in data.SPLITS
    }

    # Последние веса: успела ли модель запомнить train к концу бюджета.
    model.load_state_dict(last_state)
    train_fit_final = fit_details(collect_logits(model, bundle, roles["train"]), train_targets)

    select_targets = bundle.targets(roles["select"])
    select_probs = probabilities[roles["select"]]
    threshold = metrics.best_f1_threshold(select_targets, select_probs)

    train_labels = bundle.targets(roles["train"])
    summary = {
        "name": name,
        "engine_version": ENGINE_VERSION,
        "seed": seed,
        "config_hash": config_hash(config),
        "model": config["model"],
        "threshold": threshold,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "seconds": time.time() - started,
        "train_fit": train_fit,
        "train_fit_final": train_fit_final,
        "model_cost": model_cost,
        "select": {
            "windows": len(select_probs),
            "drone_windows": int(select_targets.sum()),
            "f1": metrics.confusion(select_targets, select_probs, threshold)[6],
            "roc_auc": metrics.roc_auc(select_targets, select_probs),
        },
        "data": {
            "train": {"drone": int((train_labels == 1).sum()),
                      "no_drone": int((train_labels == 0).sum())},
            "events": sorted({data.event_of(rows[index]) for index in roles["train"]
                              if rows[index]["label"] == "drone"}),
            "balance": config["data"]["balance"],
            "labels": config["data"]["labels"],
            "fold": config["data"]["fold"],
        },
    }
    for role in ("val", "test", "val_full", "test_full", "fold"):
        indices = roles[role]
        summary[role] = (
            set_details(store, [rows[index] for index in indices], probabilities[indices], threshold)
            if indices is not None and len(indices) else None
        )

    # Пробник каждого сплита сравниваем с дронами того же сплита (все микрофоны).
    split_of = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    probe_probabilities_all = np.zeros(len(store.probe_rows))
    summary["probe"] = {}
    for split in data.SPLITS:
        probe_probabilities_all[roles[f"probe_{split}"]] = probe_probabilities[split]
        summary["probe"][split] = probe_details(
            store, roles[f"probe_{split}"], probe_probabilities[split], threshold,
            probabilities[(split_of == split) & is_drone])

    protocol = {
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": config["device"],
            "gpu": torch.cuda.get_device_name(0) if config["device"].startswith("cuda") else None,
        },
    }

    checkpoint = None
    if config["keep_checkpoint"]:
        model.load_state_dict(best["state"])
        checkpoint = {"model_state": best["state"], "epoch": best["epoch"], "seed": seed,
                      "threshold": threshold, "config_hash": config_hash(config)}

    masks = {role: (np.isin(np.arange(len(rows)), roles[role]) if roles[role] is not None
                    else np.zeros(len(rows), dtype=bool))
             for role in ("train", "select", "fold")}
    del bundle
    if config["device"].startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "summary": summary,
        "protocol": protocol,
        "history": history,
        "scores": {
            "p": probabilities.astype(np.float32),
            "probe_p": probe_probabilities_all.astype(np.float32),
            "train_mask": masks["train"], "select_mask": masks["select"], "fold_mask": masks["fold"],
        },
        "checkpoint": checkpoint,
    }


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _clean_stale(out_dir):
    """Затёртые каталоги временной записи: процесс-владелец уже не работает."""
    for path in out_dir.glob(".tmp-*"):
        pid = path.name.rsplit("-", 1)[-1]
        if pid.isdigit() and not _alive(int(pid)):
            shutil.rmtree(path, ignore_errors=True)


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_run(seed_dir, result):
    """Каталог прогона появляется целиком или не появляется вовсе (атомарно)."""
    seed_dir.parent.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    with TemporaryDirectory(dir=seed_dir.parent,
                            prefix=f".tmp-{seed_dir.name}-{os.getpid()}-") as temporary:
        stage = Path(temporary)
        _write_json(stage / "summary.json", summary)
        _write_json(stage / "protocol.json", result["protocol"])
        with (stage / "train_log.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["epoch", "train_loss", "select_loss", "select_auc",
                             "train_accuracy", "lr"])
            writer.writerows(result["history"])
        np.savez_compressed(stage / "scores.npz", **result["scores"])
        if result["checkpoint"] is not None:
            torch.save(result["checkpoint"], stage / "model.pt")
        if seed_dir.exists():
            shutil.rmtree(seed_dir)
        stage.rename(seed_dir)


def _compatible(saved, newer, defaults):
    """Конфигурация, записанная раньше, и та же серия, собранная сейчас, — один эксперимент?

    Совпадать должны все общие ключи. Ключи, которых в старой конфигурации нет,
    допускаются только со значениями по умолчанию: так умолчание, добавленное в
    код позже (например highpass_hz=None), не заставляет пересчитывать серии,
    а нестандартное значение под старым именем всё равно ловится.
    """
    if isinstance(saved, dict) and isinstance(newer, dict):
        if not defaults:            # свободный словарь (model_params) — сравниваем целиком
            return saved == newer
        for key, value in saved.items():
            if key not in newer or not _compatible(value, newer[key], defaults.get(key)):
                return False
        return all(newer[key] == defaults[key] for key in newer if key not in saved)
    return saved == newer


def run_series(name, config, store, cache=None, seeds=None, out_root=None,
               log=log_print, device=None):
    """Серия: все seed одной конфигурации. Готовые seed пропускаются.

    Каталог серии привязан к отпечатку конфигурации: повторный запуск с теми же
    параметрами доделывает недостающее, с другими — ошибка (нужно новое имя).
    """
    config = merge_config(config)
    if device is not None:
        config["device"] = device
    if cache is None:
        cache = features.FeatureCache(store)
    out_dir = Path(out_root) / name if out_root is not None else RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "series.json"
    digest = config_hash(config)
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if not _compatible(saved["config"], config, DEFAULTS):
            raise ValueError(
                f"Каталог {out_dir.name} уже занят серией с другой конфигурацией "
                f"({saved['config_hash']} ≠ {digest}) — дайте серии другое имя."
            )
        # Умолчания, появившиеся в коде позже, дописываем в маркер серии.
        if saved["config_hash"] != digest:
            _write_json(marker, {"name": name, "config": config, "config_hash": digest})
    else:
        _write_json(marker, {"name": name, "config": config, "config_hash": digest})
    _clean_stale(out_dir)

    finished = []
    for seed in (config["seeds"] if seeds is None else seeds):
        seed_dir = out_dir / f"seed{seed}"
        if (seed_dir / "summary.json").exists():
            log(f"[{name} seed {seed}] уже посчитан, пропускаю")
            finished.append(json.loads((seed_dir / "summary.json").read_text(encoding="utf-8")))
            continue
        result = run_one(name, config, store, cache, seed, log)
        write_run(seed_dir, result)
        summary = result["summary"]
        val = f"{summary['val']['f1']:.3f}" if summary["val"] else "—"
        test = f"{summary['test']['f1']:.3f}" if summary["test"] else "—"
        log(f"[{name} seed {seed}] готово: эпоха {summary['best_epoch']}, "
            f"порог {summary['threshold']:.2f}, F1 val/test = {val}/{test}, "
            f"{summary['seconds']:.0f} с")
        finished.append(summary)
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True, help="json-файл плана эксперимента")
    parser.add_argument("--only", nargs="*", default=None, help="имена серий (по умолчанию все)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="seed прогонов (по умолчанию — из конфигурации)")
    parser.add_argument("--device", default=None, help="cpu или cuda (по умолчанию из конфигурации)")
    args = parser.parse_args()

    configs = plans.load_plan(args.plan)
    unknown = [name for name in (args.only or []) if name not in configs]
    if unknown:
        raise SystemExit(f"В плане {args.plan.name} нет серий: {unknown}")
    store = data.Store()
    names = args.only or list(configs)
    # Вариант протокола v2 датасета — карты с диска; прочие считаются на лету.
    cache = features.FeatureCache(store)
    cache.prepare([configs[name] for name in names])
    for name in names:
        run_series(name, configs[name], store, cache, seeds=args.seeds, device=args.device)


if __name__ == "__main__":
    main()
