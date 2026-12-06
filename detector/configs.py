"""Рецепты рабочей тройки и проверка конфигураций.

Рецепты — точные копии конфигураций финальных прогонов этапа пп.10–11
(learning/most_effective/<арх>/series.json, серии final_s2p_1d / final_s2h_crnn /
final_s2p_2d из плана 04_final): поля, значения и порядок семян совпадают, поэтому
переобучение по рецепту в той же среде воспроизводит архив (проверка smoke.py).

DEFAULTS и merge_config — порт v3: полный словарь с проверкой имён (опечатка
должна падать, а не молча превращаться в «проверили, эффекта нет»). Поля,
оставшиеся от экспериментального движка (фолды, расписания lr, веса классов и
прочее), здесь не реализованы: assert_trainable_config отклоняет конфигурацию
с недефолтным значением такого поля — честная ошибка вместо тихого игнорирования.
Эксперименты с этими ветками — в замороженном архиве learning/v3–v5.
"""

import hashlib
import json

import models


# Умолчания v3 (движок 3.1): состав полей как в архивных protocol.json.
DEFAULTS = {
    "model": "1d_cnn",
    "model_params": {},
    "device": "cpu",
    "input": {
        # none — как в v2 (сырая амплитуда); rms / peak — громкость окна убирается;
        # highpass_hz — отсечь частоты ниже порога (фильтр фиксированный)
        "wave": {"norm": "none", "highpass_hz": None},
        # параметры спектрограммы; scale — нормировка карт по статистике train
        "mel": {"n_fft": 1024, "hop": 512, "n_mels": 64, "fmin": 0, "db_ref": "max",
                "pcen": False, "scale": "none"},
    },
    "data": {
        "balance": "drop_1to1",   # drop_1to1 — протокол v2
        "labels": "true",         # random — тест на запоминание (не поддерживается тут)
        "train_events": None,
        "train_mics": None,
        "fold": None,
    },
    "train": {
        "optimizer": "adam",
        "lr": 0.001,
        "weight_decay": 0.0,
        "momentum": 0.9,
        "batch_size": 32,
        "epochs": 12,
        "patience": None,
        "min_delta": 0.0,
        "schedule": "none",
        "select_by": "val_loss",
        "loss": "bce",
        "label_smoothing": 0.0,
        "grad_clip": None,
        "shuffle": "generator",
    },
    "seeds": [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009],
    "keep_checkpoint": True,
}

RECIPES = {
    # 1D CNN — детектор на устройство: голова max + GroupNorm (серия s2p_1d_head-max__norm-group)
    "1d_cnn": {
        "model": "1d_cnn",
        "model_params": {"head": "max", "norm": "group"},
        "device": "cuda",
        "input": {
            "wave": {"norm": "none", "highpass_hz": None},
            "mel": {"n_fft": 1024, "hop": 512, "n_mels": 64, "fmin": 0,
                    "db_ref": "max", "pcen": False, "scale": "none"},
        },
        "data": {"balance": "drop_1to1", "labels": "true", "train_events": None,
                 "train_mics": None, "fold": None},
        "train": {"optimizer": "adam", "lr": 0.001, "weight_decay": 0.0, "momentum": 0.9,
                  "batch_size": 32, "epochs": 12, "patience": None, "min_delta": 0.0,
                  "schedule": "none", "select_by": "val_loss", "loss": "bce",
                  "label_smoothing": 0.0, "grad_clip": None, "shuffle": "generator"},
        "seeds": [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009],
        "keep_checkpoint": True,
    },
    # CRNN — эталон честной детекции: dropout 0,5 + полосы от 300 Гц (серия s2h_crnn_drop0.5__fmin300)
    "crnn": {
        "model": "crnn",
        "model_params": {"dropout": 0.5},
        "device": "cuda",
        "input": {
            "wave": {"norm": "none", "highpass_hz": None},
            "mel": {"n_fft": 1024, "hop": 512, "n_mels": 64, "fmin": 300,
                    "db_ref": "max", "pcen": False, "scale": "none"},
        },
        "data": {"balance": "drop_1to1", "labels": "true", "train_events": None,
                 "train_mics": None, "fold": None},
        "train": {"optimizer": "adam", "lr": 0.001, "weight_decay": 0.0, "momentum": 0.9,
                  "batch_size": 32, "epochs": 12, "patience": None, "min_delta": 0.0,
                  "schedule": "none", "select_by": "val_loss", "loss": "bce",
                  "label_smoothing": 0.0, "grad_clip": None, "shuffle": "generator"},
        "seeds": [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009],
        "keep_checkpoint": True,
    },
    # 2D CNN — мостик и сравнение: 128 полос, абсолютные дБ, нормировка скаляром (серия s2p_2d_db-abs-scl__mel128)
    "2d_cnn": {
        "model": "2d_cnn",
        "model_params": {},
        "device": "cuda",
        "input": {
            "wave": {"norm": "none", "highpass_hz": None},
            "mel": {"n_fft": 1024, "hop": 512, "n_mels": 128, "fmin": 0,
                    "db_ref": "1.0", "pcen": False, "scale": "global"},
        },
        "data": {"balance": "drop_1to1", "labels": "true", "train_events": None,
                 "train_mics": None, "fold": None},
        "train": {"optimizer": "adam", "lr": 0.001, "weight_decay": 0.0, "momentum": 0.9,
                  "batch_size": 32, "epochs": 12, "patience": None, "min_delta": 0.0,
                  "schedule": "none", "select_by": "val_loss", "loss": "bce",
                  "label_smoothing": 0.0, "grad_clip": None, "shuffle": "generator"},
        "seeds": [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009],
        "keep_checkpoint": True,
    },
}


def merge_config(partial):
    """Полная конфигурация: заданное поверх умолчаний, с проверкой имён параметров.

    Неизвестный ключ — ошибка: опечатка в рецепте не должна молча превращаться
    в «проверили, эффекта нет». model_params — свободный словарь: его ключи
    проверяет models (ValueError неизвестной архитектуры).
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


def _unsupported(checks):
    """Список полей с неподдерживаемыми значениями; ожидание — значение или набор."""
    problems = []
    for path, expected, actual in checks:
        ok = actual in expected if isinstance(expected, (set, tuple, list)) else actual == expected
        if not ok:
            problems.append(f"{path} = {actual!r} (не поддерживается кодом исполнения; "
                            f"экспериментальные ветки — в архиве learning/v3–v5)")
    return problems


def _inference_checks(config):
    """Поля, влияющие на вход и роли инференса: (путь, ожидание, значение)."""
    dcfg = config["data"]
    return [
        ("data.balance", "drop_1to1", dcfg["balance"]),
        ("data.train_events", None, dcfg["train_events"]),
        ("data.train_mics", None, dcfg["train_mics"]),
        ("data.fold", None, dcfg["fold"]),
        ("input.wave.norm", ("none", "rms", "peak"), config["input"]["wave"]["norm"]),
    ]


def assert_trainable_config(config):
    """Конфигурацию можно исполнить этим кодом? Иначе ValueError со списком.

    Обучение поддерживает только протокол v2: фиксированные лосс, оптимизатор и
    выбор эпохи. Отклоняется и инференс-независимое (расписания, веса классов),
    чтобы рецепт нельзя было «обучить» с веткой, которую код молча игнорирует.
    """
    tcfg = config["train"]
    checks = _inference_checks(config) + [
        ("data.labels", "true", config["data"]["labels"]),
        ("train.optimizer", "adam", tcfg["optimizer"]),
        ("train.schedule", "none", tcfg["schedule"]),
        ("train.select_by", "val_loss", tcfg["select_by"]),
        ("train.loss", "bce", tcfg["loss"]),
        ("train.label_smoothing", 0.0, tcfg["label_smoothing"]),
        ("train.grad_clip", None, tcfg["grad_clip"]),
        ("train.shuffle", "generator", tcfg["shuffle"]),
        ("train.patience", None, tcfg["patience"]),
    ]
    problems = _unsupported(checks)
    if config["model"] not in models.MODEL_SPECS:
        problems.append(f"model = {config['model']!r} (неизвестная модель)")
    # Нормировка карты и волны проверяются построением: неизвестное значение упадёт ниже.
    if problems:
        raise ValueError("Конфигурация не поддерживается кодом исполнения:\n  " + "\n  ".join(problems))


def assert_inferenceable_config(config):
    """Конфигурацию можно исполнить на готовых весах (оценка, инференс)?

    Проверяется только то, что меняет вход или роли: нормировка по train зависит
    от баланса и отборов, порог — от val после отброса. Прочие train-поля на
    инференс не влияют (и в чекпойнте они уже отработали).
    """
    checks = _inference_checks(config)
    problems = _unsupported(checks)
    if config["model"] not in models.MODEL_SPECS:
        problems.append(f"model = {config['model']!r} (неизвестная модель)")
    scale = config["input"]["mel"]["scale"]
    if scale not in ("none", "global", "band"):
        problems.append(f"input.mel.scale = {scale!r} (неизвестная нормировка)")
    if problems:
        raise ValueError("Конфигурация не поддерживается кодом исполнения:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    # Контроль: рецепты совпадают с конфигурациями архивных серий пофайлово.
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    archive = root / "learning" / "most_effective"
    for recipe, config in RECIPES.items():
        merged = merge_config(config)
        assert merged == config, f"рецепт {recipe} не сходится с умолчаниями"
        assert_trainable_config(config)
        saved = json.loads((archive / recipe / "series.json").read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise SystemExit(f"рецепт {recipe} отличается от архивной конфигурации")
        print(f"рецепт {recipe}: совпадает с архивом, отпечаток {config_hash(config)}")
