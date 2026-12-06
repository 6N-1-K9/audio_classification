"""Генератор планов экспериментов v3 — детерминированно пишет json в experiments/.

Планы не пишутся руками: повторный запуск воспроизводит тот же список серий.
Стадия 1 — один фактор за раз относительно базовой конфигурации (протокол v2),
чтобы каждый эффект читался отдельно от остальных. Имена серий уникальны во
всех планах (каталог runs/ общий): <план>_<архитектура>_<фактор><значение>.

Запуск из корня проекта: .venv-gpu/bin/python learning/v3/experiments/plans.py
"""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHS = {"1d": "1d_cnn", "2d": "2d_cnn", "crnn": "crnn"}
MEL_ARCHS = {"2d": "2d_cnn", "crnn": "crnn"}


def base(short, **config):
    """Конфигурация «архитектура + заданное»."""
    return {"model": ARCHS[short], **config}


def plan_base():
    """Базовые конфигурации протокола v2 — точка сравнения всех вариантов."""
    runs = [{"name": f"base_{short}", "config": base(short, keep_checkpoint=True)}
            for short in ARCHS]
    return "Протокол v2 без изменений: повторение трёх архитектур в среде v3 (GPU).", runs


def plan_optimization():
    """E1: оптимизация — скорость обучения, оптимизатор, батч, бюджет, расписание lr."""
    runs = []
    for short in ARCHS:
        for lr in (1e-4, 3e-4, 3e-3):
            runs.append({"name": f"e1_{short}_lr{lr:g}",
                         "config": base(short, train={"lr": lr})})
        for weight_decay in (1e-3, 1e-2, 1e-1):
            runs.append({"name": f"e1_{short}_adamw-wd{weight_decay:g}",
                         "config": base(short, train={"optimizer": "adamw",
                                                      "weight_decay": weight_decay})})
        for lr in (1e-2, 1e-1):
            runs.append({"name": f"e1_{short}_sgd-lr{lr:g}",
                         "config": base(short, train={"optimizer": "sgd", "lr": lr})})
        for batch in (16, 64, 128):
            runs.append({"name": f"e1_{short}_batch{batch}",
                         "config": base(short, train={"batch_size": batch})})
        runs.append({"name": f"e1_{short}_ep30",
                     "config": base(short, train={"epochs": 30, "patience": 8})})
        runs.append({"name": f"e1_{short}_cos30",
                     "config": base(short, train={"epochs": 30, "schedule": "cosine"})})
        runs.append({"name": f"e1_{short}_onec30",
                     "config": base(short, train={"epochs": 30, "schedule": "onecycle"})})
    return ("E1. Оптимизация: lr {1e-4, 3e-4, 3e-3} против базовой 1e-3; AdamW с weight decay "
            "{1e-3, 1e-2, 1e-1}; SGD с моментом (lr 1e-2, 1e-1); батч {16, 64, 128} против 32; "
            "бюджет 30 эпох с ранней остановкой; расписания cosine и onecycle на 30 эпох."), runs


def plan_regularization():
    """E2: регуляризация — dropout, сглаживание меток, нормировка слоёв."""
    runs = []
    for short in ARCHS:
        for dropout in (0.25, 0.5):
            runs.append({"name": f"e2_{short}_drop{dropout:g}",
                         "config": base(short, model_params={"dropout": dropout})})
        runs.append({"name": f"e2_{short}_ls0.1",
                     "config": base(short, train={"label_smoothing": 0.1})})
        runs.append({"name": f"e2_{short}_norm-none",
                     "config": base(short, model_params={"norm": "none"})})
        runs.append({"name": f"e2_{short}_norm-group",
                     "config": base(short, model_params={"norm": "group"})})
    return ("E2. Регуляризация: dropout {0.25, 0.5} в свёрточных блоках; сглаживание меток 0.1; "
            "нормировка слоёв: без нормировки и GroupNorm вместо BatchNorm."), runs


def plan_input():
    """E3: вход — громкость сырой волны, низкие частоты, параметры спектрограммы и нормировка карт.

    Низкие частоты (фильтр верхних частот у волны, fmin у mel-фильтров) — попытка
    убрать из входа примету записывающего тракта: базовые модели принимают за дрона
    100 % окон Salford без дрона (пробник, отчёт 05, раздел «Пробник»).
    """
    wave_variants = {
        "wave-rms": {"norm": "rms"},
        "wave-peak": {"norm": "peak"},
        "hp150": {"highpass_hz": 150},
        "hp300": {"highpass_hz": 300},
    }
    runs = [{"name": f"e3_1d_{label}", "config": base("1d", input={"wave": wave})}
            for label, wave in wave_variants.items()]
    variants = {
        "scl-global": {"scale": "global"},
        "scl-band": {"scale": "band"},
        "db-abs": {"db_ref": "1.0"},
        "db-abs-scl": {"db_ref": "1.0", "scale": "global"},
        "pcen": {"pcen": True},
        "pcen-scl": {"pcen": True, "scale": "global"},
        "mel32": {"n_mels": 32},
        "mel128": {"n_mels": 128},
        "fft512": {"n_fft": 512, "hop": 256},
        "fft2048": {"n_fft": 2048},
        "fft256": {"n_fft": 256, "hop": 128},
        "hop256": {"hop": 256},
        "fmin150": {"fmin": 150},
        "fmin300": {"fmin": 300},
    }
    for short in MEL_ARCHS:
        for label, mel in variants.items():
            runs.append({"name": f"e3_{short}_{label}",
                         "config": base(short, input={"mel": mel})})
    return ("E3. Вход: сырая волна — нормировка громкости окна (rms, peak) и фильтр верхних частот "
            "(150, 300 Гц); Log-Mel — нормировка карт по train (скаляр и по полосам), абсолютные "
            "децибелы вместо относительных, PCEN, 32 и 128 полос, n_fft {256, 512, 2048}, шаг 256, "
            "нижняя граница полос 150 и 300 Гц."), runs


def plan_shape():
    """E4: форма сети — ширина, ядра, глубина, пулинг, голова."""
    one_d = "1d_cnn"
    runs = [
        {"name": "e4_1d_ch32-64-128", "config": base("1d", model_params={"channels": [32, 64, 128]})},
        {"name": "e4_1d_ch24-48-96", "config": base("1d", model_params={"channels": [24, 48, 96]})},
        {"name": "e4_1d_ch8-16-32", "config": base("1d", model_params={"channels": [8, 16, 32]})},
        # Ядро первого слоя задаёт самое мелкое время анализа: 32 / 128 / 256 отсчётов (64 в базе).
        {"name": "e4_1d_k32", "config": base(
            "1d", model_params={"kernels": [32, 9, 5], "paddings": [14, 4, 2]})},
        {"name": "e4_1d_k128", "config": base(
            "1d", model_params={"kernels": [128, 9, 5], "paddings": [60, 4, 2]})},
        {"name": "e4_1d_k256", "config": base(
            "1d", model_params={"kernels": [256, 9, 5], "paddings": [124, 4, 2]})},
        {"name": "e4_1d_stride4", "config": base(
            "1d", model_params={"strides": [4, 1, 1], "paddings": [30, 4, 2]})},
        {"name": "e4_1d_depth4", "config": base(
            "1d", model_params={"channels": [16, 32, 64, 128], "kernels": [64, 9, 5, 3],
                                "strides": [8, 1, 1, 1], "paddings": [28, 4, 2, 1],
                                "pools": [4, 4, 2, 0]})},
        # Без пулинга после третьего блока и ещё два блока: рецептивное поле ~75 мс
        # вместо ~60 мс — захватывается модуляция огибающей.
        {"name": "e4_1d_depth5-rf", "config": base(
            "1d", model_params={"channels": [16, 32, 32, 64, 64],
                                "kernels": [64, 9, 5, 3, 3], "strides": [8, 1, 1, 1, 1],
                                "paddings": [28, 4, 2, 1, 1], "pools": [4, 4, 0, 0, 0]})},
        {"name": "e4_1d_pool-avg", "config": base("1d", model_params={"pool_kind": "avg"})},
        {"name": "e4_1d_head-max", "config": base("1d", model_params={"head": "max"})},
        {"name": "e4_1d_head-avgmax", "config": base("1d", model_params={"head": "avgmax"})},
    ]
    for label, params in {
        "ch32-64-128": {"channels": [32, 64, 128]},
        "ch8-16-32": {"channels": [8, 16, 32]},
        "depth4": {"channels": [16, 32, 32, 64], "kernels": [3, 3, 3, 3], "pools": [2, 2, 2, 0]},
        "k5": {"kernels": [5, 5, 5]},
        "pool-avg": {"pool_kind": "avg"},
        "head-avgmax": {"head": "avgmax"},
    }.items():
        runs.append({"name": f"e4_2d_{label}", "config": base("2d", model_params=params)})
    for label, params in {
        "h32": {"hidden": 32},
        "h96": {"hidden": 96},
        "bi": {"bidirectional": True},
        "head-mean": {"head": "mean"},
        "layers2": {"rnn_layers": 2},
    }.items():
        runs.append({"name": f"e4_crnn_{label}", "config": base("crnn", model_params=params)})
    return ("E4. Форма: 1D CNN — ширина {8,24,32}, ядро первого слоя {32,128,256}, шаг 4, глубина 4 и 5 "
            "блоков, средний пулинг, головы max и avg+max; 2D CNN — ширина, глубина, ядро 5, "
            "пулинг, голова; CRNN — скрытый размер {32,96}, двунаправленная GRU, усреднение по "
            "времени, два слоя."), runs


def plan_loss_select():
    """E5–E6: состав train (все позитивы с весом класса вместо отброса) и правило выбора эпохи."""
    runs = []
    for short in ARCHS:
        runs.append({"name": f"e5_{short}_allpos",
                     "config": base(short, data={"balance": "none"},
                                    train={"loss": "pos_weight"})})
        runs.append({"name": f"e6_{short}_sel-auc",
                     "config": base(short, train={"select_by": "val_auc"})})
    return ("E5. Все позитивы train (3530 вместо 3116) с весом класса вместо отброса; оценка — "
            "по-прежнему на наборах протокола v2. E6. Лучшая эпоха по val ROC-AUC вместо val_loss."), runs


PLANS = [plan_base, plan_optimization, plan_regularization, plan_input, plan_shape, plan_loss_select]


def main():
    seen = set()
    for index, builder in enumerate(PLANS):
        description, runs = builder()
        names = [run["name"] for run in runs]
        clash = sorted(seen.intersection(names))
        if clash:
            raise SystemExit(f"Дубль имён серий: {clash}")
        seen.update(names)
        path = HERE / f"{index:02}_{builder.__name__.removeprefix('plan_')}.json"
        path.write_text(json.dumps({"description": description, "runs": runs},
                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(runs)} серий")


if __name__ == "__main__":
    main()
