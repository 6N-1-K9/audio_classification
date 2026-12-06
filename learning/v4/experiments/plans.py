"""Генератор планов v4 — детерминированно пишет json в experiments/.

План 00 — новые методы с параметрами по умолчанию против базового протокола v2
(те же 5 seed, тот же цикл обучения). План 01 — по одному изменению параметров
на метод: проверка, не сидит ли результат в неудачно выбранной ширине или глубине.

Запуск из корня проекта: .venv-gpu/bin/python learning/v4/experiments/plans.py
"""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("resnet1d", "tcn", "attention", "mel_gru", "whitened_cnn", "delta_cnn")


def plan_methods():
    runs = [{"name": f"m_{method}", "config": {"model": method, "keep_checkpoint": method in
                                               ("resnet1d", "whitened_cnn")}}
            for method in METHODS]
    return ("Новые методы с параметрами по умолчанию: ResNet-1D и TCN на сырой волне; "
            "самовнимание и GRU на Log-Mel; 2D CNN с фронт-ендом «минус огибающая по частоте» "
            "(whitened) и «разность кадров» (delta)."), runs


def plan_variants():
    variants = {
        "resnet1d": {
            "wide": {"channels": [32, 64, 128, 128]},
            "deep": {"channels": [16, 32, 64, 64, 128], "blocks": 3},
            "drop": {"dropout": 0.3},
        },
        "tcn": {
            "levels6": {"levels": 6},
            "wide": {"channels": 48, "stem_channels": [24, 48]},
            "drop0": {"dropout": 0.0},
        },
        "attention": {
            "small": {"dim": 32, "layers": 1, "heads": 2},
            "big": {"dim": 128, "layers": 3},
            "drop": {"dropout": 0.3},
        },
        "mel_gru": {
            "small": {"hidden": 32, "layers": 1},
            "big": {"hidden": 128, "layers": 3},
            "nonorm": {"window_norm": False},
            "drop0": {"dropout": 0.0},
        },
        "whitened_cnn": {
            "w5": {"width": 5},
            "w15": {"width": 15},
            "drop": {"dropout": 0.3},
            "scaled": {"input": {"mel": {"scale": "band"}}},
        },
        "delta_cnn": {
            "drop": {"dropout": 0.3},
            "scaled": {"input": {"mel": {"scale": "band"}}},
        },
    }
    runs = []
    for method, changes in variants.items():
        for label, params in changes.items():
            params = dict(params)
            config = {"model": method, "model_params": {
                key: value for key, value in params.items() if key != "input"}}
            if "input" in params:
                config["input"] = params["input"]
            runs.append({"name": f"v_{method}_{label}", "config": config})
    return ("Варианты новых методов: ширина, глубина, dropout; для спектральных фронт-ендов — "
            "ширина сглаживания и нормировка карт по train."), runs


def main():
    seen = set()
    for index, (builder) in enumerate((plan_methods, plan_variants)):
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
