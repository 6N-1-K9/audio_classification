"""Дымовой тест движка: короткие прогоны (1 seed, 2 эпохи) на каждый нечастый путь
конфигурации. Запускается после правок движка и при смене среды или устройства.

Проверяется, что каждый путь доходит до готового каталога прогона с осмысленными
числами, а на устройстве один и тот же seed даёт тот же результат (повтор).

Запуск из корня проекта: .venv-gpu/bin/python learning/v3/smoke.py [--device cuda]
"""

import argparse
from pathlib import Path

import numpy as np

import data
import engine
import features


HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "_smoke"

CASES = {
    "wave_rms": {"model": "1d_cnn", "input": {"wave": {"norm": "rms"}}},
    "wave_peak": {"model": "1d_cnn", "input": {"wave": {"norm": "peak"}}},
    "mel_band": {"model": "2d_cnn", "input": {"mel": {"scale": "band"}}},
    "mel_pcen_fft": {"model": "crnn", "input": {"mel": {"pcen": True, "n_fft": 512, "hop": 256}}},
    "mel_abs": {"model": "2d_cnn", "input": {"mel": {"db_ref": "1.0", "scale": "global"}}},
    "wave_highpass": {"model": "1d_cnn", "input": {"wave": {"highpass_hz": 150}}},
    "mel_fmin": {"model": "2d_cnn", "input": {"mel": {"fmin": 300, "scale": "band"}}},
    "allpos": {"model": "1d_cnn", "data": {"balance": "none"}, "train": {"loss": "pos_weight"}},
    "balanced": {"model": "2d_cnn", "data": {"balance": "none"}, "train": {"loss": "balanced"}},
    "random_labels": {"model": "crnn", "data": {"labels": "random"}},
    "subset_mics": {"model": "1d_cnn", "data": {"balance": "none", "train_mics": ["M5", "M1"]},
                    "train": {"loss": "balanced"}},
    "fold": {"model": "1d_cnn",
             "data": {"balance": "none",
                      "fold": {"holdout": ["Ed_Fp_10_F15_N_W_dw"],
                               "select": ["Ed_M3_10_F15_N_E_dw"]}},
             "train": {"loss": "balanced"}},
    "schedule": {"model": "1d_cnn",
                 "train": {"epochs": 4, "patience": 2, "schedule": "onecycle",
                           "optimizer": "adamw", "weight_decay": 0.01, "label_smoothing": 0.1,
                           "grad_clip": 1.0, "select_by": "val_auc", "batch_size": 64}},
    "sgd_cosine": {"model": "2d_cnn", "train": {"optimizer": "sgd", "lr": 0.01, "schedule": "cosine"}},
    "shape_1d": {"model": "1d_cnn",
                 "model_params": {"channels": [32, 64, 128, 64], "kernels": [128, 9, 5, 3],
                                  "strides": [8, 1, 1, 1], "paddings": [60, 4, 2, 1],
                                  "pools": [2, 4, 0, 0], "norm": "group", "dropout": 0.5,
                                  "head": "avgmax", "pool_kind": "avg"}},
    "shape_crnn": {"model": "crnn",
                   "model_params": {"bidirectional": True, "head": "mean", "rnn_layers": 2,
                                    "dropout": 0.3, "norm": "none"}},
}


def sanity(name, summary):
    """Ожидаемые поля есть и числа конечны; иначе серия не считается проверенной.

    val обязателен везде, кроме режима фолда: там серия val может быть в обучении,
    и метрики val намерено не считаются.
    """
    problems = []
    if summary["data"]["fold"] is None and summary["val"] is None:
        problems.append("нет val")
    if summary["data"]["fold"] is not None and summary["fold"] is None:
        problems.append("нет fold")
    for role in ("val", "test", "fold"):
        if summary[role] is None:
            continue
        for field in ("f1", "roc_auc", "precision", "recall"):
            value = summary[role][field]
            if not np.isfinite(value):
                problems.append(f"{role}.{field} = {value}")
    if summary["test"] is None:
        problems.append("нет test")
    if problems:
        raise SystemExit(f"Дымовой тест «{name}» не пройден: {problems}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=None, help="потоков torch на процесс")
    parser.add_argument("--only", nargs="*", default=None, help="имена проверок (по умолчанию все)")
    args = parser.parse_args()

    import torch

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    store = data.Store()
    cache = features.FeatureCache(store)
    print(f"устройство {args.device}, потоков torch {torch.get_num_threads()}", flush=True)
    for name, config in CASES.items():
        if args.only and name not in args.only:
            continue
        config = dict(config, train={**config.get("train", {}), "epochs": 2})
        [summary] = engine.run_series(name, config, store, cache, seeds=[42],
                                      out_root=OUT, device=args.device)
        sanity(name, summary)
        repeat = f"{name}_repeat"
        [again] = engine.run_series(repeat, config, store, cache, seeds=[42],
                                    out_root=OUT, device=args.device)
        with np.load(OUT / name / "seed42" / "scores.npz") as first, \
                np.load(OUT / repeat / "seed42" / "scores.npz") as second:
            identical = np.array_equal(first["p"], second["p"])

        def show(value):
            return "—" if value is None else f"{value:.3f}"

        val, test, fold = (summary[role]["f1"] if summary[role] else None
                           for role in ("val", "test", "fold"))
        print(f"  {name:15s} F1 val {show(val)} test {show(test)} fold {show(fold)}"
              f" | повтор {'тождественен' if identical else 'РАЗЛИЧАЕТСЯ'} | {summary['seconds']:.1f} с",
              flush=True)


if __name__ == "__main__":
    main()
