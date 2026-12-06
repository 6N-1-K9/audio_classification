"""Линейная разделимость источников и дрона внутри записи Salford — по представлениям входа.

Две задачи, одна и та же простая модель (логистическая регрессия на среднем и
разбросе каждой mel-полосы по времени) и разные представления входа:

* «источник»: окна Salford без дрона (пробник) против фона ESC-50 train.
  AUC около 1 — тракты линейно различимы, и модели могут решить задачу
  «дрон / не дрон», не глядя на дрон;
* «внутри Salford»: окна с дроном против окон без дрона тех же записей,
  разбиение по сериям (модель не видит проверочную серию). AUC выше 0,5 —
  сигнал дрона в этом представлении есть и переносится на незнакомую серию.

Запуск из корня проекта: .venv-gpu/bin/python learning/v3/diagnostics/source_separability.py
Результат: learning/v3/results/source_separability.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent          # learning/v3/diagnostics
V3 = HERE.parent
sys.path.insert(0, str(V3))

import data  # noqa: E402
import features  # noqa: E402


OUT = V3 / "results" / "source_separability.csv"
LEARN = ("train", "val")


def representations(store, cache):
    """{имя: (карты датасета, карты пробника)} для разных представлений входа."""
    base, probe = cache.mel({}), cache.mel({}, probe=True)
    variants = {"Log-Mel v2 (дБ от максимума окна)": (base, probe)}
    for fmin in (150, 300):
        variants[f"Log-Mel, полосы от {fmin} Гц"] = (cache.mel({"fmin": fmin}),
                                                     cache.mel({"fmin": fmin}, probe=True))
    variants["PCEN"] = (cache.mel({"pcen": True}), cache.mel({"pcen": True}, probe=True))
    variants["Log-Mel, абсолютные дБ"] = (cache.mel({"db_ref": "1.0"}),
                                          cache.mel({"db_ref": "1.0"}, probe=True))
    # Минус огибающая, сглаженная по частоте (9 полос) — фронт-енд «whiten» из learning/v4.
    variants["Log-Mel минус огибающая по частоте"] = tuple(
        matrix - uniform_filter1d(matrix, size=9, axis=1, mode="nearest") for matrix in (base, probe))
    variants["Разность соседних кадров"] = (base[..., 1:] - base[..., :-1],
                                           probe[..., 1:] - probe[..., :-1])
    return variants


def statistics(matrix):
    """Среднее и разброс каждой полосы по времени."""
    return np.concatenate([matrix.mean(axis=2), matrix.std(axis=2)], axis=1).astype(np.float64)


def source_auc(x_probe, x_background, probe_groups, background_groups):
    """AUC «Salford без дрона против ESC-50», кросс-валидация по группам."""
    design = np.concatenate([x_probe, x_background])
    target = np.r_[np.ones(len(x_probe)), np.zeros(len(x_background))]
    groups = np.r_[probe_groups, background_groups]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    probabilities = cross_val_predict(model, design, target, groups=groups,
                                      cv=GroupKFold(5), method="predict_proba")[:, 1]
    return roc_auc_score(target, probabilities)


def within_auc(x_drone, x_probe, drone_groups, probe_groups):
    """AUC «дрон против пробника» внутри Salford: модель не видит проверочную серию."""
    design = np.concatenate([x_drone, x_probe])
    target = np.r_[np.ones(len(x_drone)), np.zeros(len(x_probe))]
    groups = np.r_[drone_groups, probe_groups]
    series = sorted(set(probe_groups))
    keep = np.isin(groups, series)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    probabilities = cross_val_predict(model, design[keep], target[keep], groups=groups[keep],
                                      cv=GroupKFold(len(series)), method="predict_proba")[:, 1]
    auc = roc_auc_score(target[keep], probabilities)
    biggest = max(series, key=lambda name: (groups[keep] == name).sum())
    mask = groups[keep] == biggest
    return auc, roc_auc_score(target[keep][mask], probabilities[mask]), biggest


def main():
    store = data.Store()
    cache = features.FeatureCache(store)
    rows = store.rows
    probe_rows = store.probe_rows
    split = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    series = np.array([data.series_of(row) for row in rows])
    source = np.array([row["src_file"] for row in rows])
    probe_series = np.array([data.series_of(row) for row in probe_rows])

    background_train = (split == "train") & ~is_drone
    drone = np.isin(split, LEARN) & is_drone
    probe = np.isin([row["split"] for row in probe_rows], LEARN)

    results = []
    for name, (matrix, probe_matrix) in representations(store, cache).items():
        print(f"представление: {name} {matrix.shape}", flush=True)
        x = statistics(matrix)
        x_probe = statistics(probe_matrix)
        auc_source = source_auc(x_probe, x[background_train], probe_series, source[background_train])
        auc_all, auc_biggest, biggest = within_auc(x[drone], x_probe[probe], series[drone],
                                                   probe_series[probe])
        results.append({
            "representation": name, "mel_shape": "x".join(map(str, matrix.shape[1:])),
            "auc_source_salford_vs_esc50": auc_source,
            "auc_within_salford_loso": auc_all, "loso_biggest_series": biggest,
            "auc_within_salford_biggest_series": auc_biggest,
        })
        print(f"  источник: AUC {auc_source:.4f}; внутри Salford: {auc_all:.4f} "
              f"({biggest}: {auc_biggest:.4f})", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"готово → {OUT.relative_to(V3)}")


if __name__ == "__main__":
    main()
