"""Классические модели на статических признаках спектра — «линейная проба» и деревья.

Зачем: если логистическая регрессия на 128 числах даёт то же качество, что
свёрточные сети, глубина сети не является ограничением — предел задаёт не модель.
Признаки — статистика Log-Mel карты окна протокола v2: среднее и разброс каждой
из 64 полос по времени (128 чисел), в расширенном наборе — ещё перцентили 10, 50
и 90 (320 чисел). Модели — scikit-learn, без обучения нейросетей.

Результаты записываются в том же формате, что у нейросетей движка (summary.json,
protocol.json, scores.npz), поэтому собираются общим collect.py. Состав словаря
summary повторяет engine.run_one: движок во время свипов не правится, а этот
скрипт работает параллельно с ним.

Запуск из корня проекта: .venv-gpu/bin/python learning/v4/classical/run.py [--only ИМЯ ...]
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


HERE = Path(__file__).resolve().parent          # learning/v4/classical
V4 = HERE.parent
V3 = V4.parent / "v3"
sys.path.insert(0, str(V3))

import data  # noqa: E402
import engine  # noqa: E402
import features  # noqa: E402
import metrics  # noqa: E402


RUNS = V4 / "runs"
SEEDS = [42, 7, 123, 2024, 31337]


def feature_sets(mel):
    """Статистика полос по времени: «stats» — среднее и разброс; «statsq» — ещё перцентили."""
    mean = mel.mean(axis=2)
    std = mel.std(axis=2)
    low, middle, high = np.percentile(mel, [10, 50, 90], axis=2)
    return {
        "stats": np.concatenate([mean, std], axis=1).astype(np.float64),
        "statsq": np.concatenate([mean, std, low, middle, high], axis=1).astype(np.float64),
    }


def make_model(kind, seed):
    """Модель по имени; у стохастических seed задаёт случайность."""
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    if kind == "rf":
        return make_pipeline(StandardScaler(),
                             RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                    n_jobs=4, random_state=seed))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              random_state=seed)
    if kind == "svm":
        return make_pipeline(StandardScaler(),
                             SVC(C=1.0, gamma="scale", probability=True, random_state=seed))
    raise ValueError(f"Неизвестная модель: {kind}")


def model_size(kind, model, features_count):
    """«Параметры» модели: у линейной — число весов, у деревьев — число листьев."""
    if kind == "logreg":
        return features_count + 1
    if kind == "rf":
        return int(sum(estimator.tree_.n_leaves for estimator in model[-1].estimators_))
    if kind == "hgb":
        return int(sum(int(tree.nodes["is_leaf"].sum())
                       for stage in model._predictors for tree in stage))
    return None


def evaluate(name, config, seed, store, probabilities, probe_probabilities, fit,
             elapsed, cost_info):
    """summary.json по той же схеме, что engine.run_one (порог — аргмакс F1 на val)."""
    rows = store.rows
    roles = engine.role_indices(store, config)

    def targets_of(indices):
        return np.array([1 if rows[index]["label"] == "drone" else 0 for index in indices])

    select_targets = targets_of(roles["select"])
    select_probs = probabilities[roles["select"]]
    threshold = metrics.best_f1_threshold(select_targets, select_probs)
    summary = {
        "name": name,
        "engine_version": engine.ENGINE_VERSION,
        "seed": seed,
        "config_hash": engine.config_hash(config),
        "model": config["model"],
        "threshold": threshold,
        "best_epoch": None,
        "epochs_run": None,
        "seconds": elapsed,
        "train_fit": fit,
        "train_fit_final": fit,
        "model_cost": cost_info,
        "select": {
            "windows": len(select_probs),
            "drone_windows": int(select_targets.sum()),
            "f1": metrics.confusion(select_targets, select_probs, threshold)[6],
            "roc_auc": metrics.roc_auc(select_targets, select_probs),
        },
        "data": {
            "train": {"drone": int((targets_of(roles["train"]) == 1).sum()),
                      "no_drone": int((targets_of(roles["train"]) == 0).sum())},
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
            engine.set_details(store, [rows[index] for index in indices],
                               probabilities[indices], threshold)
            if indices is not None and len(indices) else None
        )
    split_of = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    summary["probe"] = {}
    for split in data.SPLITS:
        summary["probe"][split] = engine.probe_details(
            store, roles[f"probe_{split}"], probe_probabilities[roles[f"probe_{split}"]],
            threshold, probabilities[(split_of == split) & is_drone])
    return summary


def run_series(name, config, store, mel, mel_probe):
    """Серия классической модели: все её seed (у детерминированной — один прогон)."""
    kind, feature_set = config["model_params"]["kind"], config["model_params"]["features"]
    out_dir = RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = engine.config_hash(config)
    marker = out_dir / "series.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8"))["config_hash"] != digest:
        raise SystemExit(f"Каталог {name} уже занят серией с другой конфигурацией")
    marker.write_text(json.dumps({"name": name, "config": config, "config_hash": digest},
                                 ensure_ascii=False, indent=2), encoding="utf-8")

    features_all = feature_sets(mel)[feature_set]
    features_probe = feature_sets(mel_probe)[feature_set]
    roles = engine.role_indices(store, config)
    train = roles["train"]
    labels = np.array([1 if store.rows[index]["label"] == "drone" else 0 for index in train])
    protocol = {"config": config, "environment": {
        "python": sys.version.split()[0], "torch": "—", "numpy": np.__version__,
        "scikit-learn": sklearn.__version__, "platform": sys.platform,
        "torch_threads": None, "device": "cpu", "gpu": None}}
    for seed in config["seeds"]:
        seed_dir = out_dir / f"seed{seed}"
        if (seed_dir / "summary.json").exists():
            print(f"[{name} seed {seed}] уже посчитан, пропускаю", flush=True)
            continue
        started = time.time()
        model = make_model(kind, seed)
        model.fit(features_all[train], labels)
        probabilities = model.predict_proba(features_all)[:, 1]
        probe_probabilities = model.predict_proba(features_probe)[:, 1]
        clipped = np.clip(probabilities[train], 1e-7, 1 - 1e-7)
        fit = engine.fit_details(np.log(clipped / (1 - clipped)), labels)
        summary = evaluate(name, config, seed, store, probabilities, probe_probabilities, fit,
                           time.time() - started,
                           {"params": model_size(kind, model, features_all.shape[1]),
                            "macs": None, "activation_bytes": None,
                            "features": features_all.shape[1]})
        # Каталог прогона появляется целиком или не появляется вовсе.
        with TemporaryDirectory(dir=out_dir, prefix=f".tmp-seed{seed}-") as temporary:
            stage = Path(temporary)
            (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
            (stage / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
            np.savez_compressed(stage / "scores.npz", p=probabilities.astype(np.float32),
                                probe_p=probe_probabilities.astype(np.float32))
            if seed_dir.exists():
                shutil.rmtree(seed_dir)
            stage.rename(seed_dir)
        print(f"[{name} seed {seed}] готово: порог {summary['threshold']:.2f}, "
              f"F1 val/test = {summary['val']['f1']:.3f}/{summary['test']['f1']:.3f}, "
              f"{summary['seconds']:.0f} с", flush=True)


def plan():
    """Серии классических моделей: модель × набор признаков (SVM — только базовый набор,
    она медленная на 320 признаках)."""
    runs = []
    for kind in ("logreg", "rf", "hgb", "svm"):
        for feature_set in (("stats", "statsq") if kind != "svm" else ("stats",)):
            runs.append({
                "name": f"c_{kind}_{feature_set}",
                "config": engine.merge_config({
                    "model": f"classical_{kind}",
                    "model_params": {"kind": kind, "features": feature_set},
                    "seeds": [0] if kind == "logreg" else SEEDS,
                }),
            })
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None, help="имена серий (по умолчанию все)")
    args = parser.parse_args()
    runs = {run["name"]: run["config"] for run in plan()}
    unknown = [name for name in (args.only or []) if name not in runs]
    if unknown:
        raise SystemExit(f"Нет таких серий: {unknown}")
    store = data.Store()
    cache = features.FeatureCache(store)
    mel, mel_probe = cache.mel({}), cache.mel({}, probe=True)
    for name in (args.only or list(runs)):
        run_series(name, runs[name], store, mel, mel_probe)


if __name__ == "__main__":
    main()
