"""Сводные таблицы прогонов для отчётных ноутбуков (learning/v3, learning/v4, …).

Читает runs/<серия>/series.json и runs/<серия>/seed<N>/{summary.json, protocol.json}
и складывает в results/:
* results.csv — строка на прогон (серия × seed);
* series.csv — строка на серию: среднее и σ по seed;
* configs.csv — параметры серии (развёрнутая конфигурация) и план, где она задана.
Каталоги runs/, начинающиеся с «_», служебные (сверки, журналы) и не собираются.
Прогоны разных версий движка не смешиваются: collect.py останавливается с ошибкой.

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v3/collect.py            # learning/v3
    .venv-gpu/bin/python learning/v4/collect.py            # learning/v4 (обёртка)
"""

import json
from pathlib import Path

import pandas as pd

import plans


METRICS = ("f1", "precision", "recall", "roc_auc")
SETS = ("val", "test", "val_full", "test_full", "fold")

# Что усредняется по seed в series.csv: качество на val/test, полный recall, пробник, fit.
SUMMARY_COLUMNS = [
    "select_f1", "select_roc_auc",
    "val_f1", "val_precision", "val_recall", "val_roc_auc",
    "val_recall_at_fpr_0.01", "val_recall_at_fpr_0.05", "val_flashes_per_hour",
    "val_full_f1", "val_full_recall", "val_full_roc_auc",
    "test_f1", "test_precision", "test_recall", "test_roc_auc",
    "test_recall_at_fpr_0.01", "test_recall_at_fpr_0.05", "test_flashes_per_hour",
    "test_full_f1", "test_full_recall", "test_full_roc_auc",
    "fold_f1", "fold_recall", "fold_precision", "fold_roc_auc", "fold_flashes_per_hour",
    "fit_loss", "fit_accuracy", "fit_final_loss", "fit_final_accuracy",
    "probe_val_alarm_share", "probe_test_alarm_share",
    "probe_val_roc_auc_vs_drone", "probe_test_roc_auc_vs_drone",
    "best_epoch", "threshold", "seconds",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_of_runs(root):
    """{имя серии: имя файла плана} по всем планам каталога experiments/."""
    owner = {}
    for path in sorted((root / "experiments").glob("*.json")):
        for name in plans.load_plan(path):
            if name in owner:
                raise SystemExit(f"Серия {name} есть в двух планах: {owner[name]} и {path.name}")
            owner[name] = path.name
    return owner


def run_row(name, seed_dir):
    summary = read_json(seed_dir / "summary.json")
    protocol = read_json(seed_dir / "protocol.json")
    row = {
        "name": name,
        "engine_version": summary.get("engine_version", "3.0"),
        "seed": summary["seed"],
        "model": summary["model"],
        "threshold": summary["threshold"],
        "best_epoch": summary["best_epoch"],
        "epochs_run": summary["epochs_run"],
        "seconds": summary["seconds"],
        "params": summary["model_cost"]["params"],
        "macs": summary["model_cost"]["macs"],
        "activation_bytes": summary["model_cost"]["activation_bytes"],
        "train_drone": summary["data"]["train"]["drone"],
        "train_no_drone": summary["data"]["train"]["no_drone"],
        "train_events": len(summary["data"]["events"]),
        "fit_loss": summary["train_fit"]["loss"],
        "fit_accuracy": summary["train_fit"]["accuracy"],
        "fit_drone_recall": summary["train_fit"]["drone_recall"],
        "fit_final_loss": summary["train_fit_final"]["loss"],
        "fit_final_accuracy": summary["train_fit_final"]["accuracy"],
        "select_f1": summary["select"]["f1"],
        "select_roc_auc": summary["select"]["roc_auc"],
        "device": protocol["environment"]["device"],
        "gpu": protocol["environment"]["gpu"],
        "torch": protocol["environment"]["torch"],
        "config_hash": summary["config_hash"],
    }
    for role in SETS:
        info = summary[role]
        for field in METRICS:
            row[f"{role}_{field}"] = info[field] if info else None
        for level in ("0.01", "0.05"):
            row[f"{role}_recall_at_fpr_{level}"] = (info["recall_at_fpr"][level]
                                                    if info and "recall_at_fpr" in info else None)
        for field in ("fp_windows_per_hour", "flashes_per_hour", "monitored_hours"):
            row[f"{role}_{field}"] = info["false_alarms"][field] if info else None
        row[f"{role}_windows"] = info["windows"] if info else 0
    for split in ("train", "val", "test"):
        for field in ("alarm_share", "mean_probability", "roc_auc_vs_drone", "windows"):
            row[f"probe_{split}_{field}"] = summary["probe"][split][field]
    return row


def config_row(name, plan, series):
    config = series["config"]
    train, mel, wave = config["train"], config["input"]["mel"], config["input"]["wave"]
    fold = config["data"]["fold"]
    return {
        "name": name,
        "plan": plan,
        "config_hash": series["config_hash"],
        "model": config["model"],
        "optimizer": train["optimizer"],
        "lr": train["lr"],
        "weight_decay": train["weight_decay"],
        "batch_size": train["batch_size"],
        "epochs": train["epochs"],
        "patience": train["patience"],
        "schedule": train["schedule"],
        "select_by": train["select_by"],
        "loss": train["loss"],
        "label_smoothing": train["label_smoothing"],
        "shuffle": train["shuffle"],
        "balance": config["data"]["balance"],
        "labels": config["data"]["labels"],
        "train_events": (None if config["data"]["train_events"] is None
                         else len(config["data"]["train_events"])),
        "train_mics": (None if config["data"]["train_mics"] is None
                       else len(config["data"]["train_mics"])),
        "fold_holdout": None if fold is None else "+".join(fold["holdout"]),
        "fold_select": None if fold is None else "+".join(fold["select"]),
        "wave_norm": wave["norm"],
        "wave_highpass_hz": wave.get("highpass_hz"),
        "mel_n_fft": mel["n_fft"],
        "mel_hop": mel["hop"],
        "mel_n_mels": mel["n_mels"],
        "mel_fmin": mel.get("fmin", 0),
        "mel_db_ref": mel["db_ref"],
        "mel_pcen": mel["pcen"],
        "mel_scale": mel["scale"],
        "model_params": json.dumps(config["model_params"], ensure_ascii=False, sort_keys=True),
        "device": config["device"],
        "seeds": len(config["seeds"]),
    }


def collect(root):
    """Собрать таблицы каталога (learning/v3, learning/v4, …) в его results/."""
    root = Path(root)
    runs_dir = root / "runs"
    owner = plan_of_runs(root)
    versions = set()
    runs, configs, grouped = [], [], []
    for series_dir in sorted(runs_dir.iterdir()):
        marker = series_dir / "series.json"
        if not series_dir.is_dir() or series_dir.name.startswith("_") or not marker.exists():
            continue
        series = read_json(marker)
        if series["name"] != series_dir.name:
            raise SystemExit(f"series.json называет серию {series['name']} "
                             f"в каталоге {series_dir.name}")
        configs.append(config_row(series_dir.name, owner.get(series_dir.name, "—"), series))
        seeds = sorted(path.parent for path in series_dir.glob("seed*/summary.json"))
        if not seeds:
            continue
        rows = [run_row(series_dir.name, seed_dir) for seed_dir in seeds]
        for row in rows:
            versions.add(row.pop("engine_version"))
        runs.extend(rows)
        frame = pd.DataFrame(rows)
        # σ — популяционное (как pstdev в v2): разброс по прогонам серии.
        summary_row = {"name": series_dir.name, "plan": owner.get(series_dir.name, "—"),
                       "model": series["config"]["model"], "n_seeds": len(rows),
                       "params": frame["params"].iloc[0], "macs": frame["macs"].iloc[0]}
        for column in SUMMARY_COLUMNS:
            values = frame[column].astype(float)
            summary_row[column] = values.mean()
            summary_row[f"{column}_std"] = values.std(ddof=0)
        grouped.append(summary_row)
    if len(versions) > 1:
        raise SystemExit(
            f"Прогоны посчитаны разными версиями движка: {sorted(versions)}. "
            f"Старые каталоги {runs_dir} нужно пересчитать (движок менялся после них)."
        )
    output = root / "results"
    output.mkdir(exist_ok=True)
    pd.DataFrame(runs).to_csv(output / "results.csv", index=False)
    pd.DataFrame(configs).to_csv(output / "configs.csv", index=False)
    pd.DataFrame(grouped).to_csv(output / "series.csv", index=False)
    print(f"{root.name}: прогонов {len(runs)}, серий с результатами {len(grouped)}, "
          f"серий в планах {len(configs)} → {output.relative_to(root.parent)}")
    return output


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="каталог этапа (по умолчанию — где лежит этот collect.py)")
    args = parser.parse_args()
    collect(args.root)


if __name__ == "__main__":
    main()
