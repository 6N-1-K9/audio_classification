"""Агрегация результатов серии прогонов по архитектуре (датасет v2).

Собирает runs/<арх>[_tag]/seed*/summary.json (создаются evaluate.py) и считает
среднее и стандартное отклонение ключевых метрик по сплитам. Итог —
runs/<арх>[_tag]/seeds_summary.json + таблица в консоль.

Запуск: aggregate.py --arch {1d_cnn,2d_cnn,rnn} [--tag СУФФИКС]
"""

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ARCHS = ("1d_cnn", "2d_cnn", "rnn")

FIELDS = ("precision", "recall", "f1", "roc_auc")
NESTED = {
    "false_alarms": ("fp_windows_per_hour", "flashes_per_hour"),
}


def mean_std(values):
    return {
        "mean": fmean(values),
        "std": pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=ARCHS, help="архитектура")
    parser.add_argument("--tag", default="",
                        help="суффикс каталога результатов (как при обучении)")
    args = parser.parse_args()

    out_dir = RUNS / (args.arch + (f"_{args.tag}" if args.tag else ""))
    summaries = {}
    for path in sorted(out_dir.glob("seed*/summary.json")):
        summaries[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    if not summaries:
        raise SystemExit(f"В {out_dir} нет результатов прогонов (seed*/summary.json).")

    aggregate = {
        "arch": args.arch,
        "n_runs": len(summaries),
        "operating_threshold": mean_std(
            [summary["operating_threshold"] for summary in summaries.values()]
        ),
        "runs": {},
    }
    for split in ("val", "test"):
        section = {}
        for field in FIELDS:
            values = [summary[split][field] for summary in summaries.values()]
            section[field] = mean_std(values)
        for group, subfields in NESTED.items():
            for subfield in subfields:
                values = [
                    summary[split][group][subfield] for summary in summaries.values()
                ]
                section[f"{group}.{subfield}"] = mean_std(values)
        aggregate[split] = section

    for name, summary in summaries.items():
        aggregate["runs"][name] = {
            "best_epoch": summary.get("best_epoch"),
            "val_loss": summary.get("val_loss_stored"),
            "operating_threshold": summary["operating_threshold"],
            "val_f1": summary["val"]["f1"],
            "test_f1": summary["test"]["f1"],
            "test_precision": summary["test"]["precision"],
            "test_recall": summary["test"]["recall"],
        }

    with (out_dir / "seeds_summary.json").open("w", encoding="utf-8") as file:
        json.dump(aggregate, file, ensure_ascii=False, indent=2)

    print(f"Прогонов: {aggregate['n_runs']}")
    stats = aggregate["operating_threshold"]
    print(f"Рабочий порог (аргмакс F1 на val): {stats['mean']:.2f} ± {stats['std']:.2f}")
    for name, info in aggregate["runs"].items():
        print(
            f"  {name}: эпоха {info['best_epoch']}, val_loss {info['val_loss']:.4f}, "
            f"порог {info['operating_threshold']:.2f}, "
            f"F1 val/test = {info['val_f1']:.3f}/{info['test_f1']:.3f}"
        )
    for split in ("val", "test"):
        print(f"[{split}] среднее ± ст.откл. по {aggregate['n_runs']} прогонам:")
        for field in FIELDS:
            stats = aggregate[split][field]
            print(f"  {field}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        for group, subfields in NESTED.items():
            for subfield in subfields:
                stats = aggregate[split][f"{group}.{subfield}"]
                print(f"  {group}.{subfield}: {stats['mean']:.1f} ± {stats['std']:.1f}")


if __name__ == "__main__":
    main()
