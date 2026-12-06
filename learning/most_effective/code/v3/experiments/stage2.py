"""Генератор планов стадии 2 — комбинации факторов, оправдавшихся по одному.

Правило записано до запуска стадии 2; test в нём не участвует:
* фактор входит в число победителей, если его одиночный вариант (планы 01–05)
  значимо лучше базовой конфигурации той же архитектуры: попарная разность по
  5 seed, 95 % интервал Стьюдента не накрывает ноль;
* семейство — группа вариантов, меняющих одно и то же (одинаковый набор
  изменённых ключей конфигурации); в семействе берётся один вариант —
  с наибольшим средним приростом;
* две дорожки: «протокол» (прирост val F1) и «честная» (прирост AUC «дрон
  против пробника» на val);
* комбинации — все пары победителей и комбинация всех победителей
  (конфигурации объединяются слиянием непересекающихся ключей).

Запуск из корня проекта (после исполненных планов 01–05 и collect):
    .venv-gpu/bin/python learning/v3/experiments/stage2.py
Результаты: experiments/06_stage2_protocol.json, 07_stage2_honest.json,
            results/stage2_selection.json (кто победил и с каким приростом)
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3))

import collect  # noqa: E402


RULE = ("Победитель — лучший в своём семействе вариант стадии 1, значимо лучший базы по val "
        "(попарная разность по 5 seed, 95 % интервал не накрывает ноль). Комбинации — все пары "
        "победителей и все победители вместе. Дорожка «протокол» ранжирует по val F1, «честная» — "
        "по AUC «дрон против пробника» на val. Test в отборе не участвует.")


PLAN_FILES = ("01_optimization.json", "02_regularization.json", "03_input.json",
              "04_shape.json", "05_loss_select.json")
BASE = {"1d_cnn": "base_1d", "2d_cnn": "base_2d", "crnn": "base_crnn"}
TRACKS = {"protocol": ("val_f1", "06_stage2_protocol.json"),
          "honest": ("probe_val_roc_auc_vs_drone", "07_stage2_honest.json")}
DESCRIPTION = {
    "protocol": "Стадия 2, дорожка «протокол»: комбинации факторов, значимо улучшивших val F1 по одному "
                "(пары и все вместе); отбор по val, test не участвует.",
    "honest": "Стадия 2, дорожка «честная»: комбинации факторов, значимо улучшивших AUC «дрон против "
              "пробника» на val по одному (пары и все вместе).",
}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def changed_keys(config, prefix=()):
    """Какие ключи неполной конфигурации меняет вариант — путь целиком."""
    keys = []
    for key, value in config.items():
        if key == "model":
            continue
        path = prefix + (key,)
        keys.extend(changed_keys(value, path) if isinstance(value, dict) else [path])
    return tuple(sorted(keys))


def merge(base, extra):
    """Слияние неполных конфигураций; конфликт ключа — ошибка, а не тихая перезапись."""
    result = dict(base)
    for key, value in extra.items():
        if key not in result:
            result[key] = value
        elif isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge(result[key], value)
        else:
            raise SystemExit(f"Конфликт ключа {key!r} при слиянии конфигураций")
    return result


SHORT = {"1d_cnn": "1d", "2d_cnn": "2d", "crnn": "crnn"}


def stage_one_variants():
    """Варианты стадии 1: имя → архитектура, неполная конфигурация, семейство, короткая метка."""
    variants = {}
    for filename in PLAN_FILES:
        plan = json.loads((HERE / filename).read_text(encoding="utf-8"))
        for run in plan["runs"]:
            config = dict(run["config"])
            arch = config.pop("model")
            parts = run["name"].split("_", 2)       # e3_2d_wave-rms → (e3, 2d, wave-rms)
            if len(parts) != 3 or parts[1] != SHORT[arch] or not parts[2]:
                raise SystemExit(f"Не разобрано имя серии {run['name']}")
            keys = changed_keys(config)
            variants[run["name"]] = {
                "arch": arch, "config": config, "label": parts[2], "keys": keys,
                "family": "+".join(key[-1] for key in keys),
            }
    return variants


def paired(runs, name, base_name, column):
    """Средняя попарная разность «вариант − база» и полуширина интервала 95 %."""
    variant = runs.loc[runs.name == name].set_index("seed")[column]
    base = runs.loc[runs.name == base_name].set_index("seed")[column]
    difference = (variant - base).dropna().to_numpy()
    if len(difference) < 2:
        return None
    half = T975[len(difference) - 1] * difference.std(ddof=1) / np.sqrt(len(difference))
    return {"mean": float(difference.mean()), "half": float(half), "seeds": int(len(difference))}


def main():
    collect.collect(V3)
    runs = pd.read_csv(V3 / "results" / "results.csv")
    variants = stage_one_variants()
    finished = set(runs.name)

    selection = {"rule": RULE, "tracks": {}}
    for track, (column, filename) in TRACKS.items():
        winners = {}
        for arch, base_name in BASE.items():
            family_best = {}
            for name, variant in variants.items():
                if variant["arch"] != arch or name not in finished:
                    continue
                stats = paired(runs, name, base_name, column)
                if stats is None:
                    continue
                stats.update({"name": name, "label": variant["label"], "family": variant["family"],
                              "significant": stats["mean"] - stats["half"] > 0})
                current = family_best.get(variant["family"])
                if current is None or stats["mean"] > current["mean"]:
                    family_best[variant["family"]] = stats
            winners[arch] = {family: stats for family, stats in sorted(family_best.items())
                             if stats["significant"]}
        selection["tracks"][track] = winners

        # План: пары победителей и комбинация всех победителей, по каждой архитектуре.
        plan_runs, seen = [], set()
        for arch, chosen in winners.items():
            names = [stats["name"] for stats in chosen.values()]
            combos = [list(pair) for pair in combinations(names, 2)]
            if len(names) > 2:
                combos.append(names)
            for combo in combos:
                # Победители разных семейств могут менять один ключ (db_ref и db_ref+scale):
                # такую пару объединить нельзя — она пропускается.
                keys = [key for name in combo for key in variants[name]["keys"]]
                if len(keys) != len(set(keys)):
                    continue
                config = {"model": arch}
                for name in combo:
                    config = merge(config, variants[name]["config"])
                run_name = f"s2{track[0]}_{arch.split('_')[0]}_" + "__".join(
                    variants[name]["label"] for name in combo)
                if run_name in seen:
                    raise SystemExit(f"Дубль имени серии {run_name}")
                seen.add(run_name)
                plan_runs.append({"name": run_name, "config": config})
        (HERE / filename).write_text(
            json.dumps({"description": DESCRIPTION[track], "runs": plan_runs},
                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{filename}: {len(plan_runs)} серий")
        for arch, chosen in winners.items():
            for family, stats in chosen.items():
                print(f"  {track:8s} {arch:7s} {family:24s} ← {stats['name']}: "
                      f"Δ {stats['mean']:+.4f} [{stats['mean'] - stats['half']:+.4f}; "
                      f"{stats['mean'] + stats['half']:+.4f}]")
    # Не в experiments/: plans.plan_files() считает планом любой json там, а у файла отбора другая структура.
    selection_path = V3 / "results" / "stage2_selection.json"
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{selection_path.relative_to(V3)} записан")


def series_config(name):
    """Конфигурация серии по имени — из планов стадий 1 и 2 (один источник: файлы планов)."""
    for path in sorted(HERE.glob("0[0-9]_*.json")):
        for run in json.loads(path.read_text(encoding="utf-8"))["runs"]:
            if run["name"] == name:
                return run["config"]
    raise KeyError(f"Серии {name!r} нет в планах learning/v3/experiments")


def final_candidates():
    """Кандидаты этапа v5, по три на архитектуру: база, лучший по протоколу и лучший «честный».

    Отбор только по val (F1 протокола или AUC «дрон против пробника») среди базы,
    одиночных вариантов стадии 1 и комбинаций соответствующей дорожки стадии 2.
    Для отобранных конфигураций этап v5 повторяет обучение на свежих seed —
    так видна цена выбора из многих серий по одному и тому же val.
    """
    collect.collect(V3)
    series = pd.read_csv(V3 / "results" / "series.csv")
    candidates = {}
    for arch, base in BASE.items():
        part = series[series.model == arch].set_index("name")
        stage_one = [name for name in part.index if name != base and not name.startswith(("s2p_", "s2h_"))]
        candidates[base] = {"series": base, "config": {"model": arch}}
        for track, prefix, column in (("protocol", "s2p_", "val_f1"),
                                      ("honest", "s2h_", "probe_val_roc_auc_vs_drone")):
            pool = part.loc[[base] + stage_one + [name for name in part.index if name.startswith(prefix)]]
            best = pool[column].idxmax()
            # Имя кандидата — метка; конфигурация и серия-источник показателей — по лучшей серии.
            candidates[f"{prefix}{SHORT[arch]}"] = {"series": best, "config": series_config(best)}
    return candidates


if __name__ == "__main__":
    main()
