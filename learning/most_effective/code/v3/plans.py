"""Планы экспериментов: json-файл с именованными конфигурациями серий.

Формат плана:
    {"description": "что проверяем",
     "runs": [{"name": "имя_серии", "config": {...}}, ...]}

config — частичная конфигурация движка: недостающее берётся из engine.DEFAULTS,
неизвестные ключи — ошибка (engine.merge_config). Имя серии — имя каталога
результатов, поэтому допускаются только буквы, цифры, точка, дефис и подчёркивание.

Планы пишет experiments/plans.py (детерминированно, из кода), а не руки: список
прогонов воспроизводится повторным запуском генератора.
"""

import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def load_plan(path):
    """Серии плана: {имя: частичная конфигурация} в порядке файла."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"В плане {path} нет списка runs")
    configs = {}
    for run in runs:
        name = run.get("name") if isinstance(run, dict) else None
        if not isinstance(name, str) or not NAME.match(name):
            raise ValueError(f"Недопустимое имя серии в плане {path}: {name!r}")
        if name in configs:
            raise ValueError(f"Дубль имени серии в плане {path}: {name}")
        if not isinstance(run.get("config"), dict):
            raise ValueError(f"У серии {name} в плане {path} нет словаря config")
        configs[name] = run["config"]
    return configs


def plan_files():
    """Все планы каталога experiments по порядку имени."""
    return sorted((HERE / "experiments").glob("*.json"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", nargs="?", type=Path, default=None,
                        help="файл плана (по умолчанию — перечень всех)")
    args = parser.parse_args()
    if args.plan is None:
        for path in plan_files():
            print(f"{path.name}: {len(load_plan(path))} серий")
    else:
        for name, config in load_plan(args.plan).items():
            print(name, json.dumps(config, ensure_ascii=False))
