"""Параллельный запуск серий прогонов по плану эксперимента.

Родительский процесс читает манифест и все окна в память один раз, считает все
варианты признаков плана (features.FeatureCache) и раздаёт серии дочерним
процессам через fork: массивы у детей общие (copy-on-write), а не по 727 МБ на
каждого. torch дети импортируют уже после fork — до этого родитель не выполняет
ни одного тензорного действия (иначе дочерний процесс может повиснуть на
унаследованном пуле потоков).

Каждая серия (одна конфигурация × все seed) идёт в одном процессе целиком;
готовые seed пропускаются, поэтому прерванный sweep запускается повторно.

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v3/sweep.py --plan <план>.json \
        [--device cuda] [--workers 3] [--threads 1] [--only ИМЯ ...]
"""

import argparse
import contextlib
import multiprocessing
import signal
import time
import traceback
from pathlib import Path

import data
import features
import plans


HERE = Path(__file__).resolve().parent
# Наследуются детьми через fork; заполняются в main() до создания пула.
CONFIGS = {}
STORE = None
CACHE = None
DEVICE = None
THREADS = 1
DEFAULT_SEEDS = [42, 7, 123, 2024, 31337]


def _worker(name):
    """Одна серия в дочернем процессе; возвращает итог для журнала sweep."""
    out_dir = HERE / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # Дети наследуют обработчик SIGTERM родителя; пул в конце работы снимает их
    # этим сигналом, и каждый ребёнок должен уйти молча, а не с трассировкой.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        # Подробный лог серии — в её каталог; в журнал sweep только итоговая строка.
        with (out_dir / "train.log").open("a", encoding="utf-8") as log, \
                contextlib.redirect_stdout(log):
            import torch

            import engine

            torch.set_num_threads(THREADS)
            summaries = engine.run_series(name, CONFIGS[name], STORE, CACHE, device=DEVICE)
        seeds = ", ".join(str(summary["seed"]) for summary in summaries)
        return name, "ok", f"seed {seeds}, {time.time() - started:.0f} с"
    except Exception:   # одна упавшая серия не должна ронять остальные
        return name, "error", traceback.format_exc().strip()


def main():
    global CONFIGS, STORE, CACHE, DEVICE, THREADS

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True, help="файл плана (experiments/<имя>.json)")
    parser.add_argument("--device", default=None, help="cpu или cuda (по умолчанию из конфигурации)")
    parser.add_argument("--workers", type=int, default=3, help="параллельных процессов")
    parser.add_argument("--threads", type=int, default=1, help="потоков torch на процесс")
    parser.add_argument("--only", nargs="*", default=None, help="имена серий (по умолчанию все)")
    parser.add_argument("--dry-run", action="store_true", help="только показать состав плана")
    args = parser.parse_args()

    configs = plans.load_plan(HERE / "experiments" / args.plan)
    names = args.only or list(configs)
    unknown = [name for name in names if name not in configs]
    if unknown:
        raise SystemExit(f"В плане {args.plan} нет серий: {unknown}")
    CONFIGS = {name: configs[name] for name in names}
    DEVICE = args.device
    THREADS = args.threads

    planned = ready = 0
    for name, config in CONFIGS.items():
        for seed in config.get("seeds", DEFAULT_SEEDS):
            planned += 1
            ready += (HERE / "runs" / name / f"seed{seed}" / "summary.json").exists()
    print(f"План {args.plan}: серий {len(names)}, прогонов {planned}, уже готово {ready}",
          flush=True)
    if args.dry_run:
        for name in names:
            print(f"  {name}")
        return

    STORE = data.Store()
    CACHE = features.FeatureCache(STORE)
    CACHE.prepare(list(CONFIGS.values()))
    print(f"данные в памяти: окон {len(STORE.rows)}, пробник {len(STORE.probe_rows)}", flush=True)

    # SIGTERM снимает sweep аккуратно: пул получает terminate, недоделанные seed
    # не записываются вовсе (каталог прогона появляется только целиком).
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)

    started = time.time()
    failed = []
    context = multiprocessing.get_context("fork")
    with context.Pool(args.workers) as pool:
        for name, status, message in pool.imap_unordered(_worker, names):
            elapsed = time.time() - started
            print(f"[{elapsed:6.0f} с] {name}: {status} — {message}", flush=True)
            if status != "ok":
                failed.append(name)
    print(f"Готово за {time.time() - started:.0f} с: серий {len(names)}, "
          f"с ошибками {len(failed)}{': ' + ', '.join(failed) if failed else ''}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
