"""Параллельный запуск серий v4: движок, данные и планы — из learning/v3, модели — из этого каталога.

Каждый новый метод лежит в своей папке и подключается к общему тренировочному
циклу через models.register_model (в том процессе, где учится модель: родитель
torch не импортирует — см. sweep.py v3). Результаты и планы — в learning/v4.

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v4/run_sweep.py --plan <имя>.json \
        [--device cuda] [--workers 3] [--threads 1] [--only ИМЯ ...]
"""

import argparse
import contextlib
import importlib
import multiprocessing
import signal
import sys
import time
import traceback
from pathlib import Path


HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "v3"
sys.path.insert(0, str(V3))
sys.path.insert(0, str(HERE))

import data  # noqa: E402
import features  # noqa: E402
import plans  # noqa: E402


# имя метода → (модуль, класс, тип входа)
METHODS = {
    "resnet1d": ("resnet1d.model", "ResNet1D", "wave"),
    "tcn": ("tcn.model", "TCN", "wave"),
    "attention": ("attention.model", "AttentionNet", "mel"),
    "mel_gru": ("mel_gru.model", "MelGRU", "mel"),
    "whitened_cnn": ("spectral.model", "SpectralCNN2D", "mel"),
    "delta_cnn": ("spectral.model", "DeltaCNN2D", "mel"),
}
DEFAULT_SEEDS = [42, 7, 123, 2024, 31337]

# Наследуются детьми через fork; заполняются в main() до создания пула.
CONFIGS = {}
STORE = None
CACHE = None
DEVICE = None
THREADS = 1


def register_models():
    """Подключить методы v4 к реестру движка (вызывается в процессе обучения)."""
    import models

    for name, (module_name, class_name, input_kind) in METHODS.items():
        if name not in models.MODEL_SPECS:
            models.register_model(name, input_kind, getattr(importlib.import_module(module_name), class_name))


def _worker(name):
    """Одна серия в дочернем процессе; возвращает итог для журнала."""
    out_dir = HERE / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # Дети наследуют обработчик SIGTERM родителя; пул снимает их этим сигналом в конце.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with (out_dir / "train.log").open("a", encoding="utf-8") as log, \
                contextlib.redirect_stdout(log):
            import torch

            import engine

            torch.set_num_threads(THREADS)
            register_models()
            summaries = engine.run_series(name, CONFIGS[name], STORE, CACHE, device=DEVICE,
                                          out_root=HERE / "runs")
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

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)

    started = time.time()
    failed = []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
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
