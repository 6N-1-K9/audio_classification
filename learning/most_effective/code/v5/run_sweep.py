"""Параллельный запуск серий v5: движок v3, модели v3 и v4, результаты и планы — здесь.

Это тот же запуск, что learning/v4/run_sweep.py, с корнем в learning/v5:
диагностические прогоны (кривые обучения, случайные метки, кросс-валидация по
сериям) и финальные кандидаты лежат отдельно от настроек v3 и методов v4.
Модуль v4 загружается по пути файла: у v5 свой run_sweep.py с тем же именем,
и обычный импорт взял бы его самого.

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v5/run_sweep.py --plan <имя>.json \
        [--device cuda] [--workers 3] [--threads 1] [--only ИМЯ ...]
"""

import importlib.util
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.path.insert(0, str(V4))

_spec = importlib.util.spec_from_file_location("v4_run_sweep", V4 / "run_sweep.py")
v4_run_sweep = importlib.util.module_from_spec(_spec)
sys.modules["v4_run_sweep"] = v4_run_sweep   # иначе pickle не сериализует _worker для пула процессов
_spec.loader.exec_module(v4_run_sweep)
v4_run_sweep.HERE = HERE   # планы и результаты — в каталоге v5


if __name__ == "__main__":
    v4_run_sweep.main()
