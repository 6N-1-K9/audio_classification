"""Сводные таблицы прогонов v4 — тот же сборщик, что в learning/v3/collect.py,
с корнем в learning/v4 (планы и результаты этапа лежат здесь).

Запуск из корня проекта: .venv-gpu/bin/python learning/v4/collect.py
"""

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "v3"
sys.path.insert(0, str(V3))

import collect  # noqa: E402


if __name__ == "__main__":
    collect.collect(HERE)
