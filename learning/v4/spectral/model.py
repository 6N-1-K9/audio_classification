"""Спектральные фронт-енды перед 2D CNN: убрать из Log-Mel окраску записывающего тракта.

Зачем: базовые модели принимают за дрона 100 % окон Salford без дрона (пробник,
отчёт 05) — они опираются на широкую форму спектра, общую для всех записей одного
тракта. Два детерминированных преобразования убирают её из входа:

* «whiten» — из карты вычитается огибающая, сглаженная по частоте: широкая форма
  спектра уходит, узкие пики (гармоники) и их ход по времени остаются;
* «delta» — разность соседних кадров: всё стационарное сокращается, остаётся
  только изменение по времени.

Свёрточный ствол — параметризованная CNN2D из learning/v3/models.py (та же, что
у базовой 2D CNN). Запуск — через run_sweep.py этого каталога (он готовит пути
импорта): models здесь — это модуль v3.
"""

import torch
from torch import nn
from torch.nn import functional as F

from models import CNN2D


class Whitened(nn.Module):
    """Log-Mel минус сглаженная по частоте огибающая (ширина — число mel-полос)."""

    def __init__(self, width=9):
        super().__init__()
        self.width = width

    def forward(self, mel):
        envelope = F.avg_pool2d(mel, (self.width, 1), stride=1, padding=(self.width // 2, 0),
                                count_include_pad=False)
        return mel - envelope


class Delta(nn.Module):
    """Разность соседних кадров: (B, 1, полосы, время) → (B, 1, полосы, время − 1)."""

    def forward(self, mel):
        return mel[..., 1:] - mel[..., :-1]


FRONTS = {"whiten": Whitened, "delta": Delta}


class SpectralCNN2D(nn.Module):
    def __init__(self, front="whiten", width=9, channels=(16, 32, 64), kernels=(3, 3, 3),
                 pools=(2, 2, 0), dropout=0.0):
        super().__init__()
        if front not in FRONTS:
            raise ValueError(f"Неизвестный фронт-енд: {front}; известные: {sorted(FRONTS)}")
        self.front = FRONTS[front](width) if front == "whiten" else FRONTS[front]()
        self.trunk = CNN2D(channels=channels, kernels=kernels, pools=pools, dropout=dropout)

    def forward(self, mel):
        return self.trunk(self.front(mel))


class DeltaCNN2D(SpectralCNN2D):
    """Тот же ствол с фронт-ендом «delta» — отдельное имя в реестре моделей."""

    def __init__(self, **params):
        params.pop("front", None)
        super().__init__(front="delta", **params)
