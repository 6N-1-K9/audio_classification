"""GRU прямо на кадрах Log-Mel — без свёрточного фронта.

Зачем: в CRNN свёртки с пулингом сжимают время до 8 шагов, и GRU видит уже
сильно огрублённую последовательность. Здесь GRU читает все 32 кадра и сама
решает, какие переходы между кадрами важны. Вход Log-Mel стандартизуется внутри
каждого окна (минус среднее, делить на отклонение): карта v2 лежит в области
−80…0 дБ, и без этого первый слой GRU работает на больших отрицательных числах.

Вход — Log-Mel карта (B, 1, 64, T) протокола v2 (64 полосы).
"""

import torch
from torch import nn


class MelGRU(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=0.2, window_norm=True):
        super().__init__()
        self.window_norm = window_norm
        self.gru = nn.GRU(input_size=64, hidden_size=hidden, num_layers=layers,
                          batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden, 1)

    def forward(self, mel):
        features = mel.squeeze(1)                       # (B, полосы, время)
        if self.window_norm:
            mean = features.mean(dim=(1, 2), keepdim=True)
            std = features.std(dim=(1, 2), keepdim=True)
            features = (features - mean) / (std + 1e-5)
        sequence = features.transpose(1, 2)             # (B, время, полосы)
        _, hidden = self.gru(sequence)
        # Последнее состояние прямой ветви и первое обратной.
        summary = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.classifier(self.dropout(summary)).squeeze(-1)
