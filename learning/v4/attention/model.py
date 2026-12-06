"""Сеть с самовниманием на Log-Mel: свёрточный фронт без пулинга по времени → токены → attention.

Зачем: свёрточные головы усредняют признаки по времени поровну — и тишина, и
момент, где дрон слышен отчётливо, входят в итог с одним весом. Самовнимание
позволяет модели самой взвесить моменты времени. Частотная ось сжимается
свёртками и пулингом, времення остаётся (32 кадра = токены), дальше два слоя
Transformer и среднее по токенам. Вход — Log-Mel карта (B, 1, полосы, кадры).
"""

import math

import torch
from torch import nn


def sinusoidal(length, dimension):
    """Синусоидальное кодирование позиции: у каждого кадра свой фиксированный вектор."""
    position = torch.arange(length, dtype=torch.float32)[:, None]
    rates = torch.exp(torch.arange(0, dimension, 2, dtype=torch.float32)
                      * (-math.log(10_000.0) / dimension))
    encoding = torch.zeros(length, dimension)
    encoding[:, 0::2] = torch.sin(position * rates)
    encoding[:, 1::2] = torch.cos(position * rates)
    return encoding


class AttentionNet(nn.Module):
    def __init__(self, front_channels=(32, 32), dim=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        front = []
        in_channels = 1
        for out_channels in front_channels:
            front += [nn.Conv2d(in_channels, out_channels, 3, padding=1),
                      nn.BatchNorm2d(out_channels),
                      nn.ReLU(),
                      nn.MaxPool2d((2, 1))]   # частоту сжимаем, время не трогаем
            in_channels = out_channels
        self.front = nn.Sequential(*front)
        self.project = nn.Linear(front_channels[-1], dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(dim, 1)

    def forward(self, mel):
        features = self.front(mel)                       # (B, C, полосы', время)
        tokens = self.project(features.mean(dim=2).transpose(1, 2))   # (B, время, dim)
        tokens = tokens + sinusoidal(tokens.shape[1], tokens.shape[2]).to(tokens.device)
        encoded = self.encoder(tokens)
        return self.classifier(encoded.mean(dim=1)).squeeze(-1)
