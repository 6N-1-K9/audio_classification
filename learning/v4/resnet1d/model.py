"""ResNet-1D на сырой волне: остаточные блоки вместо плоской цепочки свёрток.

Зачем: базовая 1D CNN — три свёртки с пулингом и рецептивным полем около 60 мс.
Здесь стволовая свёртка (ядро 64, шаг 8 — как в v2) и четыре стадии по два
остаточных блока: глубина без затухания градиента, рецептивное поле шире
(блоки без пулинга подряд суммируют поля), в голове среднее и максимум по времени.
Вход — та же сырая волна (B, 1, 16000), как у базовой 1D CNN.
"""

import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock1D(nn.Module):
    """Два свёрточных слоя с нормировкой и остаточной связью через 1×1 при смене каналов."""

    def __init__(self, in_channels, out_channels, kernel):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel, padding=kernel // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (None if in_channels == out_channels else
                         nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, bias=False),
                                       nn.BatchNorm1d(out_channels)))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        identity = x if self.shortcut is None else self.shortcut(x)
        return F.relu(out + identity)


class ResNet1D(nn.Module):
    def __init__(self, channels=(16, 32, 64, 64), blocks=2, kernel=9,
                 stem_kernel=64, stem_stride=8, pool=4, dropout=0.0):
        super().__init__()
        # Отступ (k − s) / 2 при ядре 64 и шаге 8 даёт 2000 отсчётов — как первый слой v2.
        stem_pad = (stem_kernel - stem_stride) // 2
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels[0], stem_kernel, stride=stem_stride, padding=stem_pad, bias=False),
            nn.BatchNorm1d(channels[0]),
            nn.ReLU(),
        )
        stages = []
        for position, out_channels in enumerate(channels):
            in_channels = channels[position - 1] if position else channels[0]
            for _ in range(blocks):
                stages.append(BasicBlock1D(in_channels, out_channels, kernel))
                in_channels = out_channels
            if position < len(channels) - 1:
                # Средний пулинг: усредняет, а не выбирает самый громкий отсчёт.
                stages.append(nn.AvgPool1d(pool))
        self.stages = nn.Sequential(*stages)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * channels[-1], 1)

    def forward(self, audio):
        features = self.stages(self.stem(audio))
        summary = torch.cat([features.mean(dim=-1), features.amax(dim=-1)], dim=1)
        return self.classifier(self.dropout(summary)).squeeze(-1)
