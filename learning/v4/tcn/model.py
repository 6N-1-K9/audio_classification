"""TCN — температурно-свёрточная сеть на огибающей сырой волны.

Зачем: базовые сети смотрят на короткие фрагменты (~60 мс) и усредняют результат.
У дрона информативна и модуляция огибающей во времени (биения лопастей, изменение
громкости при пролёте). Здесь стволовой каскад сжимает волну до 500 отсчётов в
секунду (полосы до 250 Гц), а затем дилатационные свёртки с растущим шагом
охватывают ~0,5 с истории при малом числе параметров. Вход — сырая волна.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DilatedBlock1D(nn.Module):
    """Свёртка с dilation + нормировка + ReLU и остаточная связь."""

    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return F.relu(x + self.dropout(self.bn(self.conv(x))))


class TCN(nn.Module):
    def __init__(self, stem_channels=(16, 32), channels=32, kernel=3, levels=4, dropout=0.1):
        super().__init__()
        # 16000 → 2000 Гц (ствол, как первый слой v2) → 500 Гц (шаг 4).
        self.stem = nn.Sequential(
            nn.Conv1d(1, stem_channels[0], 64, stride=8, padding=28),
            nn.BatchNorm1d(stem_channels[0]),
            nn.ReLU(),
            nn.Conv1d(stem_channels[0], stem_channels[1], 9, stride=4, padding=4),
            nn.BatchNorm1d(stem_channels[1]),
            nn.ReLU(),
        )
        blocks = []
        for level in range(levels):
            in_channels = stem_channels[-1] if level == 0 else channels
            if in_channels != channels:
                blocks.append(nn.Conv1d(in_channels, channels, 1))
            blocks.append(DilatedBlock1D(channels, kernel, dilation=2 ** level, dropout=dropout))
        self.tcn = nn.Sequential(*blocks)
        self.classifier = nn.Linear(2 * channels, 1)

    def forward(self, audio):
        features = self.tcn(self.stem(audio))
        summary = torch.cat([features.mean(dim=-1), features.amax(dim=-1)], dim=1)
        return self.classifier(summary).squeeze(-1)
