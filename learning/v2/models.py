"""Три архитектуры детектора «дрон / не дрон» по окну.

Спецификации перенесены из итерации 1 без изменений (раздел 6 саммари) —
это предмет сравнения, а не легаси: 1D CNN ест сырую волну, 2D CNN и CRNN —
Log-Mel карту 64x32. Обучение общее (train.py), loss — BCEWithLogitsLoss.
"""

import torch
from torch import nn


class DroneCNN1D(nn.Module):
    def __init__(self):
        super().__init__()

        # Первый блок ищет признаки в исходной звуковой волне.
        # Шаг свёртки и пулинг сокращают временную ось.
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=8, padding=28),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Усредняем каждый из 64 каналов по времени.
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(64, 1)

    def forward(self, audio):
        features = self.features(audio)
        summary = self.pool(features).squeeze(-1)

        # Один логит на окно. При обучении передаём его в BCEWithLogitsLoss.
        return self.classifier(summary).squeeze(-1)


class DroneCNN2D(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x32 -> 32x16

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x16 -> 16x8

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 1)

    def forward(self, mel):
        features = self.features(mel)
        summary = self.pool(features).squeeze(-1).squeeze(-1)
        return self.classifier(summary).squeeze(-1)


class DroneCRNN(nn.Module):
    def __init__(self, hidden_size=48):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x32 -> 32x16

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x16 -> 16x8

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # Усредняем частотную ось: остаётся последовательность (время, 32).
        self.pool = nn.AdaptiveAvgPool2d((None, 1))
        self.gru = nn.GRU(input_size=32, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, mel):
        features = self.features(mel)
        sequence = self.pool(features).squeeze(-1).transpose(1, 2)  # (B, время, 32)
        _, hidden = self.gru(sequence)
        return self.classifier(hidden.squeeze(0)).squeeze(-1)


if __name__ == "__main__":
    # Контроль переноса: формы выхода и число параметров должны совпасть
    # с разделом 6 саммари (16273 / 23585 / 26065).
    expected = {"1D CNN": (DroneCNN1D, torch.zeros(2, 1, 16_000), 16_273),
                "2D CNN": (DroneCNN2D, torch.zeros(2, 1, 64, 32), 23_585),
                "CRNN": (DroneCRNN, torch.zeros(2, 1, 64, 32), 26_065)}
    for name, (cls, batch, params_expected) in expected.items():
        model = cls().eval()
        with torch.inference_mode():
            logits = model(batch)
        params = sum(p.numel() for p in model.parameters())
        assert logits.shape == (2,), (name, logits.shape)
        assert params == params_expected, (name, params, params_expected)
        print(f"{name}: выход {tuple(logits.shape)}, параметров {params}")
