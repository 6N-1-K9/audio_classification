"""CRNN: сверточный экстрактор признаков + рекуррентный слой по времени.

Вход — та же карта Log-Mel 64x32, что у 2D CNN. Свертки выделяют локальные
паттерны «частота x время», частотная ось усредняется, и по времени (8 шагов)
проходит GRU, который видит последовательность. Классификатор — по последнему
состоянию GRU.
"""

import torch
from torch import nn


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
    model = DroneCRNN().eval()
    batch = torch.zeros(2, 1, 64, 32)

    with torch.inference_mode():
        logits = model(batch)

    assert logits.shape == (2,), logits.shape
    print(f"Вход: {tuple(batch.shape)}")
    print(f"Выход: {tuple(logits.shape)}")
    print(f"Обучаемых параметров: {sum(p.numel() for p in model.parameters())}")
