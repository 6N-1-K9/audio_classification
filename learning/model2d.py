"""2D CNN на Log-Mel спектрограммах: детектор «дрон / не дрон» по окну.

Вход — карта 64 mel-полос x 32 временных кадра (1 секунда, 16 кГц).
Структура зеркальна 1D CNN: три блока Conv-BN-ReLU + MaxPool, затем
усреднение по времени и частоте и линейный классификатор.
"""

import torch
from torch import nn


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


if __name__ == "__main__":
    model = DroneCNN2D().eval()
    batch = torch.zeros(2, 1, 64, 32)

    with torch.inference_mode():
        logits = model(batch)

    assert logits.shape == (2,), logits.shape
    print(f"Вход: {tuple(batch.shape)}")
    print(f"Выход: {tuple(logits.shape)}")
    print(f"Обучаемых параметров: {sum(p.numel() for p in model.parameters())}")
