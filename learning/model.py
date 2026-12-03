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

        # Один логит на окно. При обучении передадим его в BCEWithLogitsLoss.
        return self.classifier(summary).squeeze(-1)


if __name__ == "__main__":
    model = DroneCNN1D().eval()
    batch = torch.zeros(2, 1, 16_000)

    with torch.inference_mode():
        logits = model(batch)

    assert logits.shape == (2,), logits.shape
    print(f"Вход: {tuple(batch.shape)}")
    print(f"Выход: {tuple(logits.shape)}")
    print(f"Обучаемых параметров: {sum(p.numel() for p in model.parameters())}")
