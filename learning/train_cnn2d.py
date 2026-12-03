"""Обучение 2D CNN (Log-Mel): гиперпараметры и цикл как в train_cnn1d.

Adam lr=1e-3, batch 32, 12 эпох, CPU, seed 42, атомарный чекпойнт лучшей
эпохи по val_loss. Отличается только загрузчиком и моделью.

Запуск: train_cnn2d.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset2d import MelFeatures, read_feature_rows
from model2d import DroneCNN2D
from train_cnn1d import run_epoch


CHECKPOINT = Path(__file__).resolve().with_name("cnn2d_baseline.pt")
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.001
SEED = 42


def main():
    torch.manual_seed(SEED)
    splits = read_feature_rows()

    for split in ("train", "val"):
        labels = {row["label"] for row in splits[split]}
        if labels != {"drone", "no_drone"}:
            raise ValueError(f"Для {split} нужны окна обоих классов.")

    train_loader = DataLoader(MelFeatures(splits["train"]), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(MelFeatures(splits["val"]), batch_size=BATCH_SIZE)

    model = DroneCNN2D()
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_loss = float("inf")
    print(f"Эпох: {EPOCHS}.", flush=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, "cpu", optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, "cpu")
        print(f"Эпоха {epoch:02} | train loss={train_loss:.4f} | val loss={val_loss:.4f}",
              flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            checkpoint = {
                "model_state": {
                    name: tensor.cpu() for name, tensor in model.state_dict().items()
                },
                "epoch": epoch,
                "val_loss": val_loss,
            }
            with TemporaryDirectory(dir=CHECKPOINT.parent) as directory:
                path = Path(directory) / CHECKPOINT.name
                torch.save(checkpoint, path)
                path.replace(CHECKPOINT)

    print(f"Лучшая эпоха: {best_epoch}. Val loss: {best_loss:.4f}")
    print(f"Веса: {CHECKPOINT}")


if __name__ == "__main__":
    main()
