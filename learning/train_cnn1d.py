from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import AudioWindows, read_splits
from model import DroneCNN1D


CHECKPOINT = Path(__file__).resolve().with_name("cnn1d_baseline.pt")
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.001
SEED = 42


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    drone_loss = background_loss = 0.0
    drone_count = background_count = 0

    # Градиенты считаем только при обучении.
    with torch.set_grad_enabled(training):
        for audio, target in loader:
            audio = audio.to(device)
            target = target.to(device)
            logits = model(audio)
            losses = loss_fn(logits, target)

            if training:
                optimizer.zero_grad()
                losses.mean().backward()
                optimizer.step()

            # Накапливаем ошибку отдельно для каждого класса.
            drone = target == 1
            batch_drone_count = drone.sum().item()
            drone_count += batch_drone_count
            background_count += target.numel() - batch_drone_count
            drone_loss += losses[drone].detach().sum().item()
            background_loss += losses[~drone].detach().sum().item()

    return (drone_loss / drone_count + background_loss / background_count) / 2


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = read_splits()

    for split in ("train", "val"):
        if {row["label"] for row in splits[split]} != {"drone", "no_drone"}:
            raise ValueError(f"Для {split} нужны окна обоих классов.")

    train_loader = DataLoader(
        AudioWindows(splits["train"]), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        AudioWindows(splits["val"]), batch_size=BATCH_SIZE
    )

    model = DroneCNN1D().to(device)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_loss = float("inf")
    best_epoch = None
    print(f"Устройство: {device}. Эпох: {EPOCHS}.", flush=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)
        print(
            f"Эпоха {epoch:02} | train loss={train_loss:.4f} | val loss={val_loss:.4f}",
            flush=True,
        )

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

            # Заменяем файл весов после полной записи чекпойнта.
            with TemporaryDirectory(dir=CHECKPOINT.parent) as directory:
                path = Path(directory) / CHECKPOINT.name
                torch.save(checkpoint, path)
                path.replace(CHECKPOINT)

    if best_epoch is None:
        raise RuntimeError("Не удалось выбрать эпоху. Проверь значения loss.")

    print(f"Лучшая эпоха: {best_epoch}. Val loss: {best_loss:.4f}")
    print(f"Веса: {CHECKPOINT}")


if __name__ == "__main__":
    main()
