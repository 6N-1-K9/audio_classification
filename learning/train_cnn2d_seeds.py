"""Серия обучений 2D CNN (Log-Mel) с разными seed — зеркало train_cnn1d_seeds.

Гиперпараметры как у бейзлайна и 1D серии: Adam lr=1e-3, batch 32, 12 эпох,
CPU. Меняется только seed, сплит фиксирован.

Каждый прогон пишет в 2d_cnn/seed<seed>/: model.pt и train_log.csv.

Запуск: train_cnn2d_seeds.py [seed ...]
"""

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset2d import MelFeatures, read_feature_rows
from model2d import DroneCNN2D
from train_cnn1d import run_epoch
from train_cnn1d_seeds import BATCH_SIZE, EPOCHS, LEARNING_RATE


HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "2d_cnn"
SEEDS = (42, 7, 123, 2024, 31337)


def train_one(seed, splits):
    out = OUTDIR / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "model.pt"

    torch.manual_seed(seed)
    train_loader = DataLoader(MelFeatures(splits["train"]), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(MelFeatures(splits["val"]), batch_size=BATCH_SIZE)
    model = DroneCNN2D()
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_loss = float("inf")
    log_rows = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, "cpu", optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, "cpu")
        log_rows.append([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])
        print(f"[seed {seed}] эпоха {epoch:02} | train={train_loss:.4f} | val={val_loss:.4f}",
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
                "seed": seed,
            }
            with TemporaryDirectory(dir=out) as directory:
                path = Path(directory) / checkpoint_path.name
                torch.save(checkpoint, path)
                path.replace(checkpoint_path)

    with (out / "train_log.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        writer.writerows(log_rows)

    return seed, best_epoch, best_loss


def main():
    seeds = [int(arg) for arg in sys.argv[1:]] or list(SEEDS)
    splits = read_feature_rows()
    results = []

    for seed in seeds:
        if (OUTDIR / f"seed{seed}" / "model.pt").exists():
            print(f"[seed {seed}] уже обучен, пропускаю", flush=True)
            continue
        results.append(train_one(seed, splits))

    for seed, best_epoch, best_loss in results:
        print(f"[seed {seed}] лучшая эпоха {best_epoch}, val_loss {best_loss:.4f}")


if __name__ == "__main__":
    main()
