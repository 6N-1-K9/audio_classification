"""Серия обучений выбранной архитектуры на датасете v2.

Один тренировочный цикл на все три архитектуры — вместо трёх копипастных
скриптов итерации 1 (решение о новой структуре кода, 04.12.2026). Протокол:
Adam lr=1e-3, batch 32, 12 эпох по умолчанию, BCEWithLogitsLoss; градиент от
среднего по батчу, логируемый loss — среднее двух классовых средних; веса
лучшей эпохи по val_loss сохраняются атомарно. Меняется только seed
(инициализация весов и порядок перемешивания), данные фиксированы.

Баланс 1:1 всех сплитов (решение пользователя) применяется по умолчанию,
список отброшенных окон фиксирован — data.positive_drop_paths.

Запуск: train.py --arch {1d_cnn,2d_cnn,rnn} [seed ...]
        [--epochs 12] [--no-balance] [--tag СУФФИКС]
Результаты: v2/runs/<арх>[_tag]/seed<seed>/: model.pt, train_log.csv, protocol.json
"""

import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

import data
import features
from models import DroneCNN1D, DroneCNN2D, DroneCRNN


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ARCHS = {"1d_cnn": DroneCNN1D, "2d_cnn": DroneCNN2D, "rnn": DroneCRNN}
RAW_ARCHS = {"1d_cnn"}   # ест сырые волны, остальные — Log-Mel карты
BATCH_SIZE = 32
LEARNING_RATE = 0.001
DEFAULT_EPOCHS = 12
SEEDS = (42, 7, 123, 2024, 31337)


def run_epoch(model, loader, loss_fn, device="cpu", optimizer=None):
    """Проход по загрузчику; loss — среднее двух классовых средних."""
    training = optimizer is not None
    model.train(training)
    drone_loss = background_loss = 0.0
    drone_count = background_count = 0

    # Градиенты считаем только при обучении.
    with torch.set_grad_enabled(training):
        for inputs, target in loader:
            inputs = inputs.to(device)
            target = target.to(device)
            logits = model(inputs)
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


def rows_for_arch(arch):
    """Строки окон архитектуры: манифест для сырой волны, индекс признаков для Log-Mel.

    Второе значение — имя столбца с путём окна: он нужен балансировке,
    которая должна отсеять одни и те же окна в обоих источниках строк.
    """
    if arch in RAW_ARCHS:
        return data.load_splits(), "path"
    return features.load_feature_rows(), "window_path"


def balanced_rows(arch, enable_balance):
    """Строки сплитов с применённым (или нет) балансом 1:1 + описание для протокола."""
    rows_by_split, path_key = rows_for_arch(arch)

    if not enable_balance:
        balance_info = {
            "enabled": False,
            "windows": {
                split: dict(data.class_counts(rows_by_split[split])) for split in data.SPLITS
            },
        }
        return rows_by_split, path_key, balance_info

    # Список выброшенных окон всегда считается по манифесту, чтобы сырые окна
    # и mel-признаки отсеялись согласованно.
    dropped = data.positive_drop_paths(data.load_splits())
    filtered = {
        split: data.filter_dropped(rows_by_split[split], dropped[split], path_key)
        for split in data.SPLITS
    }
    balance_info = {
        "enabled": True,
        "method": "drop_positives",
        "seed": data.BALANCE_SEED,
        "windows": {
            split: {
                "before": dict(data.class_counts(rows_by_split[split])),
                "after": dict(data.class_counts(filtered[split])),
            }
            for split in data.SPLITS
        },
    }
    return filtered, path_key, balance_info


def dataset_for_arch(arch, rows):
    """Датасет-обёртка строк: сырые волны или готовые Log-Mel карты."""
    if arch in RAW_ARCHS:
        return data.AudioWindows(rows)
    return features.MelFeatures(rows)


def train_one(arch, model_class, splits, seed, epochs, out_dir, balance_info):
    """Обучение одного seed; возвращает (seed, лучшая эпоха, лучший val_loss)."""
    out = out_dir / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "model.pt"

    torch.manual_seed(seed)
    train_loader = DataLoader(
        dataset_for_arch(arch, splits["train"]), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(dataset_for_arch(arch, splits["val"]), batch_size=BATCH_SIZE)
    model = model_class()
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_loss = float("inf")
    best_epoch = None
    log_rows = []

    for epoch in range(1, epochs + 1):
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
            # Заменяем файл весов после полной записи — атомарно.
            with TemporaryDirectory(dir=out) as directory:
                path = Path(directory) / checkpoint_path.name
                torch.save(checkpoint, path)
                path.replace(checkpoint_path)

    with (out / "train_log.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        writer.writerows(log_rows)

    # Протокол прогона пишем рядом с результатами: конфигурация, баланс, среда.
    protocol = {
        "arch": arch,
        "seed": seed,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "loss": "BCEWithLogitsLoss",
        "balance": balance_info,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    with (out / "protocol.json").open("w", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2)

    return seed, best_epoch, best_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=ARCHS, help="архитектура")
    parser.add_argument("seeds", nargs="*", type=int, default=list(SEEDS),
                        help="seed прогонов (по умолчанию вся серия)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--no-balance", action="store_true",
                        help="отключить баланс 1:1 (для сравнения протоколов)")
    parser.add_argument("--tag", default="",
                        help="суффикс каталога результатов, например e24 для 24 эпох")
    args = parser.parse_args()

    seeds = args.seeds or list(SEEDS)
    out_dir = RUNS / (args.arch + (f"_{args.tag}" if args.tag else ""))
    splits, _, balance_info = balanced_rows(args.arch, not args.no_balance)
    print(f"Архитектура {args.arch}, эпох {args.epochs}, каталог {out_dir.relative_to(HERE)}")
    for split in data.SPLITS:
        counts = data.class_counts(splits[split])
        print(f"  {split}: drone={counts['drone']}, no_drone={counts['no_drone']}", flush=True)

    results = []
    for seed in seeds:
        seed_dir = out_dir / f"seed{seed}"
        if (seed_dir / "model.pt").exists():
            if not (seed_dir / "train_log.csv").exists():
                # Прерванный прогон выглядит готовым только по model.pt —
                # ловим это здесь, а не молча пропускаем битый seed.
                raise SystemExit(
                    f"У seed{seed} есть model.pt без train_log.csv — прогон оборван. "
                    f"Удалите {seed_dir} и запустите снова."
                )
            print(f"[seed {seed}] уже обучен, пропускаю", flush=True)
            continue
        results.append(train_one(args.arch, ARCHS[args.arch], splits, seed,
                                 args.epochs, out_dir, balance_info))

    for seed, best_epoch, best_loss in results:
        print(f"[seed {seed}] лучшая эпоха {best_epoch}, val_loss {best_loss:.4f}")


if __name__ == "__main__":
    main()
