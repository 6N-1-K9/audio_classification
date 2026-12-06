"""Обучение рабочей тройки по рецептам (протокол v2 без экспериментальных вилок).

Порт тренировального цикла learning/v3/engine.py (движок 3.1): арифметика
проходов, порядок батчей, выбор эпохи и порога — без изменений, чтобы один и
тот же seed в той же среде воспроизводил прогоны этапа пп.10–11 бит-в-бит
(проверяет smoke.py). Отличия от v3 — только состав: здесь нет фолдов
кросс-валидации, случайных меток, расписаний lr, весов классов, сглаживания
меток, ранней остановки и режима сверки с v2 — все эти ветки были
экспериментальными и остались в замороженном архиве; конфигурация с их
недефолтным значением отклоняется (configs.assert_trainable_config).

Что фиксировано протоколом v2 (решение пользователя от 04.12.2026): данные
датасета v2, баланс 1:1 «отбросить позитивы» (состав отброса seed 42), Adam
lr=1e-3, batch 32, 12 эпох, BCEWithLogitsLoss, лучшая эпоха по val_loss, порог —
аргмакс F1 на val по сетке 0,05. Градиент — от среднего loss по батчу;
логируемый loss — среднее двух классовых средних.

Запуск из корня проекта:
    .venv-gpu/bin/python detector/train.py --recipe crnn [--seeds 101 211] [--device cuda]
"""

import argparse
import csv
import json
import os
import platform
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

import configs
import data
import features
import metrics
from models import build_model, cost


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
EVAL_BATCH = 512
# Версия оценки этого кода: арифметика повторяет v3.1 (порт без изменений, что и
# доказывает smoke.py), но файлы другие — сводки разных кодов не смешивать.
ENGINE_VERSION = "det-1.0"


def log_print(*parts):
    """Журнальная строка со сбросом буфера: лог должен быть виден сразу."""
    print(*parts, flush=True)


def set_determinism(device):
    """Режим воспроизводимости на CUDA: без автоподбора ядер и без TF32.

    Это часть среды протокола (AGENTS.md, раздел 3): с TF32 конволюции считают
    в пониженной точности и вероятности расходятся с обучением на 1e-4 —
    инференс обязан видеть те же числа, что оценка, поэтому флаги ставит любой
    запуск модели, а не только обучение. На CPU вызов безвреден.
    """
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False


def run_pass(model, inputs, indices, batch_size, optimizer=None, generator=None,
             collect=False, probe=False):
    """Один проход по набору: обучение (задан optimizer) или оценка.

    Возвращает loss — среднее двух классовых средних (как логировал v2),
    логиты всех окон в порядке индексов (если collect) и точность прохода.
    probe=True — проход по пробнику (индексы — строки пробника).
    """
    training = optimizer is not None
    model.train(training)
    labels = inputs.y_probe if probe else inputs.y
    source = inputs.X_probe if probe else inputs.X
    indices = inputs.index_tensor(indices)
    total = len(indices)
    order = torch.randperm(total, generator=generator) if training else torch.arange(total)
    order = order.to(inputs.device)

    drone_loss = background_loss = 0.0
    drone_count = background_count = 0
    correct = 0
    collected = []
    with torch.set_grad_enabled(training):
        for start in range(0, total, batch_size):
            idx = indices[order[start:start + batch_size]]
            batch = source[idx]
            if inputs.transform is not None:
                batch = inputs.transform(batch)
            logits = model(batch)
            target = labels[idx]

            if training:
                losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                loss = losses.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")

            # Накапливаем ошибку отдельно для каждого класса.
            drone = target == 1
            batch_drone_count = int(drone.sum())
            drone_count += batch_drone_count
            background_count += target.numel() - batch_drone_count
            drone_loss += float(losses[drone].detach().sum())
            background_loss += float(losses[~drone].detach().sum())
            correct += int(((logits.detach() >= 0) == drone).sum())
            if collect:
                collected.append(logits.detach().float().cpu())

    # Классовое среднее имеет смысл, только если класс в проходе был: батч оценки
    # может целиком состоять из дронов (манифест начинается val-окнами дрона).
    def class_mean(total, count):
        return total / count if count else float("nan")

    return (class_mean(drone_loss, drone_count) + class_mean(background_loss, background_count)) / 2, \
        (torch.cat(collected).numpy() if collect else None), correct / total


def probabilities_of(logits):
    """Вероятности «дрон» из логитов: float32 → float64, как в оценке v2."""
    return torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float64)


def make_optimizer(model, tcfg):
    if tcfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    raise ValueError(f"Оптимизатор не поддерживается кодом исполнения: {tcfg['optimizer']}")


def fit(model, inputs, roles, seed, config, log=log_print):
    """Обучение одного seed; возвращает лучшую и последние веса и историю эпох.

    Порядок батчей — отдельный генератор от seed (seed + 1_000_003, как в v3):
    при одном seed все модели идут по одним батчам, а глобальный генератор torch
    тратится только на инициализацию весов и dropout.
    """
    tcfg = config["train"]
    train, select = roles["train"], roles["select"]
    generator = torch.Generator().manual_seed(seed + 1_000_003)

    optimizer = make_optimizer(model, tcfg)

    best = {"epoch": None, "value": None, "state": None}
    history = []
    for epoch in range(1, tcfg["epochs"] + 1):
        train_loss, _, train_accuracy = run_pass(
            model, inputs, train, tcfg["batch_size"], optimizer=optimizer,
            generator=generator)
        select_loss, select_logits, _ = run_pass(
            model, inputs, select, tcfg["batch_size"], collect=True)
        select_auc = metrics.roc_auc(inputs.targets(select), probabilities_of(select_logits))

        value = select_loss
        if best["value"] is None or value < best["value"] - tcfg["min_delta"]:
            best = {"epoch": epoch, "value": value,
                    "state": {name: tensor.detach().clone()
                              for name, tensor in model.state_dict().items()}}
        history.append([epoch, f"{train_loss:.6f}", f"{select_loss:.6f}", f"{select_auc:.6f}",
                        f"{train_accuracy:.6f}", f"{optimizer.param_groups[0]['lr']:.6g}"])
        log(f"[seed {seed}] эпоха {epoch:02} | train={train_loss:.4f} | select={select_loss:.4f} | "
            f"auc={select_auc:.4f}")
    last_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    return best, last_state, history


def collect_logits(model, inputs, indices, probe=False):
    """Логиты для индексов (манифеста датасета или пробника) — батчами, без обучения."""
    if len(indices) == 0:
        return np.zeros(0, dtype=np.float32)
    return run_pass(model, inputs, indices, EVAL_BATCH, collect=True, probe=probe)[1]


def fit_details(logits, targets):
    """Ошибка и точность на train — пригодность данных к запоминанию."""
    drone = targets == 1
    per_window = F.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(targets.astype(np.float32)), reduction="none")
    return {
        "loss": float((per_window[torch.from_numpy(drone)].mean()
                       + per_window[torch.from_numpy(~drone)].mean()) / 2),
        "accuracy": float(((logits >= 0) == drone).mean()),
        "drone_recall": float((logits[drone] >= 0).mean()),
        "background_recall": float((logits[~drone] < 0).mean()),
        "mean_probability_drone": float(probabilities_of(logits[drone]).mean()),
        "mean_probability_no_drone": float(probabilities_of(logits[~drone]).mean()),
    }


def set_details(store, rows, probabilities, threshold):
    """Метрики набора окон при пороге + разрезы по событию, микрофону и категории фона."""
    info = metrics.set_metrics(rows, probabilities, threshold)
    info["event_recall"] = metrics.group_recall(rows, probabilities, threshold, data.event_of)
    info["mic_recall"] = metrics.group_recall(rows, probabilities, threshold, lambda row: row["mic"])
    alarms, totals = {}, {}
    for row, probability in zip(rows, probabilities):
        if row["label"] != "no_drone":
            continue
        totals[row["category"]] = totals.get(row["category"], 0) + 1
        alarms[row["category"]] = alarms.get(row["category"], 0) + (probability >= threshold)
    info["category_alarm_share"] = {name: alarms[name] / totals[name] for name in sorted(totals)}
    return info


def probe_details(store, indices, probabilities, threshold, drone_probabilities):
    """Пробник: окна Salford без дрона. Доля тревог и AUC «дрон против фона той же записи».

    AUC близок к 0,5 — модель не отличает окна без дрона от окон с дроном той же
    записи, то есть опирается на характер записи, а не на звук дрона. Это и есть
    «честная» метрика этапа пп.10–11.
    """
    return {
        "windows": len(indices),
        "alarm_share": float((probabilities >= threshold).mean()),
        "mean_probability": float(probabilities.mean()),
        "roc_auc_vs_drone": metrics.roc_auc(
            np.concatenate([np.ones(len(drone_probabilities)), np.zeros(len(probabilities))]),
            np.concatenate([drone_probabilities, probabilities])),
    }


def run_one(name, config, store, roles, seed, log=log_print, prepared=None):
    """Обучение и оценка одного seed; возвращает содержимое каталога прогона."""
    configs.assert_trainable_config(config)
    started = time.time()
    set_determinism(config["device"])

    # Инициализация весов идёт от CPU-генератора при любом устройстве: один seed
    # на cpu и на cuda стартует с одних и тех же весов. Между manual_seed и
    # обучением ничего, тратящего глобальный генератор torch, быть не должно —
    # иначе инициализация и dropout разойдутся с прогоном этапа пп.10–11.
    torch.manual_seed(seed)
    model, input_kind = build_model(config["model"], config["model_params"])
    inputs = features.Inputs(config, config["device"], store=store,
                             train_indices=roles["train"], features=prepared)
    model = model.to(inputs.device)
    best, last_state, history = fit(model, inputs, roles, seed, config, log)
    rows = store.rows

    # Лучшие веса: все окна манифеста и пробник одним проходом.
    model.load_state_dict(best["state"])
    logits = collect_logits(model, inputs, np.arange(len(rows)))
    probabilities = probabilities_of(logits)
    train_fit = fit_details(logits[roles["train"]], inputs.targets(roles["train"]))
    model_cost = cost(model, input_kind, inputs.mel_shape)
    probe_probabilities = {
        split: probabilities_of(collect_logits(model, inputs, roles[f"probe_{split}"], probe=True))
        for split in data.SPLITS
    }

    # Последние веса: успела ли модель запомнить train к концу бюджета.
    model.load_state_dict(last_state)
    train_fit_final = fit_details(collect_logits(model, inputs, roles["train"]),
                                  inputs.targets(roles["train"]))

    select_targets = inputs.targets(roles["select"])
    select_probs = probabilities[roles["select"]]
    threshold = metrics.best_f1_threshold(select_targets, select_probs)

    train_labels = inputs.targets(roles["train"])
    summary = {
        "name": name,
        "engine_version": ENGINE_VERSION,
        "seed": seed,
        "config_hash": configs.config_hash(config),
        "model": config["model"],
        "threshold": threshold,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "seconds": time.time() - started,
        "train_fit": train_fit,
        "train_fit_final": train_fit_final,
        "model_cost": model_cost,
        "select": {
            "windows": len(select_probs),
            "drone_windows": int(select_targets.sum()),
            "f1": metrics.confusion(select_targets, select_probs, threshold)[6],
            "roc_auc": metrics.roc_auc(select_targets, select_probs),
        },
        "data": {
            "train": {"drone": int((train_labels == 1).sum()),
                      "no_drone": int((train_labels == 0).sum())},
            "events": sorted({data.event_of(rows[index]) for index in roles["train"]
                              if rows[index]["label"] == "drone"}),
            "balance": config["data"]["balance"],
            "labels": config["data"]["labels"],
            "fold": config["data"]["fold"],
        },
    }
    for role in ("val", "test", "val_full", "test_full"):
        indices = roles[role]
        summary[role] = set_details(
            store, [rows[index] for index in indices], probabilities[indices], threshold)
    summary["fold"] = None

    # Пробник каждого сплита сравниваем с дронами того же сплита (все микрофоны).
    split_of = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    probe_probabilities_all = np.zeros(len(store.probe_rows))
    summary["probe"] = {}
    for split in data.SPLITS:
        probe_probabilities_all[roles[f"probe_{split}"]] = probe_probabilities[split]
        summary["probe"][split] = probe_details(
            store, roles[f"probe_{split}"], probe_probabilities[split], threshold,
            probabilities[(split_of == split) & is_drone])

    protocol = {
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": config["device"],
            "gpu": torch.cuda.get_device_name(0) if config["device"].startswith("cuda") else None,
        },
    }

    # Статистики нормировки лежат в чекпойнте: инференс без датасета.
    checkpoint = {"model_state": best["state"], "epoch": best["epoch"], "seed": seed,
                  "threshold": threshold, "config_hash": configs.config_hash(config),
                  "scaling": inputs.scaling}

    masks = {role: np.isin(np.arange(len(rows)), roles[role])
             for role in ("train", "select")}
    del inputs
    if config["device"].startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "summary": summary,
        "protocol": protocol,
        "history": history,
        "scores": {
            "p": probabilities.astype(np.float32),
            "probe_p": probe_probabilities_all.astype(np.float32),
            "train_mask": masks["train"],
            "select_mask": masks["select"],
            "fold_mask": np.zeros(len(rows), dtype=bool),
        },
        "checkpoint": checkpoint,
    }


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _clean_stale(out_dir):
    """Затёртые каталоги временной записи: процесс-владелец уже не работает."""
    for path in out_dir.glob(".tmp-*"):
        pid = path.name.rsplit("-", 1)[-1]
        if pid.isdigit() and not _alive(int(pid)):
            shutil.rmtree(path, ignore_errors=True)


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_run(seed_dir, result):
    """Каталог прогона появляется целиком или не появляется вовсе (атомарно)."""
    seed_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=seed_dir.parent,
                            prefix=f".tmp-{seed_dir.name}-{os.getpid()}-") as temporary:
        stage = Path(temporary)
        _write_json(stage / "summary.json", result["summary"])
        _write_json(stage / "protocol.json", result["protocol"])
        with (stage / "train_log.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["epoch", "train_loss", "select_loss", "select_auc",
                             "train_accuracy", "lr"])
            writer.writerows(result["history"])
        np.savez_compressed(stage / "scores.npz", **result["scores"])
        torch.save(result["checkpoint"], stage / "model.pt")
        if seed_dir.exists():
            shutil.rmtree(seed_dir)
        stage.rename(seed_dir)


def _compatible(saved, newer, defaults):
    """Конфигурация, записанная раньше, и та же серия, собранная сейчас, — один эксперимент?

    Совпадать должны все общие ключи. Ключи, которых в старой конфигурации нет,
    допускаются только со значениями по умолчанию: так умолчание, добавленное в
    код позже, не заставляет пересчитывать серии, а нестандартное значение под
    старым именем всё равно ловится.
    """
    if isinstance(saved, dict) and isinstance(newer, dict):
        if not defaults:            # свободный словарь (model_params) — сравниваем целиком
            return saved == newer
        for key, value in saved.items():
            if key not in newer or not _compatible(value, newer[key], defaults.get(key)):
                return False
        return all(newer[key] == defaults[key] for key in newer if key not in saved)
    return saved == newer


def run_series(name, config, store, seeds=None, out_root=None, log=log_print, device=None):
    """Серия: все seed одной конфигурации. Готовые seed пропускаются.

    Каталог серии привязан к отпечатку конфигурации: повторный запуск с теми же
    параметрами доделывает недостающее, с другими — ошибка (нужно новое имя).
    seeds выбирает подмножество и в конфигурацию не пишется (как в v3): серию
    можно досыпать по seed без смены отпечатка.
    """
    config = configs.merge_config(config)
    if device is not None:
        config["device"] = device
    roles = data.role_indices(store)
    # Признаки — один раз на серию, до первого тензора на CUDA (fork пула безопасен).
    prepared = features.prepare_features(store, config)

    out_dir = Path(out_root) / name if out_root is not None else RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "series.json"
    digest = configs.config_hash(config)
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if not _compatible(saved["config"], config, configs.DEFAULTS):
            raise ValueError(
                f"Каталог {out_dir.name} уже занят серией с другой конфигурацией "
                f"({saved['config_hash']} ≠ {digest}) — дайте серии другое имя."
            )
        # Умолчания, появившиеся в код позже, дописываем в маркер серии.
        if saved["config_hash"] != digest:
            _write_json(marker, {"name": name, "config": config, "config_hash": digest})
    else:
        _write_json(marker, {"name": name, "config": config, "config_hash": digest})
    _clean_stale(out_dir)

    finished = []
    for seed in (config["seeds"] if seeds is None else seeds):
        seed_dir = out_dir / f"seed{seed}"
        if (seed_dir / "summary.json").exists():
            log(f"[{name} seed {seed}] уже посчитан, пропускаю")
            finished.append(json.loads((seed_dir / "summary.json").read_text(encoding="utf-8")))
            continue
        result = run_one(name, config, store, roles, seed, log, prepared=prepared)
        write_run(seed_dir, result)
        summary = result["summary"]
        val = f"{summary['val']['f1']:.3f}" if summary["val"] else "—"
        test = f"{summary['test']['f1']:.3f}" if summary["test"] else "—"
        probe_val = summary["probe"]["val"]["roc_auc_vs_drone"]
        log(f"[{name} seed {seed}] готово: эпоха {summary['best_epoch']}, "
            f"порог {summary['threshold']:.2f}, F1 val/test = {val}/{test}, "
            f"честный AUC val = {probe_val:.3f}, {summary['seconds']:.0f} с")
        finished.append(summary)
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True, choices=sorted(configs.RECIPES),
                        help="рецепт рабочей тройки (configs.py)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="seed прогонов (по умолчанию — 10 свежих из рецепта)")
    parser.add_argument("--device", default=None, help="cpu или cuda (по умолчанию — из рецепта)")
    parser.add_argument("--name", default=None,
                        help="имя серии (по умолчанию — рецепт; другое имя — для вариантов)")
    parser.add_argument("--out", type=Path, default=None,
                        help="корень результатов (по умолчанию detector/runs)")
    args = parser.parse_args()

    config = configs.RECIPES[args.recipe]
    name = args.name or args.recipe
    store = data.Store()
    run_series(name, config, store, seeds=args.seeds, out_root=args.out,
               device=args.device)


if __name__ == "__main__":
    main()
