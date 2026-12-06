"""Оценка готовых весов на датасете v2 и пробнике: протокол + честная метрика.

Пересчитывает по чекпойнту то же, что считалось сразу после обучения (train.py):
вероятности всех окон манифеста и пробника, протокольные метрики val/test
(F1, ROC-AUC, вспышки/час, разрезы) и честную метрику «дрон против пробника».
Конфигурация берётся из protocol.json рядом с чекпойнтом — у прогонов этапа
пп.10–11 (learning/most_effective) и у новых прогонов detector/runs он есть;
чекпойнт без protocol.json не принимается: угадывать вход препроцессинга нельзя.

Контроль честности переноса: порог, пересчитанный на val, обязан совпасть с
порогом из чекпойнта, а статистики нормировки — со статистиками train. Расхождение
означает, что препроцессинг или данные ушли от обучавшего кода, — это ошибка
проверки, а не повод тихо пересчитать метрики с другим порогом. На другом
устройстве (cpu против cuda) те же веса могут дать другие последние биты —
оценивайте на устройстве обучения.

Запуск из корня проекта:
    .venv-gpu/bin/python detector/evaluate.py --checkpoint learning/most_effective/crnn/seed101 --out <каталог>
"""

import argparse
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import configs
import data
import features
import metrics
import train
from models import build_model, cost


def load_checkpoint(path):
    """Чекпойнт и его конфигурация: путь — model.pt или каталог прогона.

    Возвращает (checkpoint, config, seed_dir). protocol.json ищется рядом с
    model.pt — это единственный источник конфигурации инференса.
    """
    path = Path(path)
    model_path = path / "model.pt" if path.is_dir() else path
    if not model_path.name == "model.pt" or not model_path.exists():
        raise ValueError(f"Не найден чекпойнт: {model_path}")
    seed_dir = model_path.parent
    protocol_path = seed_dir / "protocol.json"
    if not protocol_path.exists():
        raise ValueError(
            f"Рядом с {model_path.name} нет protocol.json — конфигурацию входа "
            f"угадывать нельзя; прогон без протокола не поддерживается"
        )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    config = configs.merge_config(protocol["config"])
    configs.assert_inferenceable_config(config)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    expected = {"model_state", "epoch", "seed", "threshold", "config_hash"}
    missing = [key for key in expected if key not in checkpoint]
    if missing:
        raise ValueError(f"В чекпойнте {model_path} нет полей: {missing}")
    return checkpoint, config, seed_dir


def evaluate_run(checkpoint_path, out_dir, device=None, log=train.log_print):
    """Оценка одного чекпойнта; пишет summary.json и scores.npz в out_dir."""
    checkpoint, config, seed_dir = load_checkpoint(checkpoint_path)
    if device is not None:
        config["device"] = device
    train.set_determinism(config["device"])
    started = time.time()

    store = data.Store()
    roles = data.role_indices(store)
    prepared = features.prepare_features(store, config)
    inputs = features.Inputs(config, config["device"], store=store,
                             train_indices=roles["train"],
                             scaling=checkpoint.get("scaling"), features=prepared)

    # Статистики нормировки из чекпойнта обязаны совпадать со статистиками train:
    # иначе инференс «без датасета» разошёлся бы с оценкой на датасете.
    if inputs.scaling is not None:
        params = features.mel_params(config["input"]["mel"])
        mel = prepared[0] if prepared is not None else features.mel_matrix(store.windows, params)
        mean, std = features.scaling_stats(mel[roles["train"]], config["input"]["mel"]["scale"])
        if not (np.array_equal(inputs.scaling[0], mean) and np.array_equal(inputs.scaling[1], std)):
            raise ValueError(
                "Статистики нормировки в чекпойнте не совпадают со статистиками train — "
                "веса обучались на других данных или другом препроцессинге"
            )

    model, input_kind = build_model(config["model"], config["model_params"])
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(inputs.device)
    model.eval()

    rows = store.rows
    logits = train.collect_logits(model, inputs, np.arange(len(rows)))
    probabilities = train.probabilities_of(logits)
    probe_probabilities_all = np.zeros(len(store.probe_rows))
    for split in data.SPLITS:
        probe_probabilities_all[roles[f"probe_{split}"]] = train.probabilities_of(
            train.collect_logits(model, inputs, roles[f"probe_{split}"], probe=True))

    # Порог чекпойнта против пересчёта: расхождение — признак ушедшего препроцессинга.
    select_targets = inputs.targets(roles["select"])
    threshold = metrics.best_f1_threshold(select_targets, probabilities[roles["select"]])
    if threshold != checkpoint["threshold"]:
        raise ValueError(
            f"Порог не воспроизвёлся: чекпойнт {checkpoint['threshold']}, пересчёт {threshold}. "
            f"Вероятная причина — другое устройство или изменившиеся данные/препроцессинг."
        )

    train_fit = train.fit_details(logits[roles["train"]], inputs.targets(roles["train"]))
    summary = {
        "name": f"{seed_dir.parent.name}/{seed_dir.name}",
        "engine_version": train.ENGINE_VERSION,
        "seed": checkpoint["seed"],
        "config_hash": configs.config_hash(config),
        "model": config["model"],
        "threshold": threshold,
        "best_epoch": checkpoint["epoch"],
        "epochs_run": None,
        "seconds": time.time() - started,
        "train_fit": train_fit,
        "train_fit_final": None,
        "model_cost": cost(model, input_kind, inputs.mel_shape),
        "select": {
            "windows": len(probabilities[roles["select"]]),
            "drone_windows": int(select_targets.sum()),
            "f1": metrics.confusion(select_targets, probabilities[roles["select"]], threshold)[6],
            "roc_auc": metrics.roc_auc(select_targets, probabilities[roles["select"]]),
        },
        "data": {
            "train": {"drone": int((inputs.targets(roles["train"]) == 1).sum()),
                      "no_drone": int((inputs.targets(roles["train"]) == 0).sum())},
            "events": sorted({data.event_of(rows[index]) for index in roles["train"]
                              if rows[index]["label"] == "drone"}),
            "balance": config["data"]["balance"],
            "labels": config["data"]["labels"],
            "fold": config["data"]["fold"],
        },
    }
    for role in ("val", "test", "val_full", "test_full"):
        indices = roles[role]
        summary[role] = train.set_details(
            store, [rows[index] for index in indices], probabilities[indices], threshold)
    summary["fold"] = None

    split_of = np.array([row["split"] for row in rows])
    is_drone = np.array([row["label"] == "drone" for row in rows])
    summary["probe"] = {}
    for split in data.SPLITS:
        summary["probe"][split] = train.probe_details(
            store, roles[f"probe_{split}"], probe_probabilities_all[roles[f"probe_{split}"]],
            threshold, probabilities[(split_of == split) & is_drone])

    out_dir = Path(out_dir)
    with TemporaryDirectory(dir=out_dir.parent, prefix=f".tmp-{out_dir.name}-") as temporary:
        stage = Path(temporary)
        train._write_json(stage / "summary.json", summary)
        np.savez_compressed(
            stage / "scores.npz",
            p=probabilities.astype(np.float32),
            probe_p=probe_probabilities_all.astype(np.float32),
            train_mask=np.isin(np.arange(len(rows)), roles["train"]),
            select_mask=np.isin(np.arange(len(rows)), roles["select"]),
            fold_mask=np.zeros(len(rows), dtype=bool),
        )
        if out_dir.exists():
            shutil.rmtree(out_dir)
        stage.rename(out_dir)

    log(f"[{summary['name']}] переоценка готова: порог {threshold:.2f} воспроизведён, "
        f"F1 val/test = {summary['val']['f1']:.3f}/{summary['test']['f1']:.3f}, "
        f"честный AUC val/test = {summary['probe']['val']['roc_auc_vs_drone']:.3f}/"
        f"{summary['probe']['test']['roc_auc_vs_drone']:.3f}, {summary['seconds']:.0f} с")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="model.pt или каталог прогона (рядом нужен protocol.json)")
    parser.add_argument("--out", type=Path, required=True,
                        help="каталог результата (summary.json + scores.npz)")
    parser.add_argument("--device", default=None,
                        help="cpu или cuda (по умолчанию — из protocol.json)")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    evaluate_run(args.checkpoint, args.out, device=args.device)


if __name__ == "__main__":
    main()
