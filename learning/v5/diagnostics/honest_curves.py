"""Кривые обучения «честной» задачи: дрон против его отсутствия внутри записей Salford.

Диагностика этапа v5 (критерии D1–D3 из learning/v3/README.md): что даст больше
данных и каких. В обучении позитивы — окна с дроном, негативы — окна без дрона тех
же записей (пробник); проверка — событие, которого модель не видела. Меняется
только состав обучения:
* число событий-позитивов (разнообразие полётов): 2, 4, 8 и все, по два жребия;
* число микрофонов на событие (количество записей тех же полётов): 1, 3 и 9;
* доля негативов того же тракта: 25, 50 и 100 %;
* нижняя граница полос Log-Mel: 0, 150 и 300 Гц.

Фолды кривых — три события серии Ed_3p_10_F15_N_W_dw (val): это единственная
серия train+val, где окна без дрона есть у каждого события. Фолды «итог» — три
события test-серии Ed_Yn_10_F15_Y_W_dw: обучение на всём train+val, проверка на
серии и условиях записи (флаг Y), которых модель не видела.

Это диагностический прогон, а не протокол: манифест и сплит датасета не меняются,
события test используются только для отчёта. Обучение — как в diagnostics
/within_salford.py: Adam 1e-3, батч 32, loss с равным весом классов, лучшая эпоха
по loss на внутренней проверке (20 % записей обучения); если записей меньше пяти,
проверки нет и берётся последняя эпоха. Число эпох — 12, но не меньше 100 шагов
оптимизатора (иначе малые наборы не успевают обучиться).

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v5/diagnostics/honest_curves.py [--device cuda] [--quick]
        [--folds 0 3] [--out файл.csv] [--draws 2] [--seeds 42 7]
Расчёт можно делить между процессами по фолдам (--folds — номера фолдов: 0–2 — события
серии кривых, 3–5 — события test-серии); каждый пишет свой файл (--out), при сборке
таблицы файлы объединяются. Без --out результат — learning/v5/results/honest_curves.csv.
"""

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent          # learning/v5/diagnostics
V5 = HERE.parent
sys.path.insert(0, str(V5.parent / "v3"))

import data  # noqa: E402
import features  # noqa: E402
import metrics  # noqa: E402
from models import build_model  # noqa: E402


OUT = V5 / "results" / "honest_curves.csv"
LEARN_SPLITS = ("train", "val")
CURVE_SERIES = "Ed_3p_10_F15_N_W_dw"
FINAL_SERIES = "Ed_Yn_10_F15_Y_W_dw"
MICS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]
MIC_SETS = {1: ["M5"], 3: ["M1", "M5", "M9"], 9: MICS}
EVENT_COUNTS = (2, 4, 8, None)      # None — все доступные события
NEGATIVE_SHARES = (0.25, 0.5)       # 100 % — это точка сетки «все события, 9 микрофонов»
FMINS = (0, 150, 300)
DRAWS = 2
SEEDS = (42, 7)
MODELS = ("logreg", "2d_cnn", "crnn")
MIN_STEPS, EPOCHS, MIN_INNER_RECORDINGS = 100, 12, 5


SINGLE_MIC_EVENTS = {"Ed_3p_10_H00_N_C_nw_ev2", "Ed_3p_10_H00_N_C_nw_ev3"}   # сохранён только M5
FOLD_IDS = {}   # событие → номер: для воспроизводимых жребиев


def build_folds(rows, probe_rows):
    """Фолды «событие»: индексы окон дрона и пробника для обучения и проверки."""
    drone = [index for index, row in enumerate(rows)
             if row["split"] in LEARN_SPLITS and row["label"] == "drone"]
    probe = [index for index, row in enumerate(probe_rows) if row["split"] in LEARN_SPLITS]
    test_drone = [index for index, row in enumerate(rows)
                  if row["split"] == "test" and row["label"] == "drone"]
    test_probe = [index for index, row in enumerate(probe_rows) if row["split"] == "test"]

    folds = []
    for kind, series, pool_drone, pool_probe, holdout_drone, holdout_probe in (
            ("кривая", CURVE_SERIES, drone, probe, drone, probe),
            ("итог", FINAL_SERIES, drone, probe, test_drone, test_probe)):
        events = sorted({data.event_of(rows[index]) for index in holdout_drone
                         if data.series_of(rows[index]) == series})
        if not events:
            raise SystemExit(f"В серии {series} нет событий для фолдов")
        for event in events:
            fold = {
                "kind": kind, "event": event, "series": series,
                "test_pos": [i for i in holdout_drone if data.event_of(rows[i]) == event],
                "test_neg": [j for j in holdout_probe if data.event_of(probe_rows[j]) == event],
                "pool_pos": pool_drone, "pool_neg": pool_probe,
            }
            if not fold["test_pos"] or not fold["test_neg"]:
                raise SystemExit(f"Фолд {event}: нет одного из классов")
            folds.append(fold)
    return folds


def build_configs(fold, pool_events, draws=DRAWS):
    """Наборы обучения фолда: что и в каком объёме попадает в train."""
    configs = []
    for count in EVENT_COUNTS:
        for mics in MIC_SETS:
            eligible = sorted(event for event in pool_events if event not in SINGLE_MIC_EVENTS
                              or mics == 1)
            for draw in range(draws if count is not None else 1):
                chosen = (eligible if count is None
                          else random.Random(2000 + 10 * FOLD_IDS[fold["event"]] + draw)
                          .sample(eligible, count))
                configs.append({"events": sorted(chosen), "mics": mics, "share": 1.0, "fmin": 0,
                                "draw": draw})
    if fold["kind"] == "кривая":
        for share in NEGATIVE_SHARES:
            for draw in range(draws):
                eligible = sorted(pool_events)
                configs.append({"events": eligible, "mics": 9, "share": share, "fmin": 0, "draw": draw})
        for fmin in FMINS[1:]:
            configs.append({"events": sorted(pool_events), "mics": 9, "share": 1.0, "fmin": fmin,
                            "draw": 0})
    return configs


def recording_key(source, index, rows, probe_rows):
    """Запись = событие × микрофон; по записям делим без утечек через перекрытие окон."""
    row = rows[index] if source == "dataset" else probe_rows[index]
    return data.event_of(row), row["mic"]


def mel_statistics(mel):
    """Среднее и разброс каждой полосы по времени → вектор 2·полосы."""
    return np.concatenate([mel.mean(axis=1), mel.std(axis=1)]).astype(np.float64)


def epochs_for(size):
    """12 эпох, но не меньше MIN_STEPS шагов батча 32."""
    batches = max(1, math.ceil(size / 32))
    return max(EPOCHS, math.ceil(MIN_STEPS / batches))


def train_net(model_name, fit_x, fit_y, fit_w, inner_x, inner_y, test_x, seed, device):
    """Один seed: лучшая эпоха по внутренней проверке (или последняя, если проверки нет)."""
    torch.manual_seed(seed)
    model, _ = build_model(model_name, {})
    model = model.to(device)
    generator = torch.Generator().manual_seed(seed + 1_000_003)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def logits_of(x):
        model.eval()
        with torch.inference_mode():
            return torch.cat([model(part).float().cpu() for part in x.split(512)])

    epochs = epochs_for(len(fit_y))
    best_loss, best_state, best_epoch = None, None, epochs
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(fit_y), generator=generator).to(device).split(32):
            losses = F.binary_cross_entropy_with_logits(model(fit_x[idx]), fit_y[idx], reduction="none")
            loss = (losses * fit_w[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if inner_x is None:
            continue
        per_window = F.binary_cross_entropy_with_logits(
            logits_of(inner_x), torch.from_numpy(inner_y), reduction="none").numpy()
        drone = inner_y == 1
        if drone.any() and (~drone).any():   # loss — среднее двух классовых средних
            loss = float((per_window[drone].mean() + per_window[~drone].mean()) / 2)
        if best_loss is None or loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return torch.sigmoid(logits_of(test_x)).numpy().astype(np.float64), best_epoch, epochs


def run(fold, config, model_name, seed, rows, probe_rows, store, cache, device):
    """Один набор обучения × модель × seed → строка результатов или None (обучать не на чем)."""
    chosen = set(config["events"])
    positives = [index for index in fold["pool_pos"]
                 if data.event_of(rows[index]) in chosen and rows[index]["mic"] in MIC_SETS[config["mics"]]]
    # Негативы — все окна без дрона обучающих серий, кроме события фолда; доля — равномерно.
    available = [index for index in fold["pool_neg"] if data.event_of(probe_rows[index]) != fold["event"]]
    negatives = sorted(random.Random(3000 + 10 * FOLD_IDS[fold["event"]] + config["draw"])
                       .sample(available, round(config["share"] * len(available))))
    if not positives or not negatives:
        return None

    samples = [("dataset", i, 1) for i in positives] + [("probe", j, 0) for j in negatives]
    rng = random.Random(4000 + 10 * FOLD_IDS[fold["event"]] + config["draw"])
    keys = sorted({recording_key(source, index, rows, probe_rows) for source, index, _ in samples})
    inner_keys = (set(rng.sample(keys, max(1, round(0.2 * len(keys)))))
                  if len(keys) >= MIN_INNER_RECORDINGS else set())
    fit = [sample for sample in samples
           if recording_key(sample[0], sample[1], rows, probe_rows) not in inner_keys]
    inner = [sample for sample in samples
             if recording_key(sample[0], sample[1], rows, probe_rows) in inner_keys]
    # В крошечных наборах внутренняя проверка может остаться без одного класса — тогда её нет.
    inner_labels = np.array([sample[2] for sample in inner], dtype=np.float32)
    if len(set(inner_labels.tolist())) < 2:
        fit, inner, inner_keys = samples, [], set()

    mel_of = {"dataset": cache.mel({"fmin": config["fmin"]}), "probe": cache.mel({"fmin": config["fmin"]}, probe=True)}
    test = [("dataset", i) for i in fold["test_pos"]] + [("probe", j) for j in fold["test_neg"]]
    targets = np.r_[np.ones(len(fold["test_pos"])), np.zeros(len(fold["test_neg"]))]

    groups = np.array([1 if sample[2] == 1 else 0 for sample in fit])
    weights = np.array([len(fit) / (2 * (groups == label).sum()) for label in groups])
    if model_name == "logreg":
        def design(part):
            return np.stack([mel_statistics(mel_of[source][index]) for source, index, *_ in part])
        scaler = StandardScaler().fit(design(fit))
        model = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(design(fit)),
                                                            np.array([s[2] for s in fit]),
                                                            sample_weight=weights)
        probabilities = model.predict_proba(scaler.transform(design(test)))[:, 1]
        best_epoch, epochs = None, None
    else:
        def tensor(part):
            matrix = np.stack([mel_of[source][index] for source, index, *_ in part])
            return torch.from_numpy(matrix).to(device).unsqueeze(1)

        def labels(part):
            return torch.tensor([sample[2] for sample in part], dtype=torch.float32, device=device)

        probabilities, best_epoch, epochs = train_net(
            model_name, tensor(fit), labels(fit), torch.from_numpy(weights.astype(np.float32)).to(device),
            tensor(inner) if inner else None, inner_labels, tensor(test), seed, device)

    return {
        "fold": fold["event"], "kind": fold["kind"], "model": model_name, "seed": seed,
        "events": len(chosen), "mics": config["mics"], "share": config["share"], "fmin": config["fmin"],
        "draw": config["draw"], "train_pos": len(positives), "train_neg": len(negatives),
        "fit_windows": len(fit), "recordings": len(keys), "best_epoch": best_epoch, "epochs": epochs,
        "test_pos": len(fold["test_pos"]), "test_neg": len(fold["test_neg"]),
        "roc_auc": metrics.roc_auc(targets, probabilities),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true", help="прогон одного набора, без записи")
    parser.add_argument("--folds", nargs="*", type=int, default=None,
                        help="номера фолдов (0–2 — кривые, 3–5 — итог); по умолчанию все")
    parser.add_argument("--out", default=None, help="файл результатов (по умолчанию results/honest_curves.csv)")
    parser.add_argument("--draws", type=int, default=DRAWS, help="число жребиев событий и негативов")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS), help="seed нейросетей")
    args = parser.parse_args()
    if args.draws < 1 or not args.seeds:
        raise SystemExit("--draws и --seeds: нужны положительные числа")
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    device = args.device

    rows = data.load_manifest()
    probe_rows = data.load_probe(rows)
    store = data.Store()
    cache = features.FeatureCache(store)
    cache.prepare([{"input": {"mel": {"fmin": fmin}}} for fmin in FMINS])
    folds = build_folds(rows, probe_rows)
    for number, fold in enumerate(folds):
        FOLD_IDS[fold["event"]] = number      # номера — по полному списку: части совместимы
    if args.folds is not None:
        if sorted(args.folds) != args.folds or not set(args.folds) <= set(range(len(folds))):
            raise SystemExit(f"--folds: нужны номера по возрастанию из 0–{len(folds) - 1}")
        folds = [folds[number] for number in args.folds]
    pool_events = {
        fold["event"]: sorted({data.event_of(rows[index]) for index in fold["pool_pos"]})
        for fold in folds}
    print(f"фолдов {len(folds)}; устройство {device}", flush=True)

    results, started = [], time.time()
    todo = [(fold, config) for fold in folds
            for config in build_configs(fold, pool_events[fold["event"]], args.draws)]
    if args.quick:
        todo = todo[:1]
    print(f"наборов обучения {len(todo)} × моделей {len(MODELS)}", flush=True)
    for number, (fold, config) in enumerate(todo, start=1):
        for model_name in MODELS:
            for seed in ((0,) if model_name == "logreg" else SEEDS):
                result = run(fold, config, model_name, seed, rows, probe_rows, store, cache, device)
                if result is not None:
                    results.append(result)
        if number % 10 == 0 or number == len(todo):
            print(f"  [{time.time() - started:6.0f} с] {number}/{len(todo)}: {fold['kind']} "
                  f"{fold['event']} события {config['events'] and len(config['events'])}, "
                  f"микрофоны {config['mics']}, негативы {config['share']}, fmin {config['fmin']}",
                  flush=True)
    if args.quick:
        for row in results:
            print(row)
        return

    out = Path(args.out) if args.out else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    # --out может быть относительным путём — для сообщения переводим его в абсолютный.
    shown = out.resolve()
    shown = shown.relative_to(V5.parent) if shown.is_relative_to(V5.parent) else shown
    print(f"готово: {len(results)} прогонов за {time.time() - started:.0f} с → {shown}")


if __name__ == "__main__":
    main()
