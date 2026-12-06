"""Диагностика «дрон против его отсутствия внутри записи Salford» — без изменения датасета.

Базовые модели (отчёт 05) не отличают окна Salford без дрона от окон с дроном:
в обучении все негативы — ESC-50, и модели выучивают характер записи. Здесь та же
пара классов берётся из одних и тех же записей Salford: позитивы — окна внутри
подтверждённых интервалов, негативы — окна вне интервалов (пробник). Вопрос один:
если дать модели негативы того же тракта, появится ли различение дрона?

Это диагностический прогон, а не новый протокол: сплит датасета и манифест не
меняются, окна те же. Разбиение — по сериям и по событиям, без утечек; события
test в диагностике не участвуют (только train и val).

Варианты негативов обучения: «salford» — только окна Salford без дрона;
«salford+esc50» — они плюс фон ESC-50 train (три группы с равным суммарным весом).
Модели: логистическая регрессия на статистике Log-Mel (среднее и разброс по
полосам) и три нейросети протокола v2.

Запуск из корня проекта:
    .venv-gpu/bin/python learning/v3/diagnostics/within_salford.py [--device cuda] [--seeds 42 7 123]
Результаты: runs/_diagnostics/within_salford/summary.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent          # learning/v3/diagnostics
V3 = HERE.parent                                # learning/v3
sys.path.insert(0, str(V3))

import data  # noqa: E402
import features  # noqa: E402
import metrics  # noqa: E402
from models import build_model  # noqa: E402


OUT = V3 / "runs" / "_diagnostics" / "within_salford"
DEEP = ("1d_cnn", "2d_cnn", "crnn")
LEARN_SPLITS = ("train", "val")
EVENT_FOLD_SERIES = "Ed_3p_10_F15_N_W_dw"   # единственная серия с тремя событиями в пробнике
VARIANTS = ("salford", "salford+esc50")


def build_folds(rows, probe_rows):
    """Фолды «серия» и «событие»: индексы манифеста (дрон) и пробника (без дрона)."""
    drone = [index for index, row in enumerate(rows)
             if row["split"] in LEARN_SPLITS and row["label"] == "drone"]
    probe = [index for index, row in enumerate(probe_rows) if row["split"] in LEARN_SPLITS]

    def make(name, holds):
        return {
            "name": name,
            "test_pos": [i for i in drone if holds(rows[i])],
            "test_neg": [j for j in probe if holds(probe_rows[j])],
            "train_pos": [i for i in drone if not holds(rows[i])],
            "train_neg": [j for j in probe if not holds(probe_rows[j])],
        }

    folds = [make(f"серия {series}", lambda row, s=series: data.series_of(row) == s)
             for series in sorted({data.series_of(probe_rows[j]) for j in probe})]
    folds += [make(f"событие {event}", lambda row, e=event: data.event_of(row) == e)
              for event in sorted({data.event_of(probe_rows[j]) for j in probe
                                   if data.series_of(probe_rows[j]) == EVENT_FOLD_SERIES})]
    for fold in folds:
        if not fold["test_pos"] or not fold["test_neg"]:
            raise SystemExit(f"Фолд {fold['name']} без одного из классов")
    return folds


def recording_key(source, index, rows, probe_rows):
    """Запись = событие (или исходная запись ESC-50) × микрофон: по записям делим без утечек."""
    row = rows[index] if source == "dataset" else probe_rows[index]
    if source == "probe" or row["dataset"] == "Salford":
        group = data.event_of(row)
    else:
        group = f"esc50:{row['src_file']}"
    return group, row["mic"]


def mel_statistics(mel):
    """Признаки для логистической регрессии по одной карте (полосы, кадры):
    среднее и разброс каждой полосы по времени → вектор 2·полосы."""
    return np.concatenate([mel.mean(axis=1), mel.std(axis=1)]).astype(np.float64)


def train_deep(model_name, fit_x, fit_y, fit_w, inner_x, inner_y, inner_groups, test_x, seed, device):
    """Обучение одного seed по протоколу v2 (Adam 1e-3, batch 32, 12 эпох); вероятности проверки.

    Лучшая эпоха — по loss на внутренней проверке (20 % записей обучения), где
    классы и группы негативов усредняются порознь: иначе фон ESC-50, самый
    многочисленный, задавал бы выбор эпохи за всех.
    """
    torch.manual_seed(seed)
    model, _ = build_model(model_name, {})
    model = model.to(device)
    generator = torch.Generator().manual_seed(seed + 1_000_003)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def logits_of(x):
        model.eval()
        with torch.inference_mode():
            return torch.cat([model(part).float().cpu() for part in x.split(512)])

    best_loss, best_state = None, None
    for _ in range(12):
        model.train()
        for idx in torch.randperm(len(fit_y), generator=generator).to(device).split(32):
            losses = F.binary_cross_entropy_with_logits(model(fit_x[idx]), fit_y[idx], reduction="none")
            loss = (losses * fit_w[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        per_window = F.binary_cross_entropy_with_logits(
            logits_of(inner_x), torch.from_numpy(inner_y), reduction="none").numpy()
        groups = np.array(inner_groups)
        loss = float(np.mean([per_window[groups == name].mean() for name in sorted(set(groups))]))
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    return torch.sigmoid(logits_of(test_x)).numpy().astype(np.float64)


def run_fold(fold, variant, model_name, seed, store, cache, device):
    """Один фолд × вариант негативов × модель × seed → словарь метрик."""
    rows, probe_rows = store.rows, store.probe_rows
    esc50 = [index for index, row in enumerate(rows)
             if row["split"] == "train" and row["label"] == "no_drone"]
    samples = ([("dataset", i, 1, "drone") for i in fold["train_pos"]]
               + [("probe", j, 0, "salford") for j in fold["train_neg"]]
               + ([("dataset", i, 0, "esc50") for i in esc50] if variant == "salford+esc50" else []))
    test = [("dataset", i) for i in fold["test_pos"]] + [("probe", j) for j in fold["test_neg"]]
    targets = np.r_[np.ones(len(fold["test_pos"])), np.zeros(len(fold["test_neg"]))]

    # Внутренняя проверка — 20 % записей внутри каждой группы.
    rng = np.random.default_rng(seed)
    inner_keys = set()
    for group in sorted({sample[3] for sample in samples}):
        keys = sorted({recording_key(source, index, rows, probe_rows)
                       for source, index, _, name in samples if name == group})
        chosen = rng.choice(len(keys), max(1, round(0.2 * len(keys))), replace=False)
        inner_keys.update(keys[position] for position in chosen)
    inner = [sample for sample in samples
             if recording_key(sample[0], sample[1], rows, probe_rows) in inner_keys]
    fit = [sample for sample in samples
           if recording_key(sample[0], sample[1], rows, probe_rows) not in inner_keys]

    mel_of = {"dataset": cache.mel({}), "probe": cache.mel({}, probe=True)}
    if model_name == "logreg":
        def design(part):   # часть — и обучение (4 поля), и проверка (2 поля)
            return np.stack([mel_statistics(mel_of[source][index]) for source, index, *_ in part])
        groups = np.array([sample[3] for sample in fit])
        weights = np.array([len(fit) / (len(set(groups)) * (groups == name).sum())
                            for name in groups])
        scaler = StandardScaler().fit(design(fit))
        model = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(design(fit)),
                                                            np.array([s[2] for s in fit]),
                                                            sample_weight=weights)
        probabilities = model.predict_proba(scaler.transform(design(test)))[:, 1]
    else:
        kind = "wave" if model_name == "1d_cnn" else "mel"
        raw_of = {"dataset": store.windows, "probe": store.probe_windows} if kind == "wave" else mel_of

        def tensor(part):
            matrix = np.stack([raw_of[source][index] for source, index, *_ in part])
            return torch.from_numpy(matrix).to(device).unsqueeze(1)

        def labels(part):
            return torch.tensor([sample[2] for sample in part], dtype=torch.float32, device=device)

        groups = np.array([sample[3] for sample in fit])
        weights = torch.tensor(
            [len(fit) / (len(set(groups)) * (groups == name).sum()) for name in groups],
            dtype=torch.float32, device=device)
        probabilities = train_deep(model_name, tensor(fit), labels(fit), weights, tensor(inner),
                                   np.array([sample[2] for sample in inner], dtype=np.float32),
                                   [sample[3] for sample in inner], tensor(test), seed, device)

    return {
        "fold": fold["name"], "variant": variant, "model": model_name, "seed": seed,
        "test_pos": len(fold["test_pos"]), "test_neg": len(fold["test_neg"]),
        "train_pos": len(fold["train_pos"]), "train_salford_neg": len(fold["train_neg"]),
        "roc_auc": metrics.roc_auc(targets, probabilities),
        "recall_at_fpr_0.05": (metrics.recall_at_fpr(targets, probabilities, 0.05)
                               if len(fold["test_neg"]) >= 30 else None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 123])
    parser.add_argument("--threads", type=int, default=1, help="потоков torch")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    store = data.Store()
    cache = features.FeatureCache(store)
    folds = build_folds(store.rows, store.probe_rows)
    print(f"фолдов {len(folds)}, seed {args.seeds}, устройство {args.device}", flush=True)

    results = []
    for fold in folds:
        for variant in VARIANTS:
            for model_name in ("logreg",) + DEEP:
                for seed in ([0] if model_name == "logreg" else args.seeds):
                    result = run_fold(fold, variant, model_name, seed, store, cache, args.device)
                    results.append(result)
                    print(f"  {result['fold']:44s} {variant:13s} {model_name:7s} seed {seed}: "
                          f"AUC {result['roc_auc']:.3f} (дрон {result['test_pos']}, "
                          f"пробник {result['test_neg']})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"готово: {len(results)} прогонов → {OUT.relative_to(V3)}")


if __name__ == "__main__":
    main()
