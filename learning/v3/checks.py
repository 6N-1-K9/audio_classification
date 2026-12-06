"""Сверки движка v3 с кодом и результатами v2 — до первых прогонов.

Что проверяется (и почему это важно для доверия к числам v3):
1. список отброшенных позитивов баланса 1:1 совпадает с learning/v2/data.py;
2. модели v3 по умолчанию — это модели v2: чекпойнты v2 (обучение ноутбука)
   загружаются строго и дают те же выходы;
3. Log-Mel, посчитанный в v3 на лету, побитово совпадает с картами v2 на диске;
4. тренировальный цикл v3 в режиме совместимости воспроизводит обучение v2 на
   той же машине и в той же среде: совпадают журнал эпох, порог и вероятности;
5. вероятности пробника (окны Salford без дрона) совпадают с независимым
   расчётом, который не использует движок (нужны прогоны плана 00_base).

Запуск (окружение CPU, как у v2; из корня проекта):
    .venv/bin/python learning/v3/checks.py [--skip-training] [--skip-probe]
Итог — машиночитаемый runs/_checks/checks.json (для отчётного ноутбука).
"""

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import data
import engine
import features
import models


HERE = Path(__file__).resolve().parent
CHECKS = HERE / "runs" / "_checks"
V2_RUNS = HERE.parent / "v2" / "runs"
V2_NAMES = {"crnn": "rnn"}   # в коде v2 каталог и ключ CRNN называются rnn


def _v2_module(name, filename):
    """Модуль learning/v2 под другим именем: v2 и v3 называют модули одинаково
    (data, models), и обычный импорт взял бы уже загруженный модуль v3."""
    spec = importlib.util.spec_from_file_location(name, HERE.parent / "v2" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_drop_list(store):
    """(1) Отброс позитивов: тот же список, что даёт learning/v2/data.py."""
    v2_data = _v2_module("v2_data", "data.py")
    reference = v2_data.positive_drop_paths(v2_data.load_splits())
    ours = data.positive_drop_paths(store.rows)
    for split in ("train", "val", "test"):
        if ours[split] != reference[split]:
            raise SystemExit(f"Сверка 1 не пройдена: списки отброса в {split} различаются")
    print("Сверка 1 пройдена: список отброса позитивов совпадает с v2 "
          f"({', '.join(f'{s} — {len(ours[s])}' for s in ('train', 'val', 'test'))})")
    return {"passed": True, "dropped": {split: len(ours[split]) for split in ours}}


def check_models(store, cache):
    """(2) Модели по умолчанию: строгая загрузка чекпойнтов v2 и те же выходы у кода v2."""
    v2_models = _v2_module("v2_models", "models.py")
    # В v2 каталог результатов CRNN называется rnn (так сложилось в итерации 1).
    classes = {"1d_cnn": ("DroneCNN1D", "1d_cnn"), "2d_cnn": ("DroneCNN2D", "2d_cnn"),
               "crnn": ("DroneCRNN", "rnn")}
    for arch, (class_name, v2_dir) in classes.items():
        model, kind = models.build_model(arch, {})
        checkpoint = torch.load(V2_RUNS / v2_dir / "seed42" / "model.pt", map_location="cpu",
                                weights_only=False)
        model.load_state_dict(checkpoint["model_state"])   # strict=True по умолчанию
        model.eval()
        reference_model = getattr(v2_models, class_name)().eval()
        reference_model.load_state_dict(checkpoint["model_state"])
        if kind == "wave":
            inputs = store.windows[::37][:64].astype(np.float32)[:, None, :]
        else:
            inputs = cache.mel({})[::37][:64][:, None]
        inputs = torch.from_numpy(np.ascontiguousarray(inputs))
        with torch.inference_mode():
            ours = model(inputs)
            theirs = reference_model(inputs)
        torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
    print("Сверка 2 пройдена: чекпойнты v2 трёх архитектур загружаются строго, "
          "выходы v3 и v2 совпадают бит в бит")
    return {"passed": True, "architectures": list(classes)}


def check_mel(store):
    """(3) Log-Mel на лету — те же карты, что лежат на диске для v2."""
    slice_ = slice(None, None, 5)   # каждое пятое окно: все события, микрофоны и категории
    windows = store.windows[slice_]
    ours = features.mel_matrix(windows, features.DEFAULT_MEL)
    theirs = features.v2_matrix(store)[slice_]
    if ours.shape != theirs.shape or not np.array_equal(ours, theirs):
        difference = np.abs(ours - theirs).max()
        raise SystemExit(f"Сверка 3 не пройдена: карты различаются, максимум |Δ| = {difference}")
    print(f"Сверка 3 пройдена: {len(windows)} карт Log-Mel совпадают с диском бит в бит")
    return {"passed": True, "maps": len(windows)}


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check_training(store, cache, arch):
    """(4) Обучение в режиме совместимости против кода v2: журнал, порог, вероятности."""
    reference_dir = CHECKS / "v2_reference" / arch
    if not (reference_dir / "seed42" / "summary.json").exists():
        # Код v2 знает CRNN под именем rnn.
        subprocess.run([sys.executable, str(HERE / "checks" / "v2_reference.py"),
                        V2_NAMES.get(arch, arch), str(reference_dir), "42"], check=True)
    ours_dir = CHECKS / "v3_compat" / arch
    # Сверка всегда повторяется на свежих числах: готовый каталог не переиспользуется.
    shutil.rmtree(ours_dir, ignore_errors=True)
    engine.run_series(arch, {"model": arch, "train": {"shuffle": "torch_global"}}, store,
                      cache, seeds=[42], out_root=ours_dir.parent, device="cpu")

    reference_log = _read_csv(reference_dir / "seed42" / "train_log.csv")
    our_log = _read_csv(ours_dir / "seed42" / "train_log.csv")
    train_diff = max(abs(float(a["train_loss"]) - float(b["train_loss"]))
                     for a, b in zip(reference_log, our_log))
    val_diff = max(abs(float(a["val_loss"]) - float(b["select_loss"]))
                   for a, b in zip(reference_log, our_log))

    reference = json.loads((reference_dir / "seed42" / "summary.json").read_text(encoding="utf-8"))
    ours = json.loads((ours_dir / "seed42" / "summary.json").read_text(encoding="utf-8"))
    with np.load(ours_dir / "seed42" / "scores.npz") as scores:
        probabilities = scores["p"]
    path_index = store.path_index
    probability_diff = 0.0
    for split in ("val", "test"):
        for row in _read_csv(reference_dir / "seed42" / f"window_scores_{split}.csv"):
            probability_diff = max(probability_diff,
                                   abs(float(row["probability"]) - float(probabilities[path_index[row["path"]]])))
    probability_diff = float(probability_diff)   # иначе в итог попадает numpy.float32, не сериализуемый в JSON
    fields = {
        "threshold": (reference["operating_threshold"], ours["threshold"]),
        "val_f1": (reference["val"]["f1"], ours["val"]["f1"]),
        "test_f1": (reference["test"]["f1"], ours["test"]["f1"]),
        "val_auc": (reference["val"]["roc_auc"], ours["val"]["roc_auc"]),
        "test_auc": (reference["test"]["roc_auc"], ours["test"]["roc_auc"]),
    }
    print(f"Сверка 4 ({arch}): эпох {len(reference_log)}/{len(our_log)}, "
          f"макс. |Δ| train_loss {train_diff:.2e}, val_loss {val_diff:.2e}, "
          f"вероятности окон {probability_diff:.2e}")
    for name, (expected, actual) in fields.items():
        print(f"    {name}: v2 {expected:.6f} — v3 {actual:.6f} (|Δ| {abs(expected - actual):.2e})")
    if len(reference_log) != len(our_log) or train_diff > 1e-5 or val_diff > 1e-5:
        raise SystemExit(f"Сверка 4 не пройдена для {arch}: журналы эпох расходятся")
    if max(abs(expected - actual) for expected, actual in fields.values()) > 1e-6:
        raise SystemExit(f"Сверка 4 не пройдена для {arch}: метрики расходятся")
    print(f"Сверка 4 пройдена для {arch}")
    return {"passed": True, "epochs": len(our_log),
            "train_loss_max_abs_diff": train_diff, "val_loss_max_abs_diff": val_diff,
            "probability_max_abs_diff": probability_diff,
            "metrics": {name: {"v2": expected, "v3": actual} for name, (expected, actual) in fields.items()}}


def check_probe(store, cache):
    """(5) Пробник: вероятности v3 для окон Salford без дрона — против независимого расчёта.

    Независимый расчёт не использует движок: класс модели берётся из кода v2, каждое
    окно читается с диска отдельно, Log-Mel считается явной формулой v2. Так ловится
    подача не тех тензоров (пробник и датасет индексируются разными манифестами).
    """
    import librosa
    import soundfile as sf

    def log_mel(audio):
        mel = librosa.feature.melspectrogram(y=audio, sr=16000, n_fft=1024, hop_length=512, n_mels=64)
        return librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    v2_models = _v2_module("v2_models", "models.py")
    cases = {"base_1d": ("DroneCNN1D", "1d_cnn", "wave"), "base_2d": ("DroneCNN2D", "2d_cnn", "mel")}
    report = {"passed": True, "cases": {}}
    for name, (class_name, arch, kind) in cases.items():
        checkpoint_path = HERE / "runs" / name / "seed42" / "model.pt"
        if not checkpoint_path.exists():
            raise SystemExit(f"Сверка 5: нет чекпойнта {checkpoint_path} — сначала план 00_base")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        reference_model = getattr(v2_models, class_name)().eval()
        reference_model.load_state_dict(checkpoint["model_state"])
        reference = []
        with torch.inference_mode():
            for row in store.probe_rows:   # по одному окну, как data_labeling
                audio, sample_rate = sf.read(data.ROOT / row["path"], dtype="float32")
                if sample_rate != 16_000 or audio.shape != (16_000,):
                    raise SystemExit(f"Сверка 5: неожиданный формат окна {row['path']}")
                inputs = audio[None, None] if kind == "wave" else log_mel(audio)[None, None]
                reference.append(torch.sigmoid(reference_model(torch.from_numpy(inputs))).item())

        config = engine.merge_config({"model": arch})
        bundle = engine.Bundle(store, config, cache, 42, "cpu")
        our_model, _ = models.build_model(arch, {})
        our_model.load_state_dict(checkpoint["model_state"])
        our_model.eval()
        ours = engine.probabilities_of(
            engine.collect_logits(our_model, bundle, np.arange(len(store.probe_rows)), probe=True))
        difference = float(np.abs(ours - np.array(reference)).max())
        print(f"Сверка 5 ({name}): {len(ours)} окон пробника, средняя вероятность дрона "
              f"{ours.mean():.3f}, макс. |Δ| с независимым расчётом {difference:.2e}")
        if difference > 1e-5:
            raise SystemExit(f"Сверка 5 не пройдена для {name}: вероятности пробника расходятся")
        report["cases"][name] = {"windows": len(ours), "mean_probability": float(ours.mean()),
                                 "max_abs_diff": difference}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-training", action="store_true",
                        help="без сверки 4 (обучение занимает минуты)")
    parser.add_argument("--skip-probe", action="store_true",
                        help="без сверки 5 (нужны чекпойнты runs/base_*)")
    parser.add_argument("--arch", nargs="*", default=["1d_cnn", "2d_cnn", "crnn"],
                        help="архитектуры сверки 4")
    args = parser.parse_args()

    store = data.Store()
    cache = features.FeatureCache(store)
    # Итог сверок — машиночитаемо, для отчётного ноутбука.
    previous = {}
    marker = CHECKS / "checks.json"
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
    report = {
        "1_drop_list": check_drop_list(store),
        "2_models": check_models(store, cache),
        "3_mel": check_mel(store),
    }
    if not args.skip_probe:
        report["5_probe"] = check_probe(store, cache)
    if not args.skip_training:
        report.setdefault("4_training", {}).update(
            {arch: check_training(store, cache, arch) for arch in args.arch})
    previous.update(report)
    # default=float — страховка от чисел numpy в итогах: расхождение ищется до записи,
    # а падать на сериализации после всех сверок (как было 05.12.2026) — впустую потраченные минуты
    marker.write_text(json.dumps(previous, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"итог сверен записан: {marker.relative_to(HERE)}")


if __name__ == "__main__":
    main()
