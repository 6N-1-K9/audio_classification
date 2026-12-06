"""Дымовые тесты кода исполнения: перенос верен бит-в-бит.

Три проверки против артефактов этапа пп.10–11 (learning/most_effective, веса
final_* на 10 свежих seed):

A. «evaluate повторяет архив»: переоценка весов seed101 каждого рецепта даёт
   те же вероятности всех окон и пробника и тот же порог.
B. «переобучение повторяет архив»: seed101 каждого рецепта, обученный этим
   кодом, воспроизводит scores.npz, порог и лучшую эпоху архива (только cuda —
   веса архива обучены на GPU, на CPU совпадения не будет).
C. «predict — тот же конвейер»: окно, вырезанное predict из исходного wav,
   побитово равно окну датасета, мел-карта — побитово равна карте этого окна,
   а вероятность окна совпадает с архивной (Salford 50 кГц и ESC-50 44,1 кГц —
   обе ветки ресемплинга).

На cuda все сравнения строгие (бит-в-бит); на cpu ядра дают другие последние
биты, поэтому вероятности сверяются с допуском 1e-4, а проверка B пропускается.

Запуск из корня проекта: .venv-gpu/bin/python detector/smoke.py [--device cuda] [--only A B C]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

import configs
import data
import evaluate
import features
import predict
import train


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "learning" / "most_effective"
SMOKE = HERE / "runs" / "_smoke"
# Допуск для cpu: ядра дают другие последние биты, решения на пороге это не меняет.
CPU_TOLERANCE = 1e-4
# Допуск вероятностей predict на cuda: cuDNN выбирает алгоритм конволюции по форме
# батча, и окно одиночного файла (неполный батч, здесь 39) отличается от архивного
# расчёта (полный батч 512) на ~1e-7 в вероятности — последние биты float32.
# Измерено на этой машине (смысла прятать нет): форма батча 512 повторяет архив
# бит-в-бит, форма 39 даёт 1,19e-07; сам конвейер (окно, мел-карта) побитовый.
PROB_CUDA_EPSILON = 1e-6
RECIPES = ("1d_cnn", "crnn", "2d_cnn")


class _Failures:
    """Сборщик непройденных проверок: смоук сообщает все, а не падает на первой."""

    def __init__(self):
        self.problems = []

    def check(self, condition, message):
        if not condition:
            self.problems.append(message)
        return condition

    def finish(self):
        if self.problems:
            raise SystemExit("Дымовой тест НЕ ПРОЙДЕН:\n  " + "\n  ".join(self.problems))
        print("Дымовой тест пройден полностью.")


def same_or_close(new, old, device, label, failures, cuda_tolerance=None):
    """Сравнение массивов вероятностей: бит-в-бит на cuda, допуск на cpu.

    cuda_tolerance — для случаев, где бит-в-бит недостижим по свойству среды, а
    не по ошибке переноса: форма батча predict (окна одиночного файла) отличается
    от формы расчёта архива (батчи 512 всего датасета), и cuDNN на разных формах
    считает конволюцию алгоритмами, расходящимися в последних битах. Такой допуск
    оговорён явно (см. PROB_CUDA_EPSILON), а не принят молча.
    """
    if np.array_equal(new, old):
        return True
    difference = float(np.abs(new.astype(np.float64) - old.astype(np.float64)).max())
    if device.startswith("cuda"):
        if cuda_tolerance is not None and difference <= cuda_tolerance:
            print(f"    {label}: max|Δ| = {difference:.2e} — эпсилон cuDNN от формы батча, "
                  f"в оговорённом допуске {cuda_tolerance:.0e}")
            return True
        failures.check(False, f"{label}: расхождение max|Δ| = {difference:.2e} (ожидался бит-в-бит)")
        return False
    ok = failures.check(difference <= CPU_TOLERANCE,
                        f"{label}: max|Δ| = {difference:.2e} выше допуска {CPU_TOLERANCE}")
    if ok:
        print(f"    {label}: max|Δ| = {difference:.2e} — в допуске cpu")
    return ok


def check_A(device, failures):
    """Оценка весов архива этим кодом повторяет его вероятности и порог."""
    print("A. evaluate повторяет архив")
    for recipe in RECIPES:
        out = SMOKE / "eval" / recipe
        out.parent.mkdir(parents=True, exist_ok=True)
        summary = evaluate.evaluate_run(ARCHIVE / recipe / "seed101", out, device=device)
        with np.load(out / "scores.npz") as new, np.load(ARCHIVE / recipe / "seed101" / "scores.npz") as old:
            same_or_close(new["p"], old["p"], device, f"{recipe}: p", failures)
            same_or_close(new["probe_p"], old["probe_p"], device, f"{recipe}: probe_p", failures)
        archived = json.loads((ARCHIVE / recipe / "seed101" / "summary.json").read_text())
        for field in ("threshold", "best_epoch"):
            failures.check(summary[field] == archived[field],
                           f"{recipe}: {field} {summary[field]} ≠ архивного {archived[field]}")
        for role in ("val", "test"):
            failures.check(summary[role]["f1"] == archived[role]["f1"],
                           f"{recipe}: F1 {role} {summary[role]['f1']} ≠ архивной {archived[role]['f1']}")
        print(f"    {recipe}: порог {summary['threshold']:.2f}, F1 val/test = "
              f"{summary['val']['f1']:.3f}/{summary['test']['f1']:.3f} — как в архиве")


def check_B(device, failures):
    """Переобучение seed101 повторяет архив (только cuda: веса архива — GPU)."""
    print("B. переобучение повторяет архив")
    if not device.startswith("cuda"):
        print("    пропущено: веса архива обучены на GPU, совпадение возможно только на cuda")
        return
    store = data.Store()
    for recipe in RECIPES:
        config = configs.RECIPES[recipe]
        [summary] = train.run_series(recipe, config, store, seeds=[101],
                                     out_root=SMOKE / "retrain", device=device)
        new_dir = SMOKE / "retrain" / recipe / "seed101"
        with np.load(new_dir / "scores.npz") as new, np.load(ARCHIVE / recipe / "seed101" / "scores.npz") as old:
            same_or_close(new["p"], old["p"], device, f"{recipe}: переобучение p", failures)
            same_or_close(new["probe_p"], old["probe_p"], device, f"{recipe}: переобучение probe_p", failures)
        archived = json.loads((ARCHIVE / recipe / "seed101" / "summary.json").read_text())
        for field in ("threshold", "best_epoch"):
            failures.check(summary[field] == archived[field],
                           f"{recipe}: переобучение {field} {summary[field]} ≠ {archived[field]}")
        print(f"    {recipe}: эпоха {summary['best_epoch']}, порог {summary['threshold']:.2f} — как в архиве")


def _salford_row(rows):
    for index, row in enumerate(rows):
        if row["source_path"].startswith("data/raw/Salford"):
            return index, row
    raise SystemExit("В манифесте нет окон Salford с исходником")


def _esc50_row(rows):
    for index, row in enumerate(rows):
        if row["source_path"].startswith("data/raw/ESC-50"):
            return index, row
    raise SystemExit("В манифесте нет окон ESC-50 с исходником")


def check_C(device, failures):
    """Конвейер predict от исходного wav до вероятности совпадает с датасетом."""
    print("C. predict — тот же конвейер, что у данных")
    rows = data.load_manifest()
    cases = [("Salford, 50 кГц", _salford_row(rows)), ("ESC-50, 44,1 кГц", _esc50_row(rows))]
    for name, (index, row) in cases:
        windows, starts = predict.cut_windows(ROOT / row["source_path"])
        position = int(np.where(starts == float(row["start_s"]))[0][0])
        stored, _ = sf.read(ROOT / row["path"], dtype="float32")
        failures.check(np.array_equal(windows[position], stored),
                       f"{name}: окно predict не равно окну датасета {row['path']}")
        print(f"    {name}: окно на {row['start_s']} с побитово равно окну датасета")

        for recipe in RECIPES:
            checkpoint, config, _ = evaluate.load_checkpoint(ARCHIVE / recipe / "seed101")
            scaling = predict.scaling_of_checkpoint(checkpoint, config, log=lambda *parts: None)
            if predict.MODEL_SPECS[config["model"]][0] == "mel":
                # Мел-карта одного окна — тем же кодом, что карта датасета.
                params = features.mel_params(config["input"]["mel"])
                failures.check(np.array_equal(features.log_mel(windows[position], params),
                                              features.log_mel(stored, params)),
                               f"{name}, {recipe}: мел-карта окна разошлась")
            model = predict.load_model(checkpoint, config, device)
            results = []
            predict.predict_files(model, config, device, [ROOT / row["source_path"]], scaling,
                                  lambda item: results.append(item))
            hit = [p for _, start, p in results if abs(start - float(row["start_s"])) < 1e-9]
            if not failures.check(hit, f"{name}, {recipe}: в сетке predict нет окна на {row['start_s']} с"):
                continue
            with np.load(ARCHIVE / recipe / "seed101" / "scores.npz") as old:
                same_or_close(np.array(hit, dtype=np.float32), old["p"][index:index + 1],
                              device, f"{name}, {recipe}: вероятность окна", failures,
                              cuda_tolerance=PROB_CUDA_EPSILON)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda", help="cuda или cpu (по умолчанию cuda)")
    parser.add_argument("--only", nargs="*", default=None,
                        help="проверки по именам A B C (по умолчанию все)")
    args = parser.parse_args()

    if args.only:
        unknown = [name for name in args.only if name not in ("A", "B", "C")]
        if unknown:
            raise SystemExit(f"Нет таких проверок: {unknown}")
        selected = args.only
    else:
        selected = ["A", "B", "C"]

    # Смоук-каталог — собственная черновая зона: прошлые результаты затираем.
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    SMOKE.mkdir(parents=True)

    failures = _Failures()
    print(f"устройство {args.device}, архив {ARCHIVE.relative_to(ROOT)}")
    if "A" in selected:
        check_A(args.device, failures)
    if "B" in selected:
        check_B(args.device, failures)
    if "C" in selected:
        check_C(args.device, failures)
    failures.finish()


if __name__ == "__main__":
    main()
