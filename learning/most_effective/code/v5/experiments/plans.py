"""Генератор планов v5 — диагностика предела данных и финальные кандидаты.

Планы пишутся детерминированно из кода. Состав датасета, сплит и правила выбора
(лучшая эпоха и порог по val) не меняются: меняется только то, что подаётся в
обучение (подмножества событий и микрофонов, случайные метки, фолды по сериям).

* 00_learning_curves — кривые обучения протокола: сколько нужно событий
  (разнообразие) и микрофонов тех же событий (количество записей);
* 01_random_labels — тест на запоминание: те же окна, метки train — бросок монеты;
* 02_true_labels_long — те же окна и метки, длинный бюджет: где train сходится;
* 03_loso — кросс-валидация по сериям train+val (фолд держит серию проверки и
  серию выбора; test не участвует) для базовых и «честных» кандидатов;
* 04_final — кандидаты на свежих seed, которых не было ни в одном свипе.

Кандидаты — по три на архитектуру (learning/v3/experiments/stage2.py,
final_candidates): база протокола v2, лучшая по протоколу (val F1) и лучшая по
честной метрике (AUC «дрон против пробника» на val). Поэтому планы v5
генерируются после стадии 2 этапа v3.

Запуск из корня проекта: .venv-gpu/bin/python learning/v5/experiments/plans.py
"""

import json
import random
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
V5 = HERE.parent
sys.path.insert(0, str(V5.parent / "v3"))
sys.path.insert(0, str(V5.parent / "v3" / "experiments"))

import data  # noqa: E402
import stage2  # noqa: E402

FRESH_SEEDS = [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009]
THREE_SEEDS = [42, 7, 123]
TWO_SEEDS = [42, 7]
# Кандидаты: base_<арх>, s2p_<арх> (лучшая по протоколу), s2h_<арх> (лучшая честная).
CANDIDATES = {name: entry["config"] for name, entry in stage2.final_candidates().items()}
# Для кросс-валидации по сериям — базовые и честные кандидаты: на них видно,
# переносится ли на незнакомую серию то, что дала дорожка без подсказки источника.
LOSO_CANDIDATES = {name: config for name, config in CANDIDATES.items()
                   if name.startswith(("base_", "s2h_"))}


def train_events(splits=("train",)):
    """События-позитивы заданных сплитов по сериям — из манифеста v2."""
    rows = [row for row in data.load_manifest()
            if row["split"] in splits and row["label"] == "drone"]
    by_series = {}
    for row in rows:
        by_series.setdefault(data.series_of(row), set()).add(data.event_of(row))
    return {series: sorted(events) for series, events in sorted(by_series.items())}


def draw(counts, seed):
    """Жребий событий: по counts[серия] событий из каждой серии."""
    return sorted(event for series, number in counts.items()
                  for event in random.Random(seed).sample(train_events()[series], number))


def plan_learning_curves():
    events = train_events()
    sizes = {series: len(items) for series, items in events.items()}
    biggest = max(sizes, key=sizes.get)
    runs = []
    for name, config in CANDIDATES.items():
        common = {"data": {"balance": "none"}, "train": {"loss": "balanced"}, "seeds": THREE_SEEDS}
        # Все события и микрофоны — правый край обеих кривых.
        runs.append({"name": f"lc_{name}_all", "config": {**config, **common}})
        # Разнообразие: по одному событию из каждой серии (4), затем вдвое больше (8).
        for label, counts in (("k4", {series: 1 for series in events}),
                              ("k8", {series: min(2, sizes[series]) for series in events})):
            counts = dict(counts)
            counts[biggest] += {"k4": 0, "k8": 8 - sum(counts.values())}[label]
            for draw_index in range(3):
                chosen = draw(counts, seed=100 + draw_index)
                runs.append({"name": f"lc_{name}_{label}_d{draw_index + 1}",
                             "config": {**config, **common,
                                        "data": {"balance": "none", "train_events": chosen}}})
        # Количество записей тех же событий: 1, 3 и 5 микрофонов на событие.
        for label, mics in (("m1", ["M5"]), ("m3", ["M1", "M5", "M9"]),
                            ("m5", ["M1", "M3", "M5", "M7", "M9"])):
            runs.append({"name": f"lc_{name}_{label}",
                         "config": {**config, **common,
                                    "data": {"balance": "none", "train_mics": mics}}})
    return ("Кривые обучения протокола: число событий train (4 и 8 из 12, по три жребия) и число "
            "микрофонов на событие (1, 3, 5 из 9); негативы и функция потерь с весами классов — одни "
            "и те же. Предел справа — все события и все микрофоны. 3 seed."), runs


def plan_random_labels():
    extra = {"big_1d": {"model": "1d_cnn", "model_params": {"channels": [32, 64, 128]}},
             "resnet1d": {"model": "resnet1d"}, "attention": {"model": "attention"},
             "mel_gru": {"model": "mel_gru"}}
    runs = [{"name": f"rl_{name}_e{epochs}",
             "config": {**config, "data": {"labels": "random"},
                        "train": {"epochs": epochs, "patience": None}, "seeds": TWO_SEEDS}}
            for name, config in {**CANDIDATES, **extra}.items() for epochs in (12, 100)]
    return ("Тест на запоминание (критерий K2): метки train заменены броском монеты (50/50), окна те же. "
            "Если модель доводит ошибку на train почти до нуля — ёмкости хватает запомнить любой набор, "
            "и дело не в модели. Бюджеты 12 и 100 эпох, 2 seed."), runs


def plan_true_labels_long():
    runs = [{"name": f"tl_{name}_e100",
             "config": {**config, "train": {"epochs": 100, "patience": None}, "seeds": TWO_SEEDS}}
            for name, config in CANDIDATES.items()]
    return ("Истинные метки (критерий K2), 100 эпох без ранней остановки: где сходится train и что "
            "происходит с val, когда модели не мешают. 2 seed."), runs


def _select_series(holdout):
    """Серия выбора эпохи и порога: самая маленькая серия train, если она не отложена."""
    smallest = min(train_events(), key=lambda series: len(train_events()[series]))
    return smallest if smallest != holdout else sorted(train_events())[1]


def _short(series):
    """Короткое имя серии для имени каталога: Ed_3p_10_H00_N_C_nw → 3p-H00."""
    parts = series.split("_")
    return f"{parts[1]}-{parts[3]}"


def plan_loso():
    series = sorted(train_events(splits=("train", "val")))   # шесть серий train+val
    runs = []
    for name, config in LOSO_CANDIDATES.items():
        for holdout in series:
            select = _select_series(holdout)
            runs.append({"name": f"loso_{name}_{_short(holdout)}",
                         "config": {**config, "seeds": THREE_SEEDS,
                                    "data": {"balance": "none",
                                             "fold": {"holdout": [holdout], "select": [select]}},
                                    "train": {"loss": "balanced"}}})
    return ("Кросс-валидация по сериям train+val: серия проверки отложена, эпоха и порог выбираются "
            "по другой отложенной серии, обучение — на остальных четырёх сериях и фоне train. Шесть "
            "серий, базовые и честные кандидаты, 3 seed. Test не участвует."), runs


def plan_final():
    runs = [{"name": f"final_{name}",
             "config": {**config, "seeds": FRESH_SEEDS, "keep_checkpoint": True}}
            for name, config in CANDIDATES.items()]
    return ("Кандидаты на десяти свежих seed, которых не было ни в одном свипе: честная проверка того, "
            "что выбор по val не подогнан под эти seed."), runs


PLANS = [plan_learning_curves, plan_random_labels, plan_true_labels_long, plan_loso, plan_final]


def main():
    seen = set()
    for index, builder in enumerate(PLANS):
        description, runs = builder()
        names = [run["name"] for run in runs]
        clash = sorted(seen.intersection(names))
        if clash:
            raise SystemExit(f"Дубль имён серий: {clash}")
        seen.update(names)
        path = HERE / f"{index:02}_{builder.__name__.removeprefix('plan_')}.json"
        path.write_text(json.dumps({"description": description, "runs": runs},
                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(runs)} серий")


if __name__ == "__main__":
    main()
