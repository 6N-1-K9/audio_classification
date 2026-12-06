# %% [markdown]
# # Отчёт по новым методам (этап v4, пп.10–11 плана)
#
# **Что здесь.** Этап v4 (`learning/v4/`): методы помимо трёх архитектур проекта — ResNet-1D, TCN, самовнимание на Log-Mel, GRU на кадрах, 2D CNN без «окраски тракта» на входе, классические модели на статистике Log-Mel. Все они обучены тем же движком на тех же данных и seed, что и подкручивания этапа v3, поэтому сравнимы с ними построчно. Числа и рисунки пересчитываются из файлов результатов этим ноутбуком.
#
# **Как читать.** Кроме метрик протокола (val/test F1 — дрон против фона ESC-50) каждая строка несёт честные: AUC «дрон против пробника» — различение дрона и его отсутствия внутри записи Salford — и долю тревог на пробнике. Почему честная метрика главная — в отчёте 05, разделы 2–3: базовые модели принимают за дрона каждое окно Salford без дрона.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
from matplotlib import pyplot as plt

matplotlib.use("Agg")

# Корень проекта: ядро Jupyter стартует в notebooks/, исполнение nbconvert — в корне
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
V3 = ROOT / "learning" / "v3"
V4 = ROOT / "learning" / "v4"
sys.path.insert(0, str(V3))
TABLES = ROOT / "reports" / "tables"
FIGS = ROOT / "reports" / "figures"
for folder in (TABLES, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9})

from IPython.display import Image, Markdown, display

import collect

collect.collect(V3)
collect.collect(V4)
V3_SERIES = pd.read_csv(V3 / "results" / "series.csv")
SERIES = pd.read_csv(V4 / "results" / "series.csv")
RUNS = pd.read_csv(V4 / "results" / "results.csv")
CONFIGS = pd.read_csv(V4 / "results" / "configs.csv")

report = []
_fig_n = _tab_n = 0


def ru(x, nd=3):
    """Число в русской записи: десятичная запятая."""
    return f"{x:.{nd}f}".replace(".", ",")


def pm(mean, std, nd=3):
    """Среднее ± σ в русской записи."""
    return f"{ru(mean, nd)} ± {ru(std, nd)}"


def percent(x, nd=1):
    return f"{100 * x:.{nd}f}".replace(".", ",") + " %"


def say(text):
    """Абзац отчёта: показать в ноутбуке и запомнить для md."""
    display(Markdown(text))
    report.append(text.strip())


def md_table(frame):
    def cell(value):
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(cell(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def show_table(frame, name, caption):
    """Таблица: показать, сохранить в reports/tables и добавить в md-отчёт."""
    global _tab_n
    _tab_n += 1
    frame.to_csv(TABLES / f"v4_{name}.csv", index=False)
    label = f"Таблица {_tab_n}. {caption}"
    display(Markdown(md_table(frame) + f"\n\n*{label}*"))
    report.append(md_table(frame) + f"\n\n*{label}*")


def save_show(fig, name, caption):
    """Сохранить рисунок в reports/figures, показать и добавить в md с подписью."""
    global _fig_n
    _fig_n += 1
    path = FIGS / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path), width=950))
    label = f"Рис. {_fig_n}. {caption}"
    display(Markdown(f"*{label}*"))
    report.append(f"![{label}](figures/{name})\n\n*{label}*")


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def series_row(frame, name):
    found = frame[frame.name == name]
    if found.empty:
        raise KeyError(f"Нет серии {name}")
    return found.iloc[0]


ARCH = {"1d_cnn": "1D CNN", "2d_cnn": "2D CNN", "crnn": "CRNN"}
BASE = {"1d_cnn": "base_1d", "2d_cnn": "base_2d", "crnn": "base_crnn"}
METHOD = {"resnet1d": "ResNet-1D", "tcn": "TCN", "attention": "самовнимание", "mel_gru": "GRU на кадрах",
          "whitened_cnn": "2D CNN: «отбеленный» вход", "delta_cnn": "2D CNN: разность кадров"}
CLASSICAL = {"classical_logreg": "логистическая регрессия", "classical_rf": "случайный лес",
             "classical_hgb": "градиентный бустинг", "classical_svm": "SVM"}
FEATURES = {"stats": "среднее и разброс полос", "statsq": "среднее, разброс и перцентили"}
INPUT = {"1d_cnn": "сырая волна", "2d_cnn": "Log-Mel", "crnn": "Log-Mel",
         "resnet1d": "сырая волна", "tcn": "огибающая волны 500 Гц", "attention": "Log-Mel",
         "mel_gru": "Log-Mel, стандартизованный", "classical_logreg": "статистика Log-Mel",
         "classical_rf": "статистика Log-Mel", "classical_hgb": "статистика Log-Mel",
         "classical_svm": "статистика Log-Mel",
         "whitened_cnn": "Log-Mel минус огибающая по частоте", "delta_cnn": "разность соседних кадров Log-Mel"}
WHY = {
    "resnet1d": "остаточные блоки: глубже и шире рецептивное поле, чем у базовой 1D CNN",
    "tcn": "дилатационные свёртки на ~0,5 с истории: модуляция громкости во времени",
    "attention": "Transformer сам взвешивает моменты времени внутри окна",
    "mel_gru": "рекуррентная сеть без свёрточного фронта",
    "whitened_cnn": "убрана статичная «окраска» тракта по частоте",
    "delta_cnn": "оставлена только динамика кадра к кадру",
}

say(f"Серий этапа v4 с результатами: {len(SERIES)} (прогонов {len(RUNS)}); "
    f"планов — {len(CONFIGS.plan.unique())}.")

# %% [markdown]
# ## 1. Что испытано

# %%
method_rows = []
for key, label in METHOD.items():
    if not (SERIES.model == key).any() or not (SERIES.name == f"m_{key}").any():
        continue
    row = series_row(SERIES, f"m_{key}")
    method_rows.append({
        "метод": label,
        "вход": INPUT[key],
        "зачем": WHY[key],
        "параметров": f"{int(row.params):,}".replace(",", " "),
        "MAC на окно, млн": f"{row.macs / 1e6:.2f}".replace(".", ","),
    })
for arch, label in ARCH.items():
    row = series_row(V3_SERIES, BASE[arch])
    method_rows.append({
        "метод": f"{label} — база (этап v3)", "вход": INPUT[arch], "зачем": "точка сравнения: протокол v2",
        "параметров": f"{int(row.params):,}".replace(",", " "),
        "MAC на окно, млн": f"{row.macs / 1e6:.2f}".replace(".", ","),
    })
show_table(pd.DataFrame(method_rows), "methods",
           "Новые методы этапа v4 (параметры по умолчанию) и их стоимость: параметры и MAC-операции на окно.")

# %% [markdown]
# ## 2. Результаты: метрики протокола и честные

# %%
# Одна числовая таблица на все модели: нейросети v4, базы v3 и классические модели.
numeric = []


def add_model(label, row, kind, note=""):
    numeric.append({
        "model": label, "kind": kind, "note": note,
        "val_f1": row.val_f1, "val_f1_std": row.val_f1_std,
        "test_f1": row.test_f1, "test_f1_std": row.test_f1_std,
        "test_roc_auc": row.test_roc_auc,
        "probe_val": row.probe_val_roc_auc_vs_drone, "probe_test": row.probe_test_roc_auc_vs_drone,
        "alarm_val": row.probe_val_alarm_share, "alarm_test": row.probe_test_alarm_share,
    })


for arch, label in ARCH.items():
    add_model(label, series_row(V3_SERIES, BASE[arch]), "база, этап v3")
for key, label in METHOD.items():
    if (SERIES.name == f"m_{key}").any():
        add_model(label, series_row(SERIES, f"m_{key}"), "новый метод")
for key, label in CLASSICAL.items():
    for name, row in SERIES[SERIES.model == key].set_index("name").iterrows():
        add_model(label, row, "классическая модель",
                  FEATURES[json.loads(CONFIGS.set_index("name").loc[name, "model_params"])["features"]])
NUMERIC = pd.DataFrame(numeric)

results = pd.DataFrame({
    "модель": NUMERIC.model,
    "тип": NUMERIC.kind + np.where(NUMERIC.note != "", " (" + NUMERIC.note + ")", ""),
    "val F1": [pm(mean, std) for mean, std in zip(NUMERIC.val_f1, NUMERIC.val_f1_std)],
    "test F1": [pm(mean, std) for mean, std in zip(NUMERIC.test_f1, NUMERIC.test_f1_std)],
    "test ROC-AUC": [ru(value) for value in NUMERIC.test_roc_auc],
    "AUC внутри Salford: val / test": [f"{ru(a)} / {ru(b)}" for a, b in zip(NUMERIC.probe_val, NUMERIC.probe_test)],
    "тревоги на пробнике: val / test": [f"{percent(a, 0)} / {percent(b, 0)}"
                                        for a, b in zip(NUMERIC.alarm_val, NUMERIC.alarm_test)],
})
show_table(results, "results",
           "Все модели этапа v4 и базы этапа v3: метрики протокола и честные (среднее ± σ по 5 seed; "
           "у логистической регрессии seed один).")

fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(NUMERIC) + 1.6), sharey=True)
position = np.arange(len(NUMERIC))[::-1]
colors = {"база, этап v3": "#7f7f7f", "новый метод": "#1f77b4", "классическая модель": "#2ca02c"}
for ax, column, title in zip(axes, ("val_f1", "probe_val"),
                             ("val F1 — протокол (дрон против ESC-50)", "AUC «дрон против пробника», val — честная")):
    ax.barh(position, NUMERIC[column], color=[colors[kind] for kind in NUMERIC.kind], height=0.65)
    if column == "probe_val":
        ax.axvline(0.5, color="k", ls="--", lw=0.9)
        ax.text(0.505, position[-1] - 0.2, "случайное различение", fontsize=8, va="bottom")
        ax.set_xlim(0, 1)
    else:
        ax.set_xlim(0, 1.05)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("доля")
    clean_axes(ax)
axes[0].set_yticks(position)
axes[0].set_yticklabels(NUMERIC.model, fontsize=8)
fig.tight_layout()
save_show(fig, "v4_report_methods.png",
          "Методы этапа v4: метрика протокола (слева) и честная метрика (справа). Серое — базовые "
          "архитектуры этапа v3, синее — новые методы, зелёное — классические модели.")

new = NUMERIC[NUMERIC.kind == "новый метод"]
classical = NUMERIC[NUMERIC.kind == "классическая модель"]
best_new = new.loc[new.val_f1.idxmax()]
worst_alarm = NUMERIC.loc[NUMERIC.alarm_val.idxmin()]
above_val = NUMERIC[NUMERIC.probe_val > 0.5]
above_test = NUMERIC[NUMERIC.probe_test > 0.5]
say(f"**Новые методы не выходят в рабочую зону честной метрики.** Лучший по протоколу новый метод — "
    f"{best_new.model}: val F1 {ru(best_new.val_f1)} ± {ru(best_new.val_f1_std)}, test F1 "
    f"{ru(best_new.test_f1)} ± {ru(best_new.test_f1_std)}; его честные показатели — AUC "
    f"{ru(best_new.probe_val)} на val и {ru(best_new.probe_test)} на test, тревоги на пробнике "
    f"{percent(best_new.alarm_val, 0)} и {percent(best_new.alarm_test, 0)}. Из {len(NUMERIC)} моделей "
    f"val AUC выше 0,5 у {len(above_val)}" + (" (" + ", ".join(above_val.model) + ")" if len(above_val) else "")
    + f", test AUC выше 0,5 у {len(above_test)}" + (" (" + ", ".join(above_test.model) + ")" if len(above_test) else "")
    + f". Меньше всех тревожит на пробнике {worst_alarm.model}: {percent(worst_alarm.alarm_val, 0)} на val, "
    f"{percent(worst_alarm.alarm_test, 0)} на test — то есть почти каждое окно без дрона всё равно "
    "принимается за дрон. Классические модели ("
    + ", ".join(f"{label}: val F1 {ru(row.val_f1)}" for label, row in classical.set_index("model").iterrows())
    + ") уступают нейросетям по протоколу и так же не различают дрон и его отсутствие.")

# %% [markdown]
# ## 3. Варианты методов: по одному изменению параметров

# %%
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def paired(name, reference, column):
    """Попарная разность «вариант − метод по умолчанию» по seed: среднее и полуширина 95 %."""
    difference = (RUNS[RUNS.name == name].set_index("seed")[column]
                  - RUNS[RUNS.name == reference].set_index("seed")[column]).dropna()
    if len(difference) < 2:
        return float("nan"), float("nan")
    half = T975[len(difference) - 1] * difference.std(ddof=1) / np.sqrt(len(difference))
    return float(difference.mean()), float(half)


PARAM = {"channels": "каналы", "blocks": "блоков", "dropout": "dropout", "levels": "уровней",
         "stem_channels": "каналы входа", "dim": "ширина", "layers": "слоёв", "heads": "голов",
         "hidden": "скрытый размер", "window_norm": "нормировка окна", "width": "ширина сглаживания"}
variant_rows = []
for _, config in CONFIGS[CONFIGS.plan.str.startswith("01_")].iterrows():
    if not (SERIES.name == config["name"]).any():
        continue
    row = series_row(SERIES, config["name"])
    d_val, h_val = paired(config["name"], f"m_{config.model}", "val_f1")
    parts = [f"{PARAM.get(key, key)} {value}" for key, value in json.loads(config.model_params).items()]
    if config.mel_scale != "none":
        parts.append("нормировка по полосам")
    variant_rows.append({
        "метод": METHOD[config.model],
        "вариант": ", ".join(parts) if parts else "по умолчанию",
        "val F1": pm(row.val_f1, row.val_f1_std),
        "Δ val F1 к методу [95 %]": f"{ru(d_val)} [{ru(d_val - h_val)}; {ru(d_val + h_val)}]",
        "test F1": pm(row.test_f1, row.test_f1_std),
        "AUC внутри Salford: val / test": f"{ru(row.probe_val_roc_auc_vs_drone)} / {ru(row.probe_test_roc_auc_vs_drone)}",
        "тревоги на пробнике: val / test": f"{percent(row.probe_val_alarm_share, 0)} / {percent(row.probe_test_alarm_share, 0)}",
    })
variant_frame = pd.DataFrame(variant_rows, columns=["метод", "вариант", "val F1", "Δ val F1 к методу [95 %]",
                                                     "test F1", "AUC внутри Salford: val / test",
                                                     "тревоги на пробнике: val / test"])
show_table(variant_frame, "variants",
           "Варианты новых методов: по одному изменению к параметрам по умолчанию (среднее ± σ по 5 seed).")

if not variant_frame.empty:
    above = variant_frame[variant_frame["AUC внутри Salford: val / test"].str.split(" / ").str[0].str.replace(",", ".").astype(float) > 0.5]
    say(f"Из {len(variant_frame)} вариантов методов AUC «дрон против пробника» на val выше 0,5 "
        f"у {len(above)}"
        + (" (" + "; ".join(f"{method} — {variant}" for method, variant in zip(above.метод, above.вариант)) + ")."
           if len(above) else "."))

# %%
with open(ROOT / "reports" / "06_v4_new_methods.md", "w", encoding="utf-8") as file:
    file.write("\n\n".join(report) + "\n")
print(f"отчёт записан: reports/06_v4_new_methods.md ({len(report)} блоков)")
