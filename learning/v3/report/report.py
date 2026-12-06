# %% [markdown]
# # Отчёт по подкручиваниям трёх архитектур (пп.10–11 плана, этап v3)
#
# **Что здесь.** Этап v3 (`learning/v3/`): разбор кода v2, новый тренировальный движок, подкручивания трёх архитектур (оптимизация, регуляризация, вход, форма сети, функция потерь) и разбор того, что модели выучили на самом деле. Все числа и рисунки пересчитываются из файлов результатов этим ноутбуком; как именно считалось — в коде и выходных ячейках.
#
# **Как читать.** val и test — сплиты датасета v2 без изменений; лучшая эпоха и порог выбираются по val (протокол v2). Кроме протокольных метрик каждый прогон считает «честную» метрику — различение дрона и его отсутствия **внутри одной записи Salford** (пробник). Она и оказалась главной.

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
sys.path.insert(0, str(V3))
TABLES = ROOT / "reports" / "tables"
FIGS = ROOT / "reports" / "figures"
for folder in (TABLES, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9})

from IPython.display import Image, Markdown, display

import collect

collect.collect(V3)
RESULTS = pd.read_csv(V3 / "results" / "results.csv")
SERIES = pd.read_csv(V3 / "results" / "series.csv")
CONFIGS = pd.read_csv(V3 / "results" / "configs.csv")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


ARCH = {"1d_cnn": "1D CNN", "2d_cnn": "2D CNN", "crnn": "CRNN"}
COLOR = {"1d_cnn": "#1f77b4", "2d_cnn": "#d62728", "crnn": "#2ca02c"}
BASE = {"1d_cnn": "base_1d", "2d_cnn": "base_2d", "crnn": "base_crnn"}
SPLITS = ["val", "test"]
ENGINE_VERSION = read_json(V3 / "runs" / "base_1d" / "seed42" / "summary.json")["engine_version"]

# Текст отчёта собирается по ходу: тот же текст идёт в выходную ячейку и в md-файл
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


def md_table(frame, index=False):
    def cell(value):
        return str(value).replace("|", "\\|")

    head = ([frame.index.name or ""] if index else []) + list(frame.columns)
    lines = ["| " + " | ".join(cell(c) for c in head) + " |", "|" + "---|" * len(head)]
    for key, row in frame.iterrows():
        values = ([key] if index else []) + [row[c] for c in frame.columns]
        lines.append("| " + " | ".join(cell(v) for v in values) + " |")
    return "\n".join(lines)


def show_table(frame, name, caption, index=False):
    """Таблица: показать, сохранить в reports/tables и добавить в md-отчёт."""
    global _tab_n
    _tab_n += 1
    frame.to_csv(TABLES / f"v3_{name}.csv", index=index)
    label = f"Таблица {_tab_n}. {caption}"
    display(Markdown(md_table(frame, index=index) + f"\n\n*{label}*"))
    report.append(md_table(frame, index=index) + f"\n\n*{label}*")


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


def series_row(name):
    """Строка серии (среднее и σ по seed) по имени."""
    found = SERIES[SERIES.name == name]
    if found.empty:
        raise KeyError(f"Нет серии {name}")
    return found.iloc[0]


def runs_of(name):
    """Прогоны серии по seed."""
    return RESULTS[RESULTS.name == name]


say(f"Собрано прогонов: {len(RESULTS)}; серий с результатами: {len(SERIES)} из {len(CONFIGS)} в планах. "
    f"Версия движка — {ENGINE_VERSION}.")

# %% [markdown]
# ## 1. Условия опыта

# %%
checks = read_json(V3 / "runs" / "_checks" / "checks.json")
v2_summary = {arch: read_json(ROOT / "learning" / "v2" / "runs" / folder / "seeds_summary.json")
              for arch, folder in (("1d_cnn", "1d_cnn"), ("2d_cnn", "2d_cnn"), ("crnn", "rnn"))}

training = checks["4_training"]
check_frame = pd.DataFrame([{
    "архитектура": ARCH[arch],
    "эпох": info["epochs"],
    "макс. |Δ| train_loss": f"{info['train_loss_max_abs_diff']:.1e}",
    "макс. |Δ| val_loss": f"{info['val_loss_max_abs_diff']:.1e}",
    "макс. |Δ| вероятностей окон": f"{info['probability_max_abs_diff']:.1e}",
    "порог v2 / v3": f"{info['metrics']['threshold']['v2']:.2f} / {info['metrics']['threshold']['v3']:.2f}",
    "F1 test v2 / v3": f"{info['metrics']['test_f1']['v2']:.6f} / {info['metrics']['test_f1']['v3']:.6f}",
} for arch, info in training.items()])
show_table(check_frame, "checks_training",
           "Сверка 4: тренировальный цикл v3 в режиме совместимости против кода v2 "
           "(та же машина и среда, seed 42, 12 эпох).")

say("**Сверки с v2 пройдены все.** Список отброшенных позитивов совпадает с `learning/v2/data.py` "
    f"({', '.join(f'{split} — {count}' for split, count in checks['1_drop_list']['dropped'].items())}); "
    "чекпойнты v2 трёх архитектур загружаются в модели v3 строго и дают те же выходы; "
    f"{checks['3_mel']['maps']} карт Log-Mel, посчитанных в v3 на лету, совпадают с диском бит в бит. "
    "Обучение и оценка кодом v2 воспроизводятся точно: журнал эпох — с нулевой разницей, вероятности "
    f"окон — с расхождением не больше {max(info['probability_max_abs_diff'] for info in training.values()):.1e}. "
    "Пробник сверен с независимым покомпонентным расчётом (сверка 5: расхождение не больше "
    f"{max(case['max_abs_diff'] for case in checks['5_probe']['cases'].values()):.1e}).")

base_frame = pd.DataFrame([{
    "архитектура": ARCH[arch],
    "val F1: v3 (ПК, GPU)": pm(ours.val_f1, ours.val_f1_std),
    "val F1: v2 (ноутбук, CPU)": pm(theirs["val"]["f1"]["mean"], theirs["val"]["f1"]["std"]),
    "test F1: v3 (ПК, GPU)": pm(ours.test_f1, ours.test_f1_std),
    "test F1: v2 (ноутбук, CPU)": pm(theirs["test"]["f1"]["mean"], theirs["test"]["f1"]["std"]),
    "test ROC-AUC: v3": ru(ours.test_roc_auc),
    "test ROC-AUC: v2": ru(theirs["test"]["roc_auc"]["mean"]),
    "лучшие эпохи: v3": ", ".join(str(int(epoch)) for epoch in sorted(runs_of(BASE[arch]).best_epoch)),
} for arch, ours, theirs in ((arch, series_row(BASE[arch]), v2_summary[arch]) for arch in ARCH)])
show_table(base_frame, "base_reproduction",
           "Базовые конфигурации протокола v2 в среде v3 против чисел отчёта 04 (среднее ± σ по 5 seed).")

say("**Базы воспроизвелились в новой среде.** Протокол v2 переигран на ПК с GPU при тех же версиях "
    "пакетов, кроме сборки torch (2.15.0+cu132 вместо 2.15.0+cpu). Средние val и test F1 трёх "
    "архитектур близки к отчёту 04. Числа разных сред не смешиваются: далее всё сравнивается "
    "с сериями `base_*` этой таблицы.")

# %% [markdown]
# ## 2. Что модели выучили на самом деле: пробник

# %%
manifest = pd.read_csv(ROOT / "data_labeling" / "v2" / "dataset_manifest_v2.csv")
probe_manifest = pd.read_csv(ROOT / "data_labeling" / "v2" / "probe_salford_negatives" / "manifest.csv")
probe_manifest["event"] = probe_manifest["group_id"].str.replace("salford:", "", regex=False)

probe_frame = pd.DataFrame([{
    "архитектура": ARCH[arch],
    "тревоги на пробнике: val": percent(runs.probe_val_alarm_share.mean(), 0),
    "тревоги на пробнике: test": percent(runs.probe_test_alarm_share.mean(), 0),
    "средняя вероятность «дрон»: пробник val": ru(runs.probe_val_mean_probability.mean()),
    "средняя вероятность «дрон»: окна с дроном val": ru(np.mean([
        read_json(V3 / "runs" / BASE[arch] / f"seed{seed}" / "summary.json")["val"]["mean_probability_drone"]
        for seed in runs.seed])),
    "AUC «дрон против пробника»: val": ru(runs.probe_val_roc_auc_vs_drone.mean()),
    "AUC «дрон против пробника»: test": ru(runs.probe_test_roc_auc_vs_drone.mean()),
} for arch, runs in ((arch, runs_of(BASE[arch])) for arch in ARCH)])
show_table(probe_frame, "probe_base",
           "Базовые модели на окнах Salford без дрона (пробник, 603 окон): доля принятых за дрон и "
           "различение дрона и его отсутствия внутри одной записи (среднее по 5 seed).")

val_drone = np.flatnonzero(((manifest.split == "val") & (manifest.label == "drone")).to_numpy())
val_background = np.flatnonzero(((manifest.split == "val") & (manifest.label == "no_drone")).to_numpy())
probe_val = np.flatnonzero((probe_manifest.split == "val").to_numpy())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for ax, (arch, label) in zip(axes, ARCH.items()):
    seed_dir = V3 / "runs" / BASE[arch] / "seed42"
    scores = np.load(seed_dir / "scores.npz")
    summary = read_json(seed_dir / "summary.json")
    ax.hist(scores["p"][val_drone], bins=50, histtype="step", lw=1.5, color="#1f77b4", label="дрон (val)")
    ax.hist(scores["p"][val_background], bins=50, histtype="step", lw=1.5, color="#7f7f7f",
            label="фон ESC-50 (val)")
    ax.hist(scores["probe_p"][probe_val], bins=50, histtype="step", lw=1.5, color="#d62728",
            label="Salford без дрона (пробник, val)")
    ax.axvline(summary["threshold"], color="k", ls=":", lw=1, label="рабочий порог")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel("вероятность «дрон»")
    ax.set_title(label)
    clean_axes(ax)
axes[0].set_ylabel("окон (лог. шкала)")
axes[-1].legend(frameon=False, fontsize=8, loc="upper center")
save_show(fig, "v3_report_probe_base.png",
          "Распределение вероятности «дрон» у базовых моделей (seed 42): окна с дроном и фон val, "
          "окна Salford без дрона (пробник, val).")

base_probe = {arch: runs_of(BASE[arch]) for arch in ARCH}
say("**Все три базовые модели принимают за дрона каждое окно Salford, в котором дрона нет.** "
    "На пробнике — 603 окнах вне размеченных интервалов — доля тревог "
    + ", ".join(f"{percent(base_probe[arch].probe_val_alarm_share.mean(), 0)} у {label}"
                for label, arch in (('1D CNN', '1d_cnn'), ('2D CNN', '2d_cnn'), ('CRNN', 'crnn')))
    + f" (val); средняя вероятность «дрон» на этих окнах — от "
    f"{ru(min(runs.probe_val_mean_probability.mean() for runs in base_probe.values()))} до "
    f"{ru(max(runs.probe_val_mean_probability.mean() for runs in base_probe.values()))}. "
    "AUC «дрон против пробника» — доля пар, в которых окно с дроном оценено выше окна без дрона тех же "
    "записей, — ниже 0,5 у всех трёх моделей и на val, и на test: окна **без** дрона модель оценивает "
    "даже выше, чем окна с дроном. Значит, модели выучили не звук дрона, а характер записи Salford: в "
    "обучении все позитивы — Salford, все негативы — ESC-50, и задачу «отличить один источник записи от "
    "другого» можно решить, не глядя на дрон. Метрики val и test из раздела 1 измеряют в первую очередь "
    "именно различение источников.")

# %% [markdown]
# ## 3. Механизм: инфразвуковой гул в записях Salford

# %%
bands = pd.read_csv(V3 / "results" / "low_frequency_bands.csv")
band_columns = [column for column in bands.columns if column.startswith("median_")]
band_names = [column[len("median_"):] for column in band_columns]


def band_label(band):
    return band.replace("-", "–") + " Гц"


band_frame = pd.DataFrame({
    "группа окон": bands.group,
    **{band_label(band): [percent(value, 2) for value in bands[column]]
       for band, column in zip(band_names, band_columns)},
})
show_table(band_frame, "low_frequency_bands",
           "Медианная доля энергии секундного окна в полосах частот по группам окон "
           "(доля — энергия полосы, отнесённая к полной энергии окна).")

fig, ax = plt.subplots(figsize=(10, 3.6))
width = 0.8 / len(bands)
for position, (_, row) in enumerate(bands.iterrows()):
    ax.bar(np.arange(len(band_columns)) + position * width,
           [max(row[column], 1e-4) for column in band_columns], width,
           color=plt.cm.tab10(position % 10), edgecolor="k", lw=0.3,
           label=row["group"].replace("Salford, ", "").replace("Salford, без дрона (пробник)",
                                                                "Salford без дрона"))
ax.set_yscale("log")
ax.set_xticks(np.arange(len(band_columns)) + width * (len(bands) - 1) / 2)
ax.set_xticklabels([band_label(band) for band in band_names])
ax.set_ylabel("доля энергии, % (лог. шкала)")
ax.set_ylim(1e-3, 300)
ax.legend(frameon=False, fontsize=8, ncol=2)
clean_axes(ax)
save_show(fig, "v3_report_low_frequency.png",
          "Где сидит энергия секундного окна: медианная доля по полосам частот для записей Salford "
          "и клипов ESC-50.")


def band_value(group, band="0-20"):
    return float(bands.loc[bands.group == group, f"median_{band}"].iloc[0])


say("**Правило «есть инфразвук — значит Salford — значит дрон» решает задачу v2.** В записях Salford "
    f"медианная доля энергии окна ниже 20 Гц — {percent(band_value('Salford, дрон: пролёты'))} у пролётов "
    f"и {percent(band_value('Salford, без дрона (пробник)'))} у окон без дрона; в клипах ESC-50 — "
    f"{percent(band_value('ESC-50, фон'), 2)}. Измерительные микрофоны ловят гул и ветер ниже порога "
    "слышимости, а клипы ESC-50 записаны устройствами без этой полосы. Зависание `M3` — единственная "
    f"группа записей Salford, где инфразвука мало ({percent(band_value('Salford, дрон: зависание M3'))}): "
    "на нём и сидели пропуски отчёта 04.")

# %%
hover = pd.read_csv(V3 / "results" / "hover_mics.csv")
hover["miss_mean"] = hover[[column for column in hover.columns if column.startswith("miss_")]].mean(axis=1)
miss_columns = {"base_1d": "miss_base_1d", "base_2d": "miss_base_2d", "base_crnn": "miss_base_crnn"}

hover_events = sorted(hover.event.unique())
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (arch, label) in zip(axes, ARCH.items()):
    for position, event in enumerate(hover_events):
        part = hover[hover.event == event]
        ax.scatter(100 * part.low_share, 100 * part[miss_columns[BASE[arch]]], s=14 + part.windows / 3,
                   color=plt.cm.tab10(position), alpha=0.85, edgecolor="k", lw=0.4,
                   label=event.replace("Ed_", "").replace("_10_", " "))
    ax.set_xscale("log")
    ax.set_xlabel("доля энергии ниже 150 Гц, % (лог. шкала)")
    ax.set_title(label)
    clean_axes(ax)
axes[0].set_ylabel("пропуски, % (среднее по 5 seed)")
axes[-1].legend(frameon=False, fontsize=7, loc="upper right", title="зависание", title_fontsize=7)
save_show(fig, "v3_report_hover_mics.png",
          "Пропуски базовых моделей на зависаниях «событие × микрофон» против доли энергии ниже "
          "150 Гц: чем меньше инфразвука в записи, тем больше пропусков.")

hover_event = (hover.groupby("event")
               .agg(windows=("windows", "sum"), level_db=("level_db", "median"),
                    low_share=("low_share", "median"), miss_mean=("miss_mean", "mean"))
               .sort_values("low_share").reset_index())
hover_frame = pd.DataFrame({
    "зависание": hover_event.event.str.replace("Ed_", "", regex=False).str.replace("_10_", " ", regex=False),
    "окон": hover_event.windows.astype(int),
    "уровень, dBFS": [ru(value, 1) for value in hover_event.level_db],
    "доля энергии ниже 150 Гц": [percent(value) for value in hover_event.low_share],
    "пропуски, среднее по 3 моделям": [percent(value) for value in hover_event.miss_mean],
})
show_table(hover_frame, "hover_events",
           "События-зависания: низкочастотная энергия записи и пропуски базовых моделей (по микрофонам).")

# %% [markdown]
# ## 4. Линейная разделимость: источник против дрона

# %%
separability = pd.read_csv(V3 / "results" / "source_separability.csv")
sep_frame = pd.DataFrame({
    "представление входа": separability.representation,
    "AUC «Salford без дрона против ESC-50»": [ru(value, 4) for value in separability.auc_source_salford_vs_esc50],
    "AUC «дрон против пробника», LOSO по сериям": [ru(value) for value in separability.auc_within_salford_loso],
    "серия с наибольшим числом окон": separability.loso_biggest_series.str.replace("Ed_", "", regex=False)
    .str.replace("_10_", " ", regex=False),
    "AUC на этой серии": [ru(value) for value in separability.auc_within_salford_biggest_series],
})
show_table(sep_frame, "source_separability",
           "Логистическая регрессия на среднем и разбросе mel-полос: насколько линейно разделимы "
           "источники записи и насколько — дрон внутри Salford (модель не видит проверочную серию).")


def sep_value(representation, column):
    return float(separability.loc[separability.representation == representation, column].iloc[0])


V2_MEL = "Log-Mel v2 (дБ от максимума окна)"
say("**Источник разделим линейно и почти безошибочно, и сигнал дрона при этом тоже есть.** На признаках "
    f"протокола v2 логистическая регрессия отличает Salford без дрона от ESC-50 с AUC "
    f"{ru(sep_value(V2_MEL, 'auc_source_salford_vs_esc50'), 4)}, а дрон от его отсутствия внутри Salford "
    f"на незнакомой серии — с AUC {ru(sep_value(V2_MEL, 'auc_within_salford_loso'))}. То есть в тех же "
    "признаках сигнал дрона присутствует и переносится на серию, которой модель не видела, — модели "
    "просто не нуждаются в нём. Отсечь нижние полосы ослабляет примету источника: при fmin 300 Гц AUC "
    f"источника падает до {ru(sep_value('Log-Mel, полосы от 300 Гц', 'auc_source_salford_vs_esc50'))}, "
    f"а различение дрона внутри Salford держится ({ru(sep_value('Log-Mel, полосы от 300 Гц', 'auc_within_salford_loso'))}). "
    "«Разность кадров» убирает примету источника сильнее всего "
    f"(AUC {ru(sep_value('Разность соседних кадров', 'auc_source_salford_vs_esc50'))}), но вместе с ней "
    f"линейная модель теряет и дрон ({ru(sep_value('Разность соседних кадров', 'auc_within_salford_loso'))}).")

# %% [markdown]
# ## 5. Если дать негативы того же тракта: дрон против его отсутствия внутри Salford

# %%
within = pd.DataFrame(read_json(V3 / "runs" / "_diagnostics" / "within_salford" / "summary.json"))


def fold_label(name):
    return (name.replace("Ed_", "").replace("_10_", " ")
            .replace("серия ", "серия: ").replace("событие ", "событие: "))


within["fold"] = within["fold"].map(fold_label)
within["model"] = within["model"].replace(
    {"1d_cnn": "1D CNN", "2d_cnn": "2D CNN", "crnn": "CRNN", "logreg": "лог. регрессия"})
within["variant"] = within["variant"].replace(
    {"salford": "только Salford без дрона", "salford+esc50": "Salford без дрона + ESC-50"})
MODEL_ORDER = ["лог. регрессия", "1D CNN", "2D CNN", "CRNN"]
VARIANT_ORDER = ["только Salford без дрона", "Salford без дрона + ESC-50"]
FOLD_ORDER = list(dict.fromkeys(within["fold"]))

auc = (within.pivot_table(index=["variant", "model"], columns="fold", values="roc_auc", aggfunc="mean")
       .reindex(pd.MultiIndex.from_product([VARIANT_ORDER, MODEL_ORDER], names=["variant", "model"]))
       [FOLD_ORDER])
counts = within.groupby("fold")[["test_pos", "test_neg"]].first().loc[FOLD_ORDER]

fig, ax = plt.subplots(figsize=(11, 4.2))
image = ax.imshow(auc.to_numpy(), vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
for row in range(auc.shape[0]):
    for column in range(auc.shape[1]):
        value = auc.iat[row, column]
        ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="k" if 0.25 < value < 0.9 else "w")
ax.set_xticks(range(len(FOLD_ORDER)))
ax.set_xticklabels([f"{fold}\nдрон {int(counts.loc[fold, 'test_pos'])}, без дрона "
                    f"{int(counts.loc[fold, 'test_neg'])}" for fold in FOLD_ORDER], fontsize=7.5)
ax.set_yticks(range(len(auc)))
ax.set_yticklabels([f"{variant} · {model}" for variant, model in auc.index], fontsize=8)
fig.colorbar(image, ax=ax, fraction=0.025, label="AUC «дрон против пробника»")
save_show(fig, "v3_report_within_salford.png",
          "Различение дрона и его отсутствия внутри записей Salford на незнакомой серии или событии "
          "(среднее по seed). В обучение — только окна Salford без дрона либо они плюс фон ESC-50.")

means = (within.groupby(["variant", "model"]).roc_auc.agg(["mean", "min", "max"])
         .reindex(pd.MultiIndex.from_product([VARIANT_ORDER, MODEL_ORDER], names=["variant", "model"]))
         .reset_index())
means_frame = pd.DataFrame({
    "негативы обучения": means.variant,
    "модель": means.model,
    "средний AUC по 6 фолдам": [ru(value) for value in means["mean"]],
    "минимум": [ru(value) for value in means["min"]],
    "максимум": [ru(value) for value in means["max"]],
})
show_table(means_frame, "within_salford",
           "AUC «дрон против пробника» на незнакомой серии или событии: среднее, минимум и максимум "
           "по шести фолдам (у нейросетей — среднее по 3 seed).")


def within_mean(variant, model):
    return float(means.set_index(["variant", "model"]).loc[(variant, model), "mean"])


best_variant, best_model = max(((variant, model) for variant in VARIANT_ORDER for model in MODEL_ORDER),
                               key=lambda pair: within_mean(*pair))
say("**Дрон выучивается, когда негативы взяты из того же тракта.** Диагностика (`diagnostics/within_salford.py`) "
    "меняет только состав обучения: позитивы — окна с дроном, негативы — окна без дрона тех же записей "
    "Salford; проверка — серия или событие, которых модель не видела; события test не участвуют. Когда "
    f"негативы только Salford, лучший результат у пары «{best_variant} · {best_model}» — "
    f"{ru(within_mean(best_variant, best_model))}; у 2D CNN, CRNN и логистической регрессии — около "
    f"{ru(np.mean([within_mean(VARIANT_ORDER[0], model) for model in ('2D CNN', 'CRNN', 'лог. регрессия')]))}. "
    "Это тот же сигнал, что в разделе 4: он есть в признаках и переносится на незнакомую серию. Если к "
    "негативам Salford добавить фон ESC-50 (279 окон против 3116, с равным суммарным весом групп), "
    "различение падает: средний AUC "
    + ", ".join(f"{ru(within_mean(VARIANT_ORDER[1], model))} у {model.lower()}"
                for model in MODEL_ORDER[1:])
    + ". При доступном правиле «инфразвук = дрон» модели предпочитают его, и горстка негативов того же "
    "тракта этого не перебивает. Сырая волна (1D CNN) хуже прочих и с негативами Salford: внутри одной "
    "записи инфразвук указывает не туда — у окон без дрона его даже больше.\n\n"
    "*Оговорки.* Это диагностический прогон, а не новый протокол: манифест и сплит не менялись. Метка "
    "«без дрона» перенесена с микрофона M5; окон без дрона мало (252, 9 и 18 на серию train+val), поэтому "
    "фолды с малым числом окон шумные, и опираться стоит на серию и события `3p F15`.")

# %% [markdown]
# ## 6. Подкручивания: один фактор за раз
#
# Каждый план меняет один фактор относительно базовой конфигурации протокола v2. Разности с базой считаются попарно — по тем же seed; интервал 95 % — по распределению Стьюдента. Test показан там же, но для выбора не используется. Вместе с протокольными метрами каждая строка несёт «честные»: AUC «дрон против пробника» и долю тревог на пробнике (val).

# %%
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
PARAM_NAMES = {"dropout": "dropout", "norm": "нормировка", "hidden": "GRU", "bidirectional": "двунаправленная",
               "rnn_layers": "слоёв GRU", "pool_kind": "пулинг", "head": "голова"}


def arch_of(name):
    return SERIES.loc[SERIES.name == name, "model"].iloc[0]


def config_of(name):
    return CONFIGS.loc[CONFIGS.name == name].iloc[0]


def paired(name, column):
    """Разность «серия − её база» по seed (попарно): среднее и полуширина интервала 95 %."""
    variant = runs_of(name).set_index("seed")[column]
    base = runs_of(BASE[arch_of(name)]).set_index("seed")[column]
    difference = (variant - base).dropna()
    count = len(difference)
    half = T975[count - 1] * difference.std(ddof=1) / np.sqrt(count) if count > 1 else float("nan")
    return float(difference.mean()), float(half)


def plan_series(prefix):
    return [name for name in CONFIGS.loc[CONFIGS.plan.str.startswith(prefix), "name"]
            if (SERIES.name == name).any()]


def describe(config):
    """Что именно отличается у варианта от базовой конфигурации — из его параметров."""
    parts = []
    if config.optimizer == "adamw":
        parts.append(f"AdamW, wd {config.weight_decay:g}")
    elif config.optimizer == "sgd":
        parts.append(f"SGD, lr {config.lr:g}")
    elif config.lr != 0.001:
        parts.append(f"lr {config.lr:g}")
    if config.batch_size != 32:
        parts.append(f"батч {int(config.batch_size)}")
    if config.schedule != "none":
        parts.append(f"{config.schedule}, {int(config.epochs)} эпох")
    elif config.epochs != 12:
        parts.append(f"{int(config.epochs)} эпох" + (f", ранняя остановка ({int(config.patience)})"
                                                     if config.patience else ""))
    if config.label_smoothing:
        parts.append(f"сглаживание меток {config.label_smoothing:g}")
    if config.select_by != "val_loss":
        parts.append("эпоха по val AUC")
    if config.loss != "bce":
        parts.append("все позитивы, вес класса")
    for key, value in json.loads(config.model_params).items():
        if key in ("channels", "kernels", "strides", "paddings", "pools"):
            parts.append(f"{ {'channels': 'каналы', 'kernels': 'ядра', 'strides': 'шаги', 'paddings': 'отступы', 'pools': 'пулинг'}[key] } "
                         f"{'-'.join(str(item) for item in value)}")
        else:
            parts.append(f"{PARAM_NAMES.get(key, key)} {value}")
    if config.wave_norm != "none":
        parts.append(f"волна: нормировка {config.wave_norm}")
    if not pd.isna(config.wave_highpass_hz):
        parts.append(f"волна: фильтр ВЧ {int(config.wave_highpass_hz)} Гц")
    mel = []
    if config.mel_n_fft != 1024 or config.mel_hop != 512:
        mel.append(f"n_fft {int(config.mel_n_fft)}, шаг {int(config.mel_hop)}")
    if config.mel_n_mels != 64:
        mel.append(f"{int(config.mel_n_mels)} полос")
    if config.mel_fmin:
        mel.append(f"fmin {int(config.mel_fmin)} Гц")
    if config.mel_db_ref != "max":
        mel.append("абсолютные дБ")
    if config.mel_pcen:
        mel.append("PCEN")
    if config.mel_scale != "none":
        mel.append("нормировка " + ("скаляр" if config.mel_scale == "global" else "по полосам"))
    if mel:
        parts.append("mel: " + ", ".join(mel))
    return "; ".join(parts) if parts else "база"


def experiment(prefix):
    rows = []
    for name in plan_series(prefix):
        row = series_row(name)
        d_val, h_val = paired(name, "val_f1")
        d_test, h_test = paired(name, "test_f1")
        rows.append({
            "name": name,
            "архитектура": ARCH[arch_of(name)],
            "вариант": describe(config_of(name)),
            "val F1": pm(row.val_f1, row.val_f1_std),
            "Δ val F1 [95 %]": f"{ru(d_val)} [{ru(d_val - h_val)}; {ru(d_val + h_val)}]",
            "test F1": pm(row.test_f1, row.test_f1_std),
            "Δ test F1 [95 %]": f"{ru(d_test)} [{ru(d_test - h_test)}; {ru(d_test + h_test)}]",
            "AUC внутри Salford, val": ru(row.probe_val_roc_auc_vs_drone),
            "тревоги на пробнике, val": percent(row.probe_val_alarm_share, 0),
            "AUC внутри Salford, test": ru(row.probe_test_roc_auc_vs_drone),
            "тревоги на пробнике, test": percent(row.probe_test_alarm_share, 0),
            "_d_val": d_val, "_h_val": h_val, "_d_test": d_test,
            "_auc": float(row.probe_val_roc_auc_vs_drone), "_alarm": float(row.probe_val_alarm_share),
        })
    # Нет исполненных серий — пустая таблица с теми же столбцами (раздел сообщит, что план не исполнен)
    return pd.DataFrame(rows, columns=list(rows[0]) if rows else None)


def experiment_figure(frame, filename, caption):
    tallest = frame["архитектура"].value_counts().max()
    fig, axes = plt.subplots(1, 3, figsize=(13, max(3.2, 0.28 * tallest + 1.4)))
    for ax, (arch, label) in zip(axes, ARCH.items()):
        part = frame[frame["архитектура"] == label].sort_values("_d_val")
        position = np.arange(len(part))
        ax.barh(position, part._d_val, xerr=part._h_val, color=COLOR[arch], alpha=0.85, height=0.6,
                error_kw={"lw": 0.8, "capsize": 2, "ecolor": "k"})
        ax.scatter(part._d_test, position, color="k", s=10, zorder=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(position)
        ax.set_yticklabels(part["вариант"], fontsize=7.5)
        ax.set_title(label)
        ax.set_xlabel("Δ F1 к базе: val (усы — 95 %), точки — test")
        clean_axes(ax)
    fig.tight_layout()
    save_show(fig, filename, caption)


def experiment_section(prefix, slug, what, caption):
    frame = experiment(prefix)
    say(f"### {what}")
    if frame.empty or "архитектура" not in frame.columns:   # план ещё не исполнен
        say("*Результатов пока нет: план не исполнен.*")
        return frame
    shown = [column for column in frame.columns if not column.startswith("_") and column != "name"]
    show_table(frame[shown], slug, caption)
    experiment_figure(frame, f"v3_report_{slug}.png",
                      f"{caption.strip('.')} — изменение F1 к базовой конфигурации той же архитектуры.")
    for arch, label in ARCH.items():
        part = frame[frame["архитектура"] == label]
        if part.empty:
            continue
        best = part.loc[part._d_val.idxmax()]
        worst = part.loc[part._d_val.idxmin()]
        gains = part[part._d_val - part._h_val > 0]
        losses = part[part._d_val + part._h_val < 0]
        base_row = series_row(BASE[arch])
        say(f"**{label}.** Лучший по val вариант — «{best['вариант']}»: Δ val F1 {ru(best._d_val)} "
            f"[{ru(best._d_val - best._h_val)}; {ru(best._d_val + best._h_val)}], test F1 "
            f"{best['test F1']} против {pm(base_row.test_f1, base_row.test_f1_std)} у базы. Худший — "
            f"«{worst['вариант']}»: Δ val F1 {ru(worst._d_val)}. Интервал 95 % не накрывает ноль у "
            f"{len(gains)} вариантов в плюс и у {len(losses)} в минус из {len(part)}. «Честные» метрики: "
            f"AUC «дрон против пробника» на val лежит от {ru(part._auc.min())} до {ru(part._auc.max())} "
            f"(у базы {ru(base_row.probe_val_roc_auc_vs_drone)}), доля тревог на пробнике — от "
            f"{100 * part._alarm.min():.0f} % до {100 * part._alarm.max():.0f} %.")
    return frame


optimization = experiment_section("01_", "e1_optimization", "E1. Оптимизация",
                                  "План E1: скорость обучения, оптимизатор, размер батча, бюджет эпох и "
                                  "расписание lr — по одному изменению к базе.")


regularization = experiment_section("02_", "e2_regularization", "E2. Регуляризация",
                                    "План E2: dropout, сглаживание меток, нормировка слоёв — по одному "
                                    "изменению к базе.")
input_stage = experiment_section("03_", "e3_input", "E3. Вход",
                                 "План E3: громкость и низкие частоты сырой волны; параметры спектрограммы "
                                 "и нормировка Log-Mel — по одному изменению к базе.")
shape = experiment_section("04_", "e4_shape", "E4. Форма сети",
                           "План E4: ширина, ядра, глубина, пулинг и голова — по одному изменению к базе.")
loss_select = experiment_section("05_", "e5_loss_select", "E5–E6. Состав train и правило выбора эпохи",
                                 "План E5–E6: все позитивы train с весом класса вместо отброса; лучшая эпоха "
                                 "по val ROC-AUC вместо val_loss.")

# %% [markdown]
# ## 7. Всё вместе: протокольная и «честная» метрики

# %%
STAGE_ONE_PREFIXES = ("01_", "02_", "03_", "04_", "05_")
TUNED = SERIES[SERIES.plan.str[:3].isin(STAGE_ONE_PREFIXES + ("06_", "07_"))].copy()

fig, ax = plt.subplots(figsize=(9.5, 5.2))
for arch, label in ARCH.items():
    part = TUNED[TUNED.model == arch]
    base = series_row(BASE[arch])
    ax.scatter(part.val_f1, part.probe_val_roc_auc_vs_drone, s=20, color=COLOR[arch], alpha=0.8,
               edgecolor="none", label=f"{label}: подкручивания ({len(part)})")
    ax.scatter([base.val_f1], [base.probe_val_roc_auc_vs_drone], s=120, marker="s", color=COLOR[arch],
               edgecolor="k", lw=0.8, zorder=3, label=f"{label}: база")
ax.axhline(0.5, color="k", ls="--", lw=0.9)
ax.text(TUNED.val_f1.min(), 0.505, "случайное различение (AUC 0,5)", ha="left", va="bottom", fontsize=8)
ax.set_xlabel("val F1 — метрика протокола (дрон против фона ESC-50)")
ax.set_ylabel("AUC «дрон против пробника», val — честная метрика")
ax.set_ylim(0, max(0.75, TUNED.probe_val_roc_auc_vs_drone.max() + 0.05))
ax.legend(frameon=False, fontsize=8, loc="lower left")
clean_axes(ax)
save_show(fig, "v3_report_protocol_vs_honest.png",
          "Каждая точка — одна серия (среднее по 5 seed): метрика протокола по горизонтали, честная "
          "метрика по вертикали. Квадраты — базовые конфигурации.")

correlation = float(np.corrcoef(TUNED.val_f1, TUNED.probe_val_roc_auc_vs_drone)[0, 1])
best_honest = TUNED.loc[TUNED.probe_val_roc_auc_vs_drone.idxmax()]
above_half = TUNED[TUNED.probe_val_roc_auc_vs_drone > 0.5]
least_alarms = TUNED.loc[TUNED.probe_val_alarm_share.idxmin()]
say(f"**Подкручивания двигают протокольную метрику и не выводят модели в рабочую зону честной.** "
    f"На рисунке {len(TUNED)} серий: базы, одиночные варианты и комбинации стадии 2. Связь двух метрик "
    f"слабая (коэффициент корреляции Пирсона {ru(correlation, 2)}): val F1 меняется от "
    f"{ru(TUNED.val_f1.min())} до {ru(TUNED.val_f1.max())}, а честная метрика остаётся ниже случайной "
    f"почти везде. Лучший по честной метрике вариант — «{best_honest['name']}» "
    f"({ARCH[best_honest.model]}): AUC {ru(best_honest.probe_val_roc_auc_vs_drone)} на val и "
    f"{ru(best_honest.probe_test_roc_auc_vs_drone)} на test при val F1 {ru(best_honest.val_f1)}. "
    f"Вариантов с AUC выше 0,5 на val — {len(above_half)} из {len(TUNED)}"
    + ("" if above_half.empty else " (" + ", ".join(
        f"«{row['name']}» — {ru(row.probe_val_roc_auc_vs_drone)}"
        for _, row in above_half.iterrows()) + ")")
    + f". Меньше всего тревог на пробнике у «{least_alarms['name']}»: "
    f"{percent(least_alarms.probe_val_alarm_share)} на val и "
    f"{percent(least_alarms.probe_test_alarm_share)} на test.")
if above_half.empty:
    say("**Ни одна из испытанных конфигураций не различает окно с дроном и окно без дрона внутри "
        "записи Salford лучше случайного.** Улучшения протокольного F1 — это улучшения различения "
        "источников записи (Salford против ESC-50), а не обнаружения дрона.")

# %% [markdown]
# ## 8. Стадия 2: комбинации оправдавшихся факторов
#
# Правило отбора записано до запуска (`learning/v3/experiments/stage2.py`, результат отбора — `results/stage2_selection.json`): в комбинацию попадает лучший вариант каждого семейства, значимо (по val, интервал 95 %) превосходящий базу; комбинации — все пары и все вместе. Дорожка «протокол» отбирает по val F1, дорожка «честная» — по AUC «дрон против пробника» на val.

# %%
sys.path.insert(0, str(V3 / "experiments"))
import stage2 as stage2_module  # noqa: E402

selection = read_json(V3 / "results" / "stage2_selection.json")
TRACK_TITLE = {"protocol": "протокол: val F1", "honest": "честная: AUC на val"}
winner_rows = []
for track, architectures in selection["tracks"].items():
    for arch, families in architectures.items():
        for family, stats in families.items():
            winner_rows.append({
                "дорожка": TRACK_TITLE[track],
                "архитектура": ARCH[arch],
                "семейство": family,
                "вариант": describe(config_of(stats["name"])),
                "прирост к базе [95 %]": f"{stats['mean']:+.3f} [{stats['mean'] - stats['half']:+.3f}; "
                                         f"{stats['mean'] + stats['half']:+.3f}]",
            })
winner_frame = pd.DataFrame(winner_rows, columns=["дорожка", "архитектура", "семейство", "вариант",
                                                    "прирост к базе [95 %]"])
show_table(winner_frame, "stage2_winners",
           "Победители стадии 1 по правилу стадии 2: лучший в своём семействе вариант, значимо лучший "
           "базы по val (попарная разность по 5 seed, интервал 95 %).")

stage_two = TUNED[TUNED.plan.str.startswith(("06_", "07_"))].copy()


def paired_between(name, reference, column):
    """Попарная разность двух серий по seed: среднее и полуширина интервала 95 %."""
    difference = (runs_of(name).set_index("seed")[column]
                  - runs_of(reference).set_index("seed")[column]).dropna()
    if len(difference) < 2:
        return float("nan"), float("nan")
    half = T975[len(difference) - 1] * difference.std(ddof=1) / np.sqrt(len(difference))
    return float(difference.mean()), float(half)


combination_rows = []
for _, row in stage_two.iterrows():
    d_val, h_val = paired(row["name"], "val_f1")
    combination_rows.append({
        "name": row["name"],
        "дорожка": TRACK_TITLE["protocol" if row["name"].startswith("s2p_") else "honest"],
        "архитектура": ARCH[row.model],
        "комбинация": describe(config_of(row["name"])),
        "val F1": pm(row.val_f1, row.val_f1_std),
        "test F1": pm(row.test_f1, row.test_f1_std),
        "Δ val F1 к базе [95 %]": f"{ru(d_val)} [{ru(d_val - h_val)}; {ru(d_val + h_val)}]",
        "AUC внутри Salford: val / test": f"{ru(row.probe_val_roc_auc_vs_drone)} / "
                                          f"{ru(row.probe_test_roc_auc_vs_drone)}",
        "тревоги на пробнике: val / test": f"{100 * row.probe_val_alarm_share:.0f} % / "
                                           f"{100 * row.probe_test_alarm_share:.0f} %",
    })
show_table(pd.DataFrame(combination_rows, columns=["name", "дорожка", "архитектура", "комбинация", "val F1",
                                                   "test F1", "Δ val F1 к базе [95 %]",
                                                   "AUC внутри Salford: val / test",
                                                   "тревоги на пробнике: val / test"]),
           "stage2_combinations", "Комбинации стадии 2 (среднее ± σ по 5 seed).")

# Критерий K1: даёт ли вторая ступень вокруг лучшей одиночной конфигурации значимый прирост.
k1_rows = []
for arch in ARCH:
    singles = TUNED[(TUNED.model == arch) & TUNED.plan.str[:3].isin(STAGE_ONE_PREFIXES)]
    best_single = singles.loc[singles.val_f1.idxmax(), "name"]   # idxmax даёт метку индекса, а нужно имя серии
    label = config_of(best_single)["name"].split("_", 2)[2]
    around = [name for name in stage_two[stage_two.model == arch].name
              if name.startswith("s2p_") and label in name.split("_", 2)[2].split("__")]
    best_around = max(around, key=lambda name: series_row(name).val_f1) if around else None
    if best_around is not None:
        d_val, h_val = paired_between(best_around, best_single, "val_f1")
        saturated = d_val < 0.010 or d_val - h_val <= 0 <= d_val + h_val
        verdict = "насыщение" if saturated else "прирост есть"
    else:
        d_val = h_val = float("nan")
        verdict = "насыщение: комбинировать не с чем"
    k1_rows.append({"архитектура": ARCH[arch],
                    "лучшая одиночная": describe(config_of(best_single)) or best_single,
                    "лучшая комбинация с ней": describe(config_of(best_around)) if best_around else "—",
                    "Δ val F1 [95 %]": (f"{ru(d_val)} [{ru(d_val - h_val)}; {ru(d_val + h_val)}]"
                                        if best_around else "—"),
                    "K1": verdict})
k1_frame = pd.DataFrame(k1_rows)
show_table(k1_frame, "k1_saturation",
           "Критерий K1 (насыщение настроек): прирост лучшей комбинации стадии 2 над лучшей одиночной "
           "конфигурацией той же архитектуры, попарно по seed.")

# %% [markdown]
# ## 9. Кандидаты для этапа v5
#
# По каждой архитектуре — три конфигурации: база, лучшая по протоколу (val F1) и лучшая по честной метрике (AUC на val). Отбор — только по val, среди баз, одиночных вариантов и комбинаций своей дорожки. Этап v5 (`learning/v5/`) дообучает их на десяти свежих seed, которых не было ни в одном свипе, и проверяет пределы данных.

# %%
candidates = stage2_module.final_candidates()
candidate_rows = []
for name, entry in candidates.items():
    source = entry["series"]
    if (SERIES.name == source).any():
        row = series_row(source)
        candidate_rows.append({
            "кандидат": name,
            "серия свипа": source,
            "конфигурация": describe(config_of(source)),
            "val F1": pm(row.val_f1, row.val_f1_std),
            "test F1": pm(row.test_f1, row.test_f1_std),
            "AUC внутри Salford: val / test": f"{ru(row.probe_val_roc_auc_vs_drone)} / "
                                              f"{ru(row.probe_test_roc_auc_vs_drone)}",
            "тревоги на пробнике: val / test": f"{100 * row.probe_val_alarm_share:.0f} % / "
                                               f"{100 * row.probe_test_alarm_share:.0f} %",
        })
show_table(pd.DataFrame(candidate_rows), "v5_candidates",
           "Кандидаты этапа v5 и их показатели в свипах (среднее ± σ по 5 seed).")

# %%
with open(ROOT / "reports" / "05_v3_tuning_report.md", "w", encoding="utf-8") as file:
    file.write("\n\n".join(report) + "\n")
print(f"отчёт записан: reports/05_v3_tuning_report.md ({len(report)} блоков)")
