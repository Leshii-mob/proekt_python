"""Графики ЛР6 (§§ 4, 6–8, 11) для ноутбука и пакетного отчёта."""

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import seaborn as sns
import pandas as pd

from .prep import outlier_flags

BLUE, GREEN, RED = "#23588b", "#007669", "#ac452b"
LABELS = {"total_sqft": "Площадь", "rooms": "Комнаты", "bath": "Ванные",
          "balcony": "Балконы", "price": "Цена"}


def correlations(train):
    """Ранговая связь на известных попарно значениях до импутации."""
    return train[list(LABELS)].corr(method="spearman").rename(index=LABELS, columns=LABELS)


def plot(name, raw, train):
    """Построить одну фигуру. Для анализа связей используем только train."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=1.02)
    fig, ax = plt.subplots(figsize=(8.6, 4.3), layout="constrained")
    order = train["area_type"].value_counts().loc[lambda s: s > 0].index.tolist()
    note = f"Число объявлений в обучающей выборке — {len(train):,}".replace(",", " ")
    if name == "01_missing":
        s = raw.isna().sum().sort_values()
        s = s[s > 0]
        if len(s):
            bars = ax.barh(s.index, 100 * s / len(raw), color=BLUE)
            labels = [f"{v:,}  ({100*v/len(raw):.2f} %)".replace(",", " ") for v in s]
            ax.bar_label(bars, labels=labels, padding=5, fontsize=10)
            ax.set_xlim(0, 100 * s.max() / len(raw) * 1.34)
        else:
            ax.text(.5, .5, "Пропусков нет", ha="center", transform=ax.transAxes)
        ax.set_xlabel("Доля строк с пропуском, %")
        title = "Пропуски в исходных столбцах"
        note = f"Строк в исходном файле до удаления повторов — {len(raw):,}".replace(",", " ")
    elif name == "02_price":
        sns.histplot(data=train, x="price", bins=38, log_scale=True, color=BLUE, ax=ax)
        median = train.price.median()
        ax.axvline(median, color=RED, linestyle="--", label=f"Медиана {median:g}")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.legend()
        ax.set(xlabel="Цена, единицы price (логарифмическая шкала)", ylabel="Число объявлений")
        title = "Распределение цен"
    elif name == "03_types":
        sns.countplot(data=train, y="area_type", order=order, color=GREEN, ax=ax)
        ax.bar_label(ax.containers[0], padding=5)
        ax.margins(x=.16)
        ax.set(xlabel="Число объявлений", ylabel="")
        title = "Какие типы площади встречаются чаще"
    elif name == "04_area_price":
        known = train.dropna(subset=["total_sqft", "price"])
        if len(known):
            sns.scatterplot(data=known, x="total_sqft", y="price", s=12, alpha=.24,
                            color=BLUE, linewidth=0, ax=ax)
            ax.set(xscale="log", yscale="log")
            for axis in [ax.xaxis, ax.yaxis]:
                axis.set_major_formatter(ScalarFormatter())
        else:
            ax.text(.5, .5, "Нет известных площадей", ha="center", transform=ax.transAxes)
        ax.set(xlabel="Площадь, кв. футы", ylabel="Цена, единицы price")
        note = f"Полных пар в train — {len(known):,}. Обе шкалы логарифмические".replace(",", " ")
        title = "Как связаны площадь и цена"
    elif name == "05_correlations":
        corr = correlations(train)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0,
                    vmin=-1, vmax=1, linewidths=1, ax=ax, cbar_kws={"label": "ρ"})
        ax.tick_params(axis="both", labelrotation=0)
        title = "Корреляции Спирмена"
        note = "Для каждой пары взяты строки train, где известны оба значения"
    elif name == "06_box":
        sns.boxplot(data=train, x="price", y="area_type", order=order, color="#8dcac1",
                    fliersize=2, linewidth=1.1, ax=ax)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set(xlabel="Цена, единицы price (логарифмическая шкала)", ylabel="")
        title = "Разброс цен по типу площади"
    elif name == "07_outliers":
        counts = pd.DataFrame({LABELS[c]: outlier_flags(train[c]).sum()
                               for c in ["total_sqft", "price"]}).T
        counts.columns = ["Правило 1,5 IQR", "|z| > 3"]
        counts.plot.barh(ax=ax, color=[BLUE, GREEN], width=.72)
        for bars in ax.containers:
            ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(1, counts.max().max() * 1.22))
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, ncol=2)
        ax.set_xlabel("Число отмеченных наблюдений")
        title = "Сколько значений выделяет каждый метод"
        note = "Оба метода могут отметить одни и те же строки обучающей выборки"
    else:
        raise KeyError(name)
    fig.suptitle(title, x=.015, ha="left", fontsize=15, fontweight="bold", color="#16334e")
    fig.supxlabel(note, x=.015, ha="left", fontsize=9, color="#495d70")
    if name != "05_correlations":
        sns.despine(ax=ax)
        ax.grid(alpha=.22)
    return fig


PLOTS = ("01_missing", "02_price", "03_types", "04_area_price",
         "05_correlations", "06_box", "07_outliers")

