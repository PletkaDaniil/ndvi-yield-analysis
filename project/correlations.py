import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from analysis_utils import (
    COUNTRIES,
    COUNTRY_LABELS,
    CROPS,
    CROP_LABELS,
    DEV_PREDICTORS,
    RAW_PREDICTORS,
    YIELD_DEV_PCT,
    YIELD_RAW,
    iter_groups,
    load_dataset,
    save_figure,
    save_table,
    setup_style,
)

# N = сколько раз мы будем пересчитывать корреляцию при разных наборах данных
# (чем больше, тем точнее пограничные значения, но дольше считается)
N = 500
SEED = 42

# короткие названия факторов для таблиц и графиков
FACTOR_NAMES = {
    "ndvi_dev": "NDVI",
    "prec_dev": "Осадки",
    "tavg_dev": "Температура",
}

# как делим регионы на группы по их обычным условиям:
# (фактор, колонка с нормой региона, названия трех групп)
CLIMATE_SPLITS = [
    ("prec_dev", "prec_sum", ["Сухие", "Средние", "Влажные"]),
    ("tavg_dev", "tavg_mean", ["Прохладные", "Средние", "Теплые"]),
]


# --------------------------------------------------
# Корреляция
# --------------------------------------------------


def spearman_with_target(
    target: np.ndarray,
    predictors: np.ndarray,
) -> np.ndarray:
    """
        Рассчитывает корреляцию Спирмена между целевой переменной
        и каждым предиктором
    """
    correlations = [
        spearmanr(target, predictors[:, i]).statistic
        for i in range(predictors.shape[1])
    ]

    return np.array(correlations)


def bootstrap_by_year(
    part: pd.DataFrame,
    target: str,
    predictors: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
        Оцениваем доверительные интервалы (~95%) для корреляций Спирмена
        с помощью бутстрэпа по годам.

        На каждом повторении случайно выбираем столько же лет, сколько было
        в исходных данных, с возвращением. Например, из [2018, 2019, 2020]
        можем получить [2018, 2018, 2020]. Затем объединяем все региональные
        наблюдения выбранных лет и заново рассчитываем корреляции.

        Важно выбирать именно годы, а не отдельные строки, потому что
        погодные условия в соседних регионах одного года могут быть похожими,
        поэтому их нельзя считать полностью независимыми наблюдениями.
        Если случайно выбирать строки, не учитывая эту зависимость,
        доверительные интервалы могут получиться искусственно узкими.

        После всех повторений получаем распределение коэффициентов корреляции
        и возвращаем его 2,5-й и 97,5-й процентили в качестве нижней
        и верхней границ (как раз выйдет ~95%).
    """
    rng = np.random.default_rng(SEED)

    # для каждого года заранее готовим целевую переменную и предикторы
    by_year = {
        year: (group[target].to_numpy(), group[predictors].to_numpy())
        for year, group in part.groupby("year")
    }
    years = np.array(list(by_year.keys()))

    results = np.empty((N, len(predictors)))
    for i in range(N):
        chosen = rng.choice(years, size=len(years), replace=True)
        y = np.concatenate([by_year[year][0] for year in chosen])
        x = np.concatenate([by_year[year][1] for year in chosen])

        # пересчитываем корреляцию между урожайностью и каждым фактором
        results[i] = spearman_with_target(y, x)

    # определяем нижние и верхние границы доверительных интервалов
    low, high = np.percentile(results, [2.5, 97.5], axis=0)
    return low, high


def strength_label(
    value: float
) -> str:
    """
        Переводим числовое значение коэффициента корреляции 
        в словесную оценку силы связи (границы условные)
    """
    if np.isnan(value):
        return "не рассчитана"
    size = abs(value)
    if size < 0.1:
        return "практически нет"
    if size < 0.3:
        return "слабая"
    if size < 0.5:
        return "умеренная"
    return "сильная"


# --------------------------------------------------
# Основной корреляционный анализ
# --------------------------------------------------


def compute_main_results(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Считываем корреляцию между отклонением 
        урожайности и отклонениями NDVI, осадков и температуры 
        отдельно для каждой пары "страна - культура"
    """
    rows = []
    
    # перебираем наши страны и культуры
    for country, crop, part in iter_groups(df):
        rho = spearman_with_target(
            part[YIELD_DEV_PCT].to_numpy(),
            part[DEV_PREDICTORS].to_numpy(),
        )
        low, high = bootstrap_by_year(part, YIELD_DEV_PCT, DEV_PREDICTORS)

        for index, column in enumerate(DEV_PREDICTORS):
            rows.append({
                "country": country,
                "crop": crop,
                "predictor": column,
                "rho": rho[index],
                "low": low[index],
                "high": high[index],
                "n": len(part),
            })
    return pd.DataFrame(rows)


def format_main_table(
    results: pd.DataFrame
) -> pd.DataFrame:
    """
        Оформляем результаты для отчета
    """
    table = pd.DataFrame({
        "Страна": results["country"].map(COUNTRY_LABELS),
        "Культура": results["crop"].map(CROP_LABELS),
        "Фактор": results["predictor"].map(FACTOR_NAMES),
        "Коэф. Спирмена": results["rho"],
        "Нижняя граница": results["low"],
        "Верхняя граница": results["high"],
        "Наблюдений": results["n"],
        "Сила связи": results["rho"].map(strength_label),
    })
    return table.round(3)


# --------------------------------------------------
# Корреляция на исходных значениях и отклонениях
# --------------------------------------------------


def build_raw_vs_deviation_table(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Сравниваем корреляции на исходных значениях и отклонениях от нормы региона

        Например, в одном регионе обычно теплее и урожайность выше, чем в другом.
        Из-за этого на исходных данных может появиться связь между температурой
        и урожайностью. Отклонения позволяют посмотреть, связаны ли изменения
        температуры и урожайности относительно обычного уровня внутри региона.
    """
    rows = []
    for country, crop, part in iter_groups(df):
        raw = spearman_with_target(
            part[YIELD_RAW].to_numpy(),
            part[RAW_PREDICTORS].to_numpy(),
        )
        dev = spearman_with_target(
            part[YIELD_DEV_PCT].to_numpy(),
            part[DEV_PREDICTORS].to_numpy(),
        )
        for index, dev_column in enumerate(DEV_PREDICTORS):
            rows.append({
                "Страна": COUNTRY_LABELS[country],
                "Культура": CROP_LABELS[crop],
                "Фактор": FACTOR_NAMES[dev_column],
                "Сырые значения": raw[index],
                "Отклонения от нормы региона": dev[index],
            })
    return pd.DataFrame(rows).round(3)


# --------------------------------------------------
# Группы регионов по климату
# --------------------------------------------------


def assign_climate_group(
    part: pd.DataFrame,
    norm_column: str,
    labels: list[str],
) -> pd.Series:
    """
        Сравниваем регионы страны по среднему значению показателя за все годы.
        Например, по количеству осадков выделяем регионы, где обычно больше
        или меньше осадков относительно остальных регионов страны.

        При этом каждый регион относится к одной группе, независимо от года.
    """
    region_norm = part.groupby("adm_id")[norm_column].mean()
    ranks = region_norm.rank(method="first")
    group = pd.qcut(ranks, 3, labels=labels)
    return part["adm_id"].map(group).astype(str)


def compute_climate_results(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Считаем корреляцию между погодой и урожайностью отдельно для групп регионов
        с разными климатическими условиями.

        Например, проверяем, сильнее ли связаны осадки с урожайностью
        в регионах, где обычно сухо, чем в регионах, где обычно много осадков.

        Объединяем несколько регионов в одну группу, потому что для отдельного
        региона у нас мало наблюдений и корреляция может получиться ненадёжной.
    """
    rows = []
    for country, crop, part in iter_groups(df):
        for factor, norm_column, labels in CLIMATE_SPLITS:
            groups = assign_climate_group(part, norm_column, labels)

            for label in labels:
                subset = part[groups == label]
                rho = spearman_with_target(
                    subset[YIELD_DEV_PCT].to_numpy(),
                    subset[[factor]].to_numpy(),
                )[0]
                low, high = bootstrap_by_year(subset, YIELD_DEV_PCT, [factor])

                rows.append({
                    "country": country,
                    "crop": crop,
                    "factor": factor,
                    "group": label,
                    "rho": rho,
                    "low": low[0],
                    "high": high[0],
                    "regions": subset["adm_id"].nunique(),
                    "n": len(subset),
                })
    return pd.DataFrame(rows)


def format_climate_table(
    results: pd.DataFrame
) -> pd.DataFrame:
    """
        Оформляем таблицу по климатическим группам для отчета
    """
    table = pd.DataFrame({
        "Страна": results["country"].map(COUNTRY_LABELS),
        "Культура": results["crop"].map(CROP_LABELS),
        "Фактор": results["factor"].map(FACTOR_NAMES),
        "Группа регионов": results["group"],
        "Коэф. Спирмена": results["rho"],
        "Нижняя граница": results["low"],
        "Верхняя граница": results["high"],
        "Регионов": results["regions"],
        "Наблюдений": results["n"],
    })
    return table.round(3)


# --------------------------------------------------
# Рисунки
# --------------------------------------------------


def figure_main_correlations(
    results: pd.DataFrame
) -> None:
    """
        Показываем корреляции NDVI, осадков и температуры с урожайностью
        для разных стран и культур.

        Точки обозначают коэффициенты Спирмена, а линии - доверительные
        интервалы. Если интервал пересекает ноль, связь нельзя считать
        статистически значимой на соответствующем уровне.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    colors = dict(zip(CROPS, sns.color_palette()[:2]))
    offsets = {CROPS[0]: -0.12, CROPS[1]: 0.12}

    for index, (ax, factor) in enumerate(zip(axes, DEV_PREDICTORS)):
        for crop in CROPS:
            part = results[(results["predictor"] == factor) & (results["crop"] == crop)]

            # немного раздвигаем точки двух культур, чтобы они не накладывались
            positions = [COUNTRIES.index(c) + offsets[crop] for c in part["country"]]

            # длина доверительного интервала от коэффициента до его границ
            lower = np.clip(part["rho"] - part["low"], 0, None)
            upper = np.clip(part["high"] - part["rho"], 0, None)

            ax.errorbar(
                positions,
                part["rho"],
                yerr=[lower, upper],
                fmt="o",
                capsize=3,
                color=colors[crop],
                label=CROP_LABELS[crop],
            )

        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(range(len(COUNTRIES)))
        ax.set_xticklabels([COUNTRY_LABELS[c] for c in COUNTRIES])
        ax.set_title(FACTOR_NAMES[factor])

        if index == 0:
            ax.set_ylabel("Коэффициент Спирмена")
            ax.legend()

    fig.suptitle("Связь отклонения урожайности с отклонениями NDVI и погоды", y=1.02)
    save_figure(fig, "correlations_deviations_with_intervals")


def figure_climate_groups(
    results: pd.DataFrame
) -> None:
    """
        Показываем корреляции отдельно для групп регионов с разными
        климатическими условиями. Сравниваем группы с низкими, средними
        и высокими значениями осадков и температуры.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    combos = [(country, crop) for country in COUNTRIES for crop in CROPS]
    palette = sns.color_palette("Blues", 4)[1:]
    width = 0.25

    for ax, (factor, _, labels) in zip(axes, CLIMATE_SPLITS):
        for shift, (label, color) in enumerate(zip(labels, palette)):
            part = results[(results["factor"] == factor) & (results["group"] == label)]

            # располагаем результаты в одинаковом порядке на обоих графиках
            part = part.set_index(["country", "crop"]).loc[combos]

            # немного раздвигаем столбцы разных климатических групп
            positions = np.arange(len(combos)) + (shift - 1) * width

            # длина доверительного интервала от коэффициента до его границ
            lower = np.clip(part["rho"] - part["low"], 0, None)
            upper = np.clip(part["high"] - part["rho"], 0, None)

            ax.bar(
                positions,
                part["rho"],
                width,
                yerr=[lower, upper],
                capsize=2,
                color=color,
                label=label,
            )

        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(np.arange(len(combos)))
        ax.set_xticklabels(
            [f"{COUNTRY_LABELS[c]}\n{CROP_LABELS[k].lower()}" for c, k in combos]
        )
        ax.set_title(f"{FACTOR_NAMES[factor]}: группы регионов по обычным условиям")
        ax.legend(title="")

    axes[0].set_ylabel("Коэффициент Спирмена")
    fig.suptitle("Одинаково ли работают зависимости в разных климатических условиях", y=1.02)
    save_figure(fig, "correlations_by_climate_group")


# --------------------------------------------------
# Корреляционные матрицы по каждой стране и культуре
# --------------------------------------------------


def figure_correlation_matrices(
    df: pd.DataFrame
) -> None:
    """
        Отдельная матрица корреляций Спирмена для каждой пары "страна и культура"

        Тут используем именно отклонение урожайности от тренда и отклонения 
        NDVI, осадков и температуры от средних уровней регионов
    """
    columns = [YIELD_DEV_PCT, *DEV_PREDICTORS]
    labels = {
        YIELD_DEV_PCT: "Урожайность",
        **FACTOR_NAMES,
    }

    for country, crop, part in iter_groups(df):
        matrix = part[columns].corr(method="spearman")
        matrix = matrix.rename(index=labels, columns=labels)

        title = f"{COUNTRY_LABELS[country]}, {CROP_LABELS[crop].lower()}"

        print(f"{title} (наблюдений: {len(part)})")
        print(matrix.round(3).to_string(), "\n")

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            matrix,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"label": "Коэффициент Спирмена"},
        )
        ax.set_title(f"{title} (n = {len(part)})")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

        save_figure(fig, f"correlation_matrix_{country}_{crop}")
        plt.close(fig)


# --------------------------------------------------
# Запуск
# --------------------------------------------------


def main() -> None:
    setup_style()
    df = load_dataset()

    # основная таблица
    main_results = compute_main_results(df)
    main_table = format_main_table(main_results)
    save_table(main_table, "correlations_deviations_by_country_and_crop", index=False)

    # контраст между сырыми значениями и отклонениями
    contrast_table = build_raw_vs_deviation_table(df)
    save_table(contrast_table, "correlations_raw_vs_deviations", index=False)

    # региональные особенности
    climate_results = compute_climate_results(df)
    climate_table = format_climate_table(climate_results)
    save_table(climate_table, "correlations_by_climate_group", index=False)

    # рисунки
    figure_main_correlations(main_results)
    figure_climate_groups(climate_results)
    figure_correlation_matrices(df)


if __name__ == "__main__":
    main()
