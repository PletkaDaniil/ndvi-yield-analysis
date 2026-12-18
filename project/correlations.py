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
