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
