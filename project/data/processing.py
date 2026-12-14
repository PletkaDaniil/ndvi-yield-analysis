import numpy as np
import pandas as pd
from pathlib import Path
from config import CYBENCH_DIR, MIN_COVERAGE, MIN_YEARS, YEAR_MAX, YEAR_MIN


# считаем за сезон
# среднее значение NDVI, 
# суммарное количество осадков,
# среднюю температуру
PREDICTORS = ["ndvi_mean", "prec_sum", "tavg_mean"]

# adm_id - идентификатор региона
GROUP = ["country", "crop", "adm_id"]

# отклонениями показателей от среднего
DEVIATION_NAMES = {
    "ndvi_mean": "ndvi_dev",
    "prec_sum": "prec_dev",
    "tavg_mean": "tavg_dev",
}


# -------------------------------------------------- 
# Работа с файлами 
# --------------------------------------------------


def read_table(
    variable: str,
    crop: str,
    country: str,
    usecols: list[str] | None = None,
) -> pd.DataFrame | None:
    """
        Подготавливаем таблицу для заданной страны и культуры
    """
    path: Path = CYBENCH_DIR / crop / country / f"{variable}_{crop}_{country}.csv"
    if not path.exists():
        return None

    dtypes = {"adm_id": str, "ndvi": "float32", "prec": "float32", "tavg": "float32"}
    return pd.read_csv(path, dtype=dtypes, usecols=usecols)


def load_yield(
    crop: str, 
    country: str
) -> pd.DataFrame | None:
    """
        Загружаем информацию по урожайности c учетом выбранного периода
    """
    df = read_table("yield", crop, country)
    if df is None:
        return None

    df = df.rename(columns={"harvest_year": "year", "crop_name": "crop_variant"})
    df["country"] = country
    df["crop"] = crop
    df = df[(df["year"] >= YEAR_MIN) & (df["year"] <= YEAR_MAX)]
    df = df.dropna(subset=["yield"])
    
    # убираем урожайность с 0.0 (т.к. это недопустимое значение)
    df = df[df["yield"] > 0]

    columns = ["country", "crop", "crop_variant", "adm_id", "year", "yield"]
    return df[[col for col in columns if col in df.columns]]


def load_calendar(
    crop: str,
    country: str
) -> pd.DataFrame | None:
    """
        Загружаем даты начала и окончания вегетационного сезона
    """
    df = read_table("crop_calendar", crop, country)
    if df is None:
        return None
    return df[["adm_id", "sos", "eos"]]


def load_daily(
    variable: str,
    crop: str,
    country: str,
    value_columns: list[str],
) -> pd.DataFrame | None:
    """
        Загружаем ежедневные значения NDVI или погодных показателей
        
        Учитываем предыдущий год (YEAR_MIN - 1), 
        так как сезон может начинаться до года урожая
    """
    df = read_table(variable, crop, country, usecols=["adm_id", "date", *value_columns])
    if df is None:
        return None

    # учитываем формат даты "YYYYMMDD"
    # который используется в исходных CSV-файлах
    low = (YEAR_MIN - 1) * 10000
    high = YEAR_MAX * 10000 + 1231
    df = df[(df["date"] >= low) & (df["date"] <= high)].copy()
    
    # а теперь преобразуем числовое представление даты в datetime
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df


# --------------------------------------------------
# Подготовка и агрегация сезонных данных
# --------------------------------------------------


def prepare_calendar(
    calendar: pd.DataFrame
) -> pd.DataFrame:
    """
        Подготавливаем даты начала и окончания сезона
        (с учетом округления, т.к. числа изначально могут быть в формате, 
        например, sos: 326.833, eos: 185.622)
    """
    cal = calendar.dropna(subset=["sos", "eos"]).copy()
    cal["sos_day"] = cal["sos"].round().astype(int)
    cal["eos_day"] = cal["eos"].round().astype(int)
    return cal


def expected_season_days(
    calendar: pd.DataFrame
) -> pd.DataFrame:
    """
        Рассчитываем ожидаемое количество дней в сезоне
    """
    cal = prepare_calendar(calendar)
    sos, eos = cal["sos_day"], cal["eos_day"]
    
    # тут важно понять, что сезон может начинаться в одном году 
    # и заканчиваться в другом, поэтому рассчитываем количество дней в сезоне 
    # с учетом перехода через границу года
    cal["season_days"] = np.where(sos <= eos, eos - sos + 1, 365 - sos + 1 + eos)
    return cal[["adm_id", "season_days"]]


def attach_season_year(
    daily: pd.DataFrame,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """
        Оставляем ежедневные наблюдения внутри вегетационного сезона
        и присваиваем им год окончания сезона (год урожая)
    """
    cal = prepare_calendar(calendar)
    df = daily.merge(cal[["adm_id", "sos_day", "eos_day"]], on="adm_id", how="inner")

    # получаем номер дня и календарный год для каждой даты
    # например, 2020-01-01 -> doy=1, calendar_year=2020
    doy = df["date"].dt.dayofyear
    calendar_year = df["date"].dt.year

    # определяем сезоны, которые пересекают границу календарного года
    # например, начало - 280-й день, окончание - 100-й день
    wraps = df["sos_day"] > df["eos_day"]

    # обычный сезон, когда у нас сезон в пределах одного года, например
    # начало 100-й день, окончание 280-й день
    in_plain = ~wraps & (doy >= df["sos_day"]) & (doy <= df["eos_day"])
    
    # если вдруг сезон пересекает границу года, то мы должны учитывать два случая:
    in_wrap_start = wraps & (doy >= df["sos_day"]) # начало сезона - конец года
    in_wrap_end = wraps & (doy <= df["eos_day"]) # начало года - конец сезона

    # присваиваем именно год окончания сезона (например, 2020 -> 2021)
    df["year"] = np.where(in_wrap_start, calendar_year + 1, calendar_year)

    # оставляем только дни внутри сезона
    df = df[in_plain | in_wrap_end | in_wrap_start]

    return df.drop(columns=["sos_day", "eos_day"])


def aggregate_ndvi(
    ndvi_season: pd.DataFrame
) -> pd.DataFrame:
    """
        Рассчитываем средний NDVI и количество наблюдений за сезон
        
        Например, если за сезон получили значения NDVI 0.4, 0.6, 0.5
        
        То табличка будет примерно вот такой:
        
        adm_id	year	ndvi_mean	ndvi_n_obs
        DE123	2021	0.5	        3
    """
    return (
        ndvi_season.groupby(["adm_id", "year"])["ndvi"]
        .agg(ndvi_mean="mean", ndvi_n_obs="count")
        .reset_index()
    )


def aggregate_meteo(
    meteo_season: pd.DataFrame
) -> pd.DataFrame:
    """
        Аналогично функции aggregate_ndvi, 
        только теперь рассчитываем показатели погоды за сезон
    """
    return (
        meteo_season.groupby(["adm_id", "year"])
        .agg(
            prec_sum=("prec", "sum"),
            tavg_mean=("tavg", "mean"),
            meteo_n_days=("tavg", "count"),
        )
        .reset_index()
    )

# --------------------------------------------------
# "Фильтр" качества
# --------------------------------------------------

def mark_complete_seasons(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Отмечаем сезоны с достаточным количеством данных.
    """
    df = df.copy()

    # рассчитываем покрытие сезона погодными данными и NDVI
    meteo_coverage = df["meteo_n_days"] / df["season_days"]
    typical_ndvi = df.groupby(["country", "crop"])["ndvi_n_obs"].transform("median")
    ndvi_coverage = df["ndvi_n_obs"] / typical_ndvi

    # оставляем сезоны с достаточным покрытием и всеми основными показателями
    df["is_complete"] = (
        (meteo_coverage >= MIN_COVERAGE)
        & (ndvi_coverage >= MIN_COVERAGE)
        & df[PREDICTORS].notna().all(axis=1)
    )
    return df


# --------------------------------------------------
# Дополнительные колонки 
# --------------------------------------------------

def add_derived(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Рассчитываем отклонения урожайности и основных показателей
    """
    df = df.copy()
    keys = [df[c] for c in GROUP]
    grouped = df.groupby(GROUP)

    # проверим достаточно ли у нас лет наблюдений для дальнейших расчетов
    n_years = grouped["year"].transform("count")
    enough = n_years >= MIN_YEARS

    # считаем средний год и среднюю урожайность для каждого региона
    x_mean = grouped["year"].transform("mean")
    y_mean = grouped["yield"].transform("mean")

    # далее смотрим на отклонения от среднего
    dx = df["year"] - x_mean
    dy = df["yield"] - y_mean

    # и рассчитываем наклон линейного тренда методом наименьших квадратов (МНК)
    # slope = sum((x - x_mean) * (y - y_mean)) / sum((x - x_mean) ** 2)
    slope = (dx * dy).groupby(keys).transform("sum") / (dx**2).groupby(keys).transform("sum")

    # определяем отклонение урожайности от линейного тренда
    trend = y_mean + slope * dx
    df["yield_trend"] = trend.where(enough)

    # > 0 - урожайность выше тренда
    # < 0 - урожайность ниже тренда
    # = 0 - урожайность совпадает с трендом
    df["yield_deviation"] = (df["yield"] - df["yield_trend"]).where(enough)

    # относительное отклонение в процентах
    df["yield_deviation_pct"] = (
        100 * df["yield_deviation"] / df["yield_trend"]
    ).replace([np.inf, -np.inf], np.nan)

    # и наконец по каждому региону
    # считаем отклонения NDVI и погоды от среднего
    for source, target in DEVIATION_NAMES.items():
        df[target] = (df[source] - grouped[source].transform("mean")).where(enough)

    df["n_years_region"] = n_years
    return df
