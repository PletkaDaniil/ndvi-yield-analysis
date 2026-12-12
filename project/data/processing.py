import numpy as np
import pandas as pd
from pathlib import Path
from config import CYBENCH_DIR, MIN_COVERAGE, MIN_YEARS, YEAR_MAX, YEAR_MIN

# считаем за сезон:
#  - среднее значение NDVI 
#  - суммарное количество осадков
#  - среднюю температуру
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
