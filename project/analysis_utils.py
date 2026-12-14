import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

# графики будем сохранять сразу в файлы
# без отображения
matplotlib.use("Agg")

# местоположение проекта и папок с данными и результатами
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_FILE = PROJECT_DIR / "data" / "output" / "dataset.csv"
RESULTS_DIR = PROJECT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# общая информация (с учетом порядка, как оно хранится)
COUNTRIES = ["DE", "US", "AR"]
CROPS = ["maize", "wheat"]
COUNTRY_LABELS = {"DE": "Германия", "US": "США", "AR": "Аргентина"}
CROP_LABELS = {"maize": "Кукуруза", "wheat": "Пшеница"}

# общие показатели
YIELD_RAW = "yield"
YIELD_DEV = "yield_deviation"
YIELD_DEV_PCT = "yield_deviation_pct"
RAW_PREDICTORS = ["ndvi_mean", "prec_sum", "tavg_mean"]
DEV_PREDICTORS = ["ndvi_dev", "prec_dev", "tavg_dev"]

COLUMN_LABELS = {
    "yield": "Урожайность, т/га",
    "yield_deviation": "Отклон. урожайности, т/га",
    "yield_deviation_pct": "Отклон. урожайности, %",
    "ndvi_mean": "Средний NDVI за сезон",
    "prec_sum": "Осадки за сезон, мм",
    "tavg_mean": "Ср. температура сезона, град. C",
    "ndvi_dev": "Отклон. NDVI от нормы региона",
    "prec_dev": "Отклон. осадков от нормы региона, мм",
    "tavg_dev": "Отклон. температуры от нормы региона, град. C",
}

REQUIRED_COLUMNS = [
    "country", "crop", "adm_id", "year",
    YIELD_RAW, YIELD_DEV, YIELD_DEV_PCT,
    *RAW_PREDICTORS, *DEV_PREDICTORS,
]

