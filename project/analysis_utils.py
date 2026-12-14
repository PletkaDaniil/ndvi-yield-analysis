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

# общая информация (с учетом порядка следования)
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


def load_dataset():
    """
        Загружаем итоговую таблицу,
        а также проверяем наличие необходимых колонок (и на наличие пропусков)
    """
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Нет файла {DATASET_FILE}. Сначала запусти project/data/build_dataset.py"
        )

    df = pd.read_csv(DATASET_FILE, dtype={"adm_id": str})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"В таблице не хватает колонок: {missing}")

    empty_cells = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    if empty_cells:
        raise ValueError(f"В таблице есть пустые значения: {empty_cells}")

    df["country"] = pd.Categorical(df["country"], categories=COUNTRIES, ordered=True)
    df["crop"] = pd.Categorical(df["crop"], categories=CROPS, ordered=True)
    return df.sort_values(["country", "crop", "adm_id", "year"]).reset_index(drop=True)


def iter_groups(df):
    """
        Перебираем группы данных по странам и культурам
    """
    for country in COUNTRIES:
        for crop in CROPS:
            part = df[(df["country"] == country) & (df["crop"] == crop)]
            if not part.empty:
                yield country, crop, part


def group_title(country, crop):
    """
        Возвращаем название на русском языке
    """
    return f"{COUNTRY_LABELS[country]}, {CROP_LABELS[crop].lower()}"


def save_table(table, name, index=True):
    """
        Сохраняем таблицу (в .CSV)
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"{name}.csv"
    table.to_csv(path, index=index, encoding="utf-8-sig", sep=";", decimal=",")
    print(f"таблица сохранена: {path}")
    return path


def save_figure(fig, name):
    """
        Сохраняем график в PNG (+ потом освобождаем занятые им ресурсы)
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"рисунок сохранён: {path}")
    return path


def setup_style():
    """
        Настраиваем общий стиль графиков
    """
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["axes.titlesize"] = 11
    plt.rcParams["axes.labelsize"] = 10


if __name__ == "__main__":
    data = load_dataset()
    print(f"Загружено строк: {len(data)}, регионов: {data['adm_id'].nunique()}\n")
    for country, crop, part in iter_groups(data):
        print(
            f"{group_title(country, crop)}: строк {len(part)}, "
            f"регионов {part['adm_id'].nunique()}, "
            f"годы {part['year'].min()}-{part['year'].max()}"
        )
