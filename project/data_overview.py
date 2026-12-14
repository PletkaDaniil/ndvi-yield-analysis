import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from analysis_utils import (
    COLUMN_LABELS,
    COUNTRIES,
    COUNTRY_LABELS,
    CROPS,
    CROP_LABELS,
    RAW_PREDICTORS,
    YIELD_DEV_PCT,
    YIELD_RAW,
    iter_groups,
    load_dataset,
    save_figure,
    save_table,
    setup_style,
)

# порядок стран и культур на графиках (русские подписи)
COUNTRY_ORDER = [COUNTRY_LABELS[c] for c in COUNTRIES]
CROP_ORDER = [CROP_LABELS[c] for c in CROPS]


# --------------------------------------------------
# Подготовка данных
# --------------------------------------------------


def add_labels(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Добавляем русские названия стран и культур для подписей на графиках

        Ведь в таблице они закодированы как DE / maize и т.д.,
        а на рисунке мы бы хотели видеть "Германия" / "Кукуруза" и т.п.
    """
    out = df.copy()
    out["country_label"] = out["country"].astype(str).map(COUNTRY_LABELS)
    out["crop_label"] = out["crop"].astype(str).map(CROP_LABELS)
    return out


# --------------------------------------------------
# Таблицы
# --------------------------------------------------


def build_yield_summary(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Сводная таблица с разными показателями
        по урожайности для каждой пары "страна и культура"
    """
    rows = []
    for country, crop, part in iter_groups(df):
        y = part[YIELD_RAW]
        rows.append({
            "Страна": COUNTRY_LABELS[country],
            "Культура": CROP_LABELS[crop],
            "Строк": len(part),
            "Регионов": part["adm_id"].nunique(),
            "Среднее, т/га": y.mean(),
            "Медиана, т/га": y.median(),
            "Ст. откл., т/га": y.std(),
            "Мин, т/га": y.min(),
            "Макс, т/га": y.max(),
            "Коэф. вариации, %": 100 * y.std() / y.mean(),
        })
    return pd.DataFrame(rows).round(2)


def build_predictor_summary(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
        Сводная таблица по NDVI, осадкам и температуре для каждой пары
        "страна и культура": среднее значение и разброс
    """
    rows = []
    for country, crop, part in iter_groups(df):
        row = {"Страна": COUNTRY_LABELS[country], "Культура": CROP_LABELS[crop]}
        for column in RAW_PREDICTORS:
            row[f"{COLUMN_LABELS[column]}, среднее"] = part[column].mean()
            row[f"{COLUMN_LABELS[column]}, ст. откл."] = part[column].std()
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# --------------------------------------------------
# Рисунки
# --------------------------------------------------


def draw_box(
    ax: plt.Axes,
    data: pd.DataFrame,
    column: str,
    ylabel: str,
) -> None:
    """
        Рисуем ящик с усами: по оси X страны, цветом выделена культура
    """
    sns.boxplot(
        data=data,
        x="country_label",
        y=column,
        hue="crop_label",
        order=COUNTRY_ORDER,
        hue_order=CROP_ORDER,
        fliersize=1.5,
        linewidth=0.9,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)


def figure_yield_dynamics(
    df: pd.DataFrame
) -> None:
    """
        Средняя по регионам урожайность по годам, отдельная панель для каждой культуры

        Тут важно понять, что набор регионов в разные годы немного отличается
        (у некоторых регионов в рядах есть пропуски), поэтому небольшие скачки
        на линиях могут быть связаны с составом выборки, а не только с погодой
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, crop in zip(axes, CROPS):
        for country in COUNTRIES:
            part = df[(df["country"] == country) & (df["crop"] == crop)]
            by_year = part.groupby("year")[YIELD_RAW].mean()
            ax.plot(
                by_year.index,
                by_year.values,
                marker="o",
                markersize=3,
                label=COUNTRY_LABELS[country],
            )
        ax.set_title(CROP_LABELS[crop])
        ax.set_xlabel("Год урожая")
        ax.set_ylabel(COLUMN_LABELS[YIELD_RAW])
        ax.legend()
    fig.suptitle("Средняя урожайность по годам", y=1.02)
    save_figure(fig, "yield_mean_by_year")


def figure_yield_boxplot(
    data: pd.DataFrame
) -> None:
    """
        Распределение урожайности по всем регионам и годам
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw_box(ax, data, YIELD_RAW, COLUMN_LABELS[YIELD_RAW])
    ax.set_title("Распределение урожайности (все регионы и годы)")
    ax.legend(title="")
    save_figure(fig, "yield_boxplot_by_country_and_crop")


def figure_predictors_boxplot(
    data: pd.DataFrame
) -> None:
    """
        Распределение NDVI, осадков и температуры, по одной панели на показатель
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for index, (ax, column) in enumerate(zip(axes, RAW_PREDICTORS)):
        draw_box(ax, data, column, COLUMN_LABELS[column])
        if index == 0:
            ax.legend(title="")
        else:
            ax.get_legend().remove()
    fig.suptitle("NDVI, осадки и температура по странам и культурам", y=1.02)
    save_figure(fig, "predictors_boxplot_by_country_and_crop")


# --------------------------------------------------
# Запуск
# --------------------------------------------------


def main() -> None:
    setup_style()
    df = load_dataset()
    data = add_labels(df)

    # таблицы сохраняем в results/tables
    yield_summary = build_yield_summary(df)
    predictor_summary = build_predictor_summary(df)
    save_table(yield_summary, "yield_statistics_by_country_and_crop", index=False)
    save_table(predictor_summary, "predictors_statistics_by_country_and_crop", index=False)

    # рисунки сохраняем в results/figures
    figure_yield_dynamics(df)
    figure_yield_boxplot(data)
    figure_predictors_boxplot(data)


if __name__ == "__main__":
    main()
