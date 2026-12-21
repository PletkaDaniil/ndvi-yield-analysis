import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from analysis_utils import (
    COUNTRIES,
    COUNTRY_LABELS,
    CROPS,
    CROP_LABELS,
    YIELD_RAW,
    iter_groups,
    load_dataset,
    save_figure,
    save_table,
    setup_style,
)

# количество лет используем только для обучения
MIN_TRAIN = 10

# настройки модели ARIMA (p, d, q):
# p = 1 - смотрим, как урожайность изменилась в прошлом году
# d = 1 - работаем не с самой урожайностью, а с ее изменением за год
# q = 1 - смотрим, насколько модель ошиблась в прошлом году
ORDER = (1, 1, 1)


def predict_next(
    train: np.ndarray,
) -> float:
    """
        Учимся на прошлых годах и предсказываем один следующий год,
        используя классическую модель ARIMA
    """
    
    # trend="t" - учитываем, что в среднем урожайность
    # может понемногу расти или падать каждый год
    model = ARIMA(train, order=ORDER, trend="t")

    # скрываем возможные технические предупреждения библиотеки
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit()

    return float(fitted.forecast(1)[0])


def forecast_group(
    part: pd.DataFrame,
) -> pd.DataFrame:
    """
        Делаем прогнозы для одной страны и одной культуры
    """
    
    # для каждого года считаем среднюю урожайность по всем регионам
    actual = part.groupby("year")[YIELD_RAW].mean().sort_index()
    result = pd.DataFrame({"Факт": actual, "ARIMA": np.nan})

    # предсказываем годы по очереди, зная только то, что было раньше
    for i in range(MIN_TRAIN, len(actual)):
        result.loc[actual.index[i], "ARIMA"] = predict_next(actual.to_numpy()[:i])
    return result


def main() -> None:
    setup_style()
    df = load_dataset()

    # графики
    fig, axes = plt.subplots(len(CROPS), len(COUNTRIES), figsize=(15, 8),
                             sharex=True, squeeze=False)
    errors = []

    for country, crop, part in iter_groups(df):
        result = forecast_group(part)

        ax = axes[CROPS.index(crop), COUNTRIES.index(country)]
        ax.plot(result.index, result["Факт"], color="black", marker="o", label="Факт")
        ax.plot(result.index, result["ARIMA"], linestyle="--", marker="o", label="ARIMA(1, 1, 1)")
        ax.set_title(f"{COUNTRY_LABELS[country]}, {CROP_LABELS[crop].lower()}")

        # считаем MAE
        tested = result.dropna()
        errors.append({
            "Страна": COUNTRY_LABELS[country],
            "Культура": CROP_LABELS[crop],
            "MAE": (tested["ARIMA"] - tested["Факт"]).abs().mean(),
            "Лет проверки": len(tested),
        })

    for ax in axes[:, 0]:
        ax.set_ylabel("Урожайность, т/га")
    for ax in axes[-1]:
        ax.set_xlabel("Год")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle("Фактическая урожайность и прогноз ARIMA(1, 1, 1)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, "yield_arima")

    save_table(pd.DataFrame(errors).round(3), "yield_arima_errors", index=False)


if __name__ == "__main__":
    main()