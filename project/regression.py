import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from analysis_utils import (
    COUNTRIES,
    COUNTRY_LABELS,
    CROPS,
    CROP_LABELS,
    DEV_PREDICTORS,
    YIELD_DEV_PCT,
    iter_groups,
    load_dataset,
    save_figure,
    save_table,
    setup_style,
)

# тут снова указываем 
# сколько раз будем пересчитывать регрессию
N = 500
SEED = 42

FACTOR_NAMES = {
    "ndvi_dev": "NDVI",
    "prec_dev": "Осадки",
    "tavg_dev": "Температура",
}


# --------------------------------------------------
# Регрессия
# --------------------------------------------------


def fit(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
        Линейная регрессия по стандартизированным факторам

        Факторы приводим к z-оценкам (вычитаем среднее и делим на стандартное
        отклонение), чтобы привести их к одному масштабу. Например, теперь
        можно сравнить, насколько сильно связаны с урожайностью NDVI, осадки
        и температура.
    """
    mean, std = x.mean(axis=0), x.std(axis=0)
    z = (x - mean) / std
    design = np.column_stack([np.ones(len(z)), z])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    return beta, mean, std


def predict(
    x: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """
        Предсказываем урожайность по факторам и коэффициентам регрессии
    """
    return beta[0] + ((x - mean) / std) @ beta[1:]


def bootstrap_by_year(
    part: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
        Строим наборы данных, как ив корреляциях
        (бутстрэп по годам + пересчитываем регрессию N раз)
    """
    rng = np.random.default_rng(SEED)
    by_year = {
        year: (g[DEV_PREDICTORS].to_numpy(), g[YIELD_DEV_PCT].to_numpy())
        for year, g in part.groupby("year")
    }
    years = np.array(list(by_year))

    betas = np.empty((N, len(DEV_PREDICTORS)))
    for i in range(N):
        chosen = rng.choice(years, size=len(years), replace=True)
        x = np.concatenate([by_year[y][0] for y in chosen])
        y = np.concatenate([by_year[y][1] for y in chosen])
        betas[i] = fit(x, y)[0][1:]

    return np.percentile(betas, [2.5, 97.5], axis=0)


def leave_one_year_out(
    part: pd.DataFrame,
) -> tuple[float, float, float]:
    """
        Проверяем качество модели на незнакомых годах. По очереди исключаем
        один год, обучаем модель на остальных и проверяем прогноз на том, что исключили.
        Убираем весь год, чтобы регионы одного года не попадали одновременно
        в обучение и проверку.

        Возвращаем метрики R^2, MAE и RMSE. Помним, что если R^2 отрицательный,
        получается, что модель хуже, чем простое среднее.
    """
    x = part[DEV_PREDICTORS].to_numpy()
    y = part[YIELD_DEV_PCT].to_numpy()
    years = part["year"].to_numpy()

    pred = np.empty(len(y))
    base = np.empty(len(y))
    for year in np.unique(years):
        test = years == year
        beta, mean, std = fit(x[~test], y[~test])
        pred[test] = predict(x[test], beta, mean, std)
        base[test] = y[~test].mean()

    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - base) ** 2)
    mae = np.mean(np.abs(y - pred))
    rmse = np.sqrt(np.mean((y - pred) ** 2))
    return r2, mae, rmse


def vif(
    x: np.ndarray,
) -> np.ndarray:
    """
        Дополнительно оценим насколько факторы 'дублируют' друг друга.
        Например, если осадки и температура сильно связаны, модели может 
        быть сложнее отдельно оценить влияние каждого фактора.
        Будем считать, что:
        * VIF около 1 - всё хорошо
        * VIF выше 5 - коэффициенты нестабильны
    """
    return np.diag(np.linalg.inv(np.corrcoef(x, rowvar=False)))


# --------------------------------------------------
# Расчет по каждой паре "страна - культура"
# --------------------------------------------------


def compute_results(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
        Считаем коэффициенты регрессии и метрики качества
    """
    coef_rows, quality_rows = [], []

    for country, crop, part in iter_groups(df):
        x = part[DEV_PREDICTORS].to_numpy()
        y = part[YIELD_DEV_PCT].to_numpy()
        names = {"Страна": COUNTRY_LABELS[country], "Культура": CROP_LABELS[crop]}

        beta, mean, std = fit(x, y)
        low, high = bootstrap_by_year(part)
        factor_vif = vif(x)

        for i, column in enumerate(DEV_PREDICTORS):
            coef_rows.append({
                **names,
                "country": country,
                "crop": crop,
                "predictor": column,
                "Фактор": FACTOR_NAMES[column],
                "Коэффициент": beta[i + 1],
                "Нижняя граница": low[i],
                "Верхняя граница": high[i],
                "Интервал без нуля": "да" if low[i] > 0 or high[i] < 0 else "нет",
                "VIF": factor_vif[i],
            })

        resid = y - predict(x, beta, mean, std)
        r2_in = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
        r2_out, mae, rmse = leave_one_year_out(part)
        quality_rows.append({
            **names,
            "R^2 на всех данных": r2_in,
            "R^2 на отложенных годах": r2_out,
            "MAE": mae,
            "RMSE": rmse,
            "Наблюдений": len(part),
        })

    return pd.DataFrame(coef_rows), pd.DataFrame(quality_rows)


# --------------------------------------------------
# Рисунок
# --------------------------------------------------


def figure_coefficients(
    coefs: pd.DataFrame,
) -> None:
    """
        Коэффициенты регрессии с доверительными интервалами.
        Если при этом интервал пересекает ноль, 
        вклад фактора не очень надежен
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    colors = dict(zip(CROPS, sns.color_palette()[:2]))
    offsets = {CROPS[0]: -0.12, CROPS[1]: 0.12}

    for index, (ax, factor) in enumerate(zip(axes, DEV_PREDICTORS)):
        for crop in CROPS:
            part = coefs[(coefs["predictor"] == factor) & (coefs["crop"] == crop)]
            positions = [COUNTRIES.index(c) + offsets[crop] for c in part["country"]]
            lower = np.clip(part["Коэффициент"] - part["Нижняя граница"], 0, None)
            upper = np.clip(part["Верхняя граница"] - part["Коэффициент"], 0, None)

            ax.errorbar(
                positions, part["Коэффициент"], yerr=[lower, upper],
                fmt="o", capsize=3, color=colors[crop], label=CROP_LABELS[crop],
            )

        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(range(len(COUNTRIES)))
        ax.set_xticklabels([COUNTRY_LABELS[c] for c in COUNTRIES])
        ax.set_title(FACTOR_NAMES[factor])

        if index == 0:
            ax.set_ylabel("п.п. урожайности на 1 станд. откл. фактора")
            ax.legend()

    fig.suptitle("Вклад NDVI, осадков и температуры при учете остальных факторов", y=1.02)
    save_figure(fig, "regression_coefficients")


# --------------------------------------------------
# Запуск
# --------------------------------------------------


def main() -> None:
    setup_style()
    df = load_dataset()

    coefs, quality = compute_results(df)

    table_columns = [
        "Страна", "Культура", "Фактор", "Коэффициент",
        "Нижняя граница", "Верхняя граница", "Интервал без нуля", "VIF",
    ]
    save_table(coefs[table_columns].round(3), "regression_coefficients", index=False)
    save_table(quality.round(3), "regression_quality", index=False)

    figure_coefficients(coefs)


if __name__ == "__main__":
    main()
