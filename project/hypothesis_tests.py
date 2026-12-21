import pandas as pd
from scipy.stats import mannwhitneyu
from analysis_utils import (
    COUNTRY_LABELS,
    CROP_LABELS,
    YIELD_DEV_PCT,
    iter_groups,
    load_dataset,
    save_table,
)

# типичный уровень значимости
ALPHA = 0.05

# задаём условия, по которым будем делить годы на две выборки:
# первая выборка - годы, подходящие под условие (сухие или жаркие)
# вторая выборка - все остальные годы
# показатель -> (название первой выборки, проверка)
# в обоих случаях проверяем, что урожайность в первой выборке ниже, чем во второй
CONDITIONS = {
    "prec_dev": ("Сухие годы (осадки ниже нормы)", lambda s: s < 0),
    "tavg_dev": ("Жаркие годы (температура выше нормы)", lambda s: s > 0),
}


def main() -> None:
    """
        Критерий Манна - Уитни

        H0: распределения отклонения урожайности в первой
            и второй выборках одинаковы

        H1: значения в первой выборке смещены вниз относительно второй

        Единица наблюдения - год, потому что регионы одного года
        зависят друг от друга (общая погода)
    """
    df = load_dataset()
    rows = []

    for country, crop, part in iter_groups(df):
        # усредняем показатели регионов внутри каждого года
        by_year = part.groupby("year")[["prec_dev", "tavg_dev", YIELD_DEV_PCT]].mean()
        y = by_year[YIELD_DEV_PCT].to_numpy()

        for column, (label, condition) in CONDITIONS.items():
            # отмечаем годы, которые попадают в первую выборку
            is_bad = condition(by_year[column]).to_numpy()

            # отклонения урожайности в каждой из двух выборок
            sample_bad = y[is_bad]
            sample_other = y[~is_bad]

            # проверяем количество наблюдений
            # если в одной из выборок меньше 2 лет, тест не проводим
            if len(sample_bad) < 2 or len(sample_other) < 2:
                continue

            # далее считаем точное p-значение 
            # (помним, что выборки небольшие, всего 6–11 лет)
            _, p_value = mannwhitneyu(
                sample_bad, sample_other, alternative="less", method="exact"
            )

            rows.append({
                "Страна": COUNTRY_LABELS[country],
                "Культура": CROP_LABELS[crop],
                "Первая выборка": label,
                "Лет в первой выборке": len(sample_bad),
                "Лет во второй выборке": len(sample_other),
                "Среднее откл. в первой, %": sample_bad.mean(),
                "Среднее откл. во второй, %": sample_other.mean(),
                "Разность средних, п.п.": sample_bad.mean() - sample_other.mean(),
                "p-значение": p_value,
                "H0 отвергается": "да" if p_value < ALPHA else "нет",
            })

    result = pd.DataFrame(rows).round(3)
    save_table(result, "hypothesis_tests", index=False)


if __name__ == "__main__":
    main()
