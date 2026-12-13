
import pandas as pd
from config import COUNTRIES, CROPS, OUTPUT_FILE
from processing import (
    add_derived,
    aggregate_meteo,
    aggregate_ndvi,
    attach_season_year,
    expected_season_days,
    load_calendar,
    load_daily,
    load_yield,
    mark_complete_seasons,
)


# итоговые колонки в нашем датасете
FINAL_COLUMNS = [
    "country", "crop", "crop_variant", "adm_id", "year",
    "yield",
    "ndvi_mean", "prec_sum", "tavg_mean",
    "yield_deviation", "yield_deviation_pct",
    "ndvi_dev", "prec_dev", "tavg_dev",
]


def build_season_table(
    country: str,
    crop: str
) -> pd.DataFrame | None:
    """
        Объединяем данные: урожайность, NDVI, погоду для выбранных стран и культур
    """
    table = load_yield(crop, country)
    calendar = load_calendar(crop, country)
    ndvi = load_daily("ndvi", crop, country, ["ndvi"])
    meteo = load_daily("meteo", crop, country, ["prec", "tavg"])

    # проверяем вдруг если какого-то файла нет, то тогда 
    # пропускаем обработку этой страны и культуры
    if any(part is None for part in (table, calendar, ndvi, meteo)):
        print(f"[пропуск, не хватает файлов] {country} {crop}")
        return None

    # далее отбираем  наши наблюдения
    ndvi_year = aggregate_ndvi(attach_season_year(ndvi, calendar))
    meteo_year = aggregate_meteo(attach_season_year(meteo, calendar))
    season_length = expected_season_days(calendar)

    # и объединяем все вместе
    return (
        table.merge(ndvi_year, on=["adm_id", "year"], how="left")
        .merge(meteo_year, on=["adm_id", "year"], how="left")
        .merge(season_length, on="adm_id", how="left")
    )

"""
def print_summary(
    before: pd.DataFrame,
    after: pd.DataFrame
) -> None:
    # Выводим количество строк и регионов до и после фильтрации
    print()
    print("Сводка (было, осталось строк, регионов):")
    for (country, crop), part in before.groupby(["country", "crop"]):
        kept = after[(after["country"] == country) & (after["crop"] == crop)]
        print(f"{country} {crop}: {len(part)}, {len(kept)}, {kept['adm_id'].nunique()}")
"""


def main() -> None:
    """
        Формируем итоговый датасет
    """
    parts = []

    # перебираем выбранные страны и культуры
    # если данные удалось собрать, добавляем полученную таблицу в список
    for country in COUNTRIES:
        for crop in CROPS:
            table = build_season_table(country, crop)
            if table is not None:
                print(f"Собрано: {country} {crop}, строк {len(table)}")
                parts.append(table)

    # объединяем таблицы из списка в одну общую таблицу
    season_table = pd.concat(parts, ignore_index=True)
    
    # фильтруем
    flagged = mark_complete_seasons(season_table)
    complete = flagged[flagged["is_complete"]]

    # рассчитываем отклонения
    result = add_derived(complete).dropna(subset=["yield_deviation"])
    
    # оставляем только итоговые колонки (+ округляем)
    result = result[FINAL_COLUMNS].round(4)

    # print_summary(season_table, result)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
