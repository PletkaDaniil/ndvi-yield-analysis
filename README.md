# Связь урожайности кукурузы и пшеницы с NDVI и погодными факторами

Проект исследует на открытых данных CY-Bench, как урожайность кукурузы и пшеницы в Германии, США и Франции за 2004–2021 годы связана с NDVI, осадками и температурой. Из исходных файлов собирается общая таблица «регион – год», после чего выполняются первичный, корреляционный и регрессионный анализ, проверка гипотезы о сухих и жарких годах и прогноз урожайности моделью ARIMA.

## Данные

Скачайте архив `cybench-data.zip` со страницы https://zenodo.org/records/17279151 и распакуйте его рядом с папкой `project`, чтобы получилась такая структура:

```
ndvi-yield-analysis/
├── cybench-data/
│   └── cybench-data/
│       ├── maize/
│       └── wheat/
├── project/
│   ├── data/
│   └── ...
├── pyproject.toml
└── README.md
```

## Установка

Все команды выполняются внутри папки `project`:

```bash
cd project
```

Linux:

```bash
python3 -m venv venv
source venv/bin/activate
pip install poetry
poetry install
```

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate
pip install poetry
poetry install
```

## Сборка датасета

Сначала нужно собрать итоговую таблицу `dataset.csv`, на которой строится весь анализ. За это отвечают файлы в папке `data`:

- `data/config.py` – хранит настройки и пути к данным
- `data/processing.py` – очищает данные, считает сезонные показатели и отклонения
- `data/build_dataset.py` – собирает итоговую таблицу

```bash
poetry run python data/build_dataset.py
```

## Анализ

Когда датасет готов, можно выбрать нужный вариант анализа. Общая информация по датасету собирается при вызове `analysis_utils.py`, а таблицы и графики сохраняются в дальнейшем в `results/`.

`data_overview.py` – чтобы посмотреть описательную статистику и обзорные графики:

```bash
poetry run python data_overview.py
```

`correlations.py` – чтобы посчитать корреляции урожайности с NDVI, осадками и температурой:

```bash
poetry run python correlations.py
```

`regression.py` – чтобы оценить совместный вклад этих факторов:

```bash
poetry run python regression.py
```

`hypothesis_tests.py` – чтобы сравнить урожайность в сухие и жаркие годы с остальными:

```bash
poetry run python hypothesis_tests.py
```

`forecast.py` – чтобы спрогнозировать урожайность по значениям за прошлые годы:

```bash
poetry run python forecast.py
```

## Готовые результаты

Сейчас все результаты выложены и уже лежат в папке `project/results/`. Там можно сразу посмотреть таблицы и графики, полученные в ходе работы.