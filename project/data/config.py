from pathlib import Path

# основные директории проекта
ROOT_DIR = Path(__file__).resolve().parents[2]
CYBENCH_DIR = ROOT_DIR / "cybench-data" / "cybench-data"
OUTPUT_FILE = Path(__file__).resolve().parent / "output" / "dataset.csv"

# выбрал следующие страны: Германия, США и Аргентина
# также буду анализировать как пшеницу, так и кукурузу
COUNTRIES = ["DE", "US", "AR"]
CROPS = ["maize", "wheat"]

# общий период для дальнейшего анализа
YEAR_MIN = 2004
YEAR_MAX = 2021

# доля дней и наблюдений, ниже которой сезон считается неполным
MIN_COVERAGE = 0.8

# минимальный срок для расчета тренда и отклонений
MIN_YEARS = 8