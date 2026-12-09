# Система анализа медицинских изображений для эпидемиологического мониторинга COVID-19

Итоговый проект по дисциплинам **«Архитектура Big Data»** / **«Инфраструктура Big Data»**.

Аналитическая система на **PySpark** по метаданным рентгеновских снимков из репозитория [COVID-19 Chest X-Ray Dataset](https://github.com/ieee8023/covid-chestxray-dataset).

> Если термины вроде UDF / Parquet / window function непонятны — открой **[EXPERIENCE_SUMMARY.md](EXPERIENCE_SUMMARY.md)**: там словарь, пайплайн по шагам и примеры кода простым языком.

## Структура проекта

```text
project/
├── analysis.ipynb          # Jupyter Notebook с полным решением
├── run_analysis.py         # Скрипт для пакетного прогона пайплайна
├── presentation.pdf        # Презентация (3 слайда)
├── README.md
├── requirements.txt
├── data/
│   └── metadata.csv        # Метаданные снимков
├── figures/                # Графики
└── output/                 # CSV-отчёты и Parquet
```

## Что реализовано

1. **Подготовка среды** — SparkSession (local), smoke-test.
2. **Предобработка** — заполнение пропусков, унификация диагнозов, dedup.
3. **Качество данных** — отчёт по пропускам, аномалии возраста.
4. **SQL-аналитика** — 5 запросов, включая оконную функцию.
5. **PySpark** — UDF (возраст/диагноз), фильтрация, сохранение в Parquet.
6. **Визуализация** — pie, bar, time series, heatmap.
7. **Презентация** — архитектура, статистики, выводы.

## Быстрый старт (локально)

### Требования

- Python 3.9+
- Java 11+ (для Spark). В проекте можно использовать локальный JDK в `.jdk/` (Temurin 17).

```bash
# 1) зависимости
pip3 install -r requirements.txt

# 2) Java (если ещё не установлена системно)
export JAVA_HOME="$(pwd)/.jdk/jdk-17.0.21.1+2/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"

# 3) пакетный прогон
python3 run_analysis.py

# 4) или Jupyter
jupyter notebook analysis.ipynb
```

Данные уже лежат в `data/metadata.csv`. При отсутствии файл скачается автоматически из GitHub (ячейка в ноутбуке / логика `run_analysis.py` ожидает локальный CSV).

### Google Colab

1. Загрузите `analysis.ipynb` в Colab.
2. В первой ячейке раскомментируйте `!pip install ...`.
3. Загрузите `metadata.csv` на Drive / в runtime или дайте ячейке скачать файл по URL.
4. Run All.

## Результаты

После прогона появятся:

| Путь | Описание |
|------|----------|
| `figures/*.png` | 4 обязательных графика |
| `output/q1_*.csv` … `q5_*.csv` | Результаты SQL-запросов |
| `output/missing_values_report.csv` | Пропуски по полям |
| `output/covid_xray_clean.parquet` | Очищенный датасет |
| `output/covid19_age50plus.parquet` | Выборка COVID-19, age≥50 |

## Основные выводы

- После унификации диагнозов доминирует класс COVID-19.
- Существенная доля исследований относится к пациентам 50+.
- Главные проблемы качества — пропуски `age`/`sex` и неоднородные `finding`/`date`.
- Для продакшена нужна валидация метаданных на этапе сбора и справочник диагнозов.

## Автор / сдача

Формат сдачи: архив или ссылка на репозиторий / Colab с `analysis.ipynb`, `presentation.pdf`, `README.md`.
