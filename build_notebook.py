#!/usr/bin/env python3
"""Generate analysis.ipynb from structured cells."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md(source: str) -> dict:
    lines = source.strip("\n").split("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines],
    }


def code(source: str) -> dict:
    lines = source.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines],
    }


cells = [
    md(
        """# Система анализа медицинских изображений для эпидемиологического мониторинга COVID-19

**Дисциплина:** Инфраструктура / Архитектура Big Data  
**Стек:** PySpark, Spark SQL, Pandas, Matplotlib/Seaborn  
**Источник данных:** [COVID-19 Chest X-Ray Dataset](https://github.com/ieee8023/covid-chestxray-dataset) (`metadata.csv`)

## Цель
Построить аналитический пайплайн на метаданных рентгеновских снимков: очистка данных, SQL-аналитика, UDF-обработка, визуализация и сохранение результатов в Parquet."""
    ),
    md(
        """## 1. Подготовка среды
Устанавливаем зависимости (для Colab раскомментируйте первую строку), создаём SparkSession и проверяем базовые операции."""
    ),
    code(
        r"""# Google Colab (раскомментировать при необходимости):
# !pip install -q pyspark pandas matplotlib seaborn pyarrow

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(".").resolve()
# Локальный JDK (если лежит в .jdk проекта)
jdk = ROOT / ".jdk" / "jdk-17.0.21.1+2" / "Contents" / "Home"
if jdk.exists():
    os.environ["JAVA_HOME"] = str(jdk)
    os.environ["PATH"] = str(jdk / "bin") + os.pathsep + os.environ.get("PATH", "")

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

sns.set_theme(style="whitegrid")
OUT_DIR = ROOT / "output"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

spark = (
    SparkSession.builder
    .appName("COVID19-Epidemiological-Monitoring")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

print("Spark version:", spark.version)
print("JAVA_HOME:", os.environ.get("JAVA_HOME"))
spark.range(5).show()  # smoke-test"""
    ),
    md(
        """## 2. Загрузка метаданных
Читаем `data/metadata.csv`. В Colab файл можно скачать напрямую с GitHub."""
    ),
    code(
        r"""DATA_PATH = ROOT / "data" / "metadata.csv"
if not DATA_PATH.exists():
    DATA_PATH.parent.mkdir(exist_ok=True)
    import urllib.request
    url = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/metadata.csv"
    urllib.request.urlretrieve(url, DATA_PATH)
    print("Downloaded metadata.csv")

raw = (
    spark.read.option("header", True)
    .option("multiLine", True)
    .option("escape", '"')
    .csv(str(DATA_PATH))
)
empty_cols = [c for c in raw.columns if c is None or str(c).strip() == ""]
if empty_cols:
    raw = raw.drop(*empty_cols)

print(f"Строк: {raw.count()}, колонок: {len(raw.columns)}")
raw.select("patientid", "age", "sex", "finding", "view", "date").show(5, truncate=False)
raw.printSchema()"""
    ),
    md(
        """## 3. Анализ качества данных
Считаем долю пропусков по полям, проверяем аномалии возраста и фиксируем проблемы качества."""
    ),
    code(
        r'''total = raw.count()
rows = []
for c in raw.columns:
    nulls = raw.filter(F.col(c).isNull() | (F.trim(F.col(c)) == "")).count()
    rows.append({"column": c, "nulls": nulls, "pct": round(100.0 * nulls / total, 2)})

missing_pdf = pd.DataFrame(rows).sort_values("pct", ascending=False)
display(missing_pdf.head(15))
missing_pdf.to_csv(OUT_DIR / "missing_values_report.csv", index=False)

age_num = raw.withColumn("age_num", F.col("age").cast("double"))
anomalies = age_num.filter(
    F.col("age_num").isNotNull() & ((F.col("age_num") < 0) | (F.col("age_num") > 120))
).count()
age_stats = age_num.select(
    F.count("age_num").alias("n"),
    F.round(F.avg("age_num"), 2).alias("mean"),
    F.expr("percentile_approx(age_num, 0.5)").alias("median"),
    F.min("age_num").alias("min"),
    F.max("age_num").alias("max"),
).collect()[0]
print("Аномалии age (<0 или >120):", anomalies)
print("Статистика age:", age_stats.asDict())

print("""
Документированные проблемы качества:
1) Высокая доля пропусков в клинических полях (лейкоциты, температура, ICU и т.д.).
2) Неполные age/sex — критично для демографического мониторинга.
3) Неоднородные finding (иерархия Pneumonia/Viral/COVID-19, значения todo).
4) Разнородный формат date (January 22, 2020 / 2017 / ISO).
5) Дубликаты снимков одного пациента в разных проекциях/датах — нормальны; полные дубли удаляем.
""")'''
    ),
    md(
        """## 4. Предобработка данных
- Числовые пропуски (`age`) → медиана  
- Категориальные (`sex`, `view`) → мода  
- Унификация диагнозов через UDF  
- Удаление дубликатов по ключу снимок/пациент/проекция/дата  
- Возрастные группы через UDF"""
    ),
    code(
        r"""def unify_finding(finding):
    if finding is None:
        return "Unknown"
    f = finding.strip().lower()
    if f in ("", "todo", "unknown", "nan", "none"):
        return "Unknown"
    # Специфичные вирусы — до общего "pneumonia"
    if "covid" in f:
        return "COVID-19"
    if "mers" in f:
        return "MERS"
    if "sars" in f:
        return "SARS"
    if "no finding" in f or f == "normal":
        return "Normal"
    if "tuberculosis" in f or f == "tb":
        return "Tuberculosis"
    if "pneumonia" in f:
        return "Pneumonia"
    return "Other"


def age_group(age):
    if age is None:
        return "Unknown"
    try:
        a = float(age)
    except (TypeError, ValueError):
        return "Unknown"
    if a < 0 or a > 120:
        return "Unknown"
    if a < 18:
        return "0-17"
    if a < 30:
        return "18-29"
    if a < 45:
        return "30-44"
    if a < 60:
        return "45-59"
    if a < 75:
        return "60-74"
    return "75+"


unify_udf = F.udf(unify_finding, StringType())
age_group_udf = F.udf(age_group, StringType())

sex_mode = (
    raw.filter(F.col("sex").isin("M", "F"))
    .groupBy("sex").count().orderBy(F.desc("count")).first()["sex"]
)
median_age = float(age_stats["median"]) if age_stats["median"] is not None else 54.0
view_mode = (
    raw.filter(F.col("view").isNotNull() & (F.trim(F.col("view")) != ""))
    .groupBy("view").count().orderBy(F.desc("count")).first()["view"]
)
print(f"Impute strategy -> sex={sex_mode}, age_median={median_age}, view={view_mode}")

df = (
    raw.select("patientid", "age", "sex", "finding", "view", "date", "modality", "filename", "location")
    .withColumn("age", F.col("age").cast("double"))
    .withColumn("age", F.when((F.col("age") < 0) | (F.col("age") > 120), None).otherwise(F.col("age")))
    .withColumn("age", F.coalesce(F.col("age"), F.lit(median_age)))
    .withColumn("sex", F.when(F.col("sex").isin("M", "F"), F.col("sex")).otherwise(F.lit(sex_mode)))
    .withColumn(
        "view",
        F.when(F.col("view").isNull() | (F.trim(F.col("view")) == ""), F.lit(view_mode)).otherwise(F.trim(F.col("view"))),
    )
    .withColumn("finding_raw", F.col("finding"))
    .withColumn("diagnosis", unify_udf(F.col("finding")))
    .withColumn("age_group", age_group_udf(F.col("age")))
    .withColumn(
        "date_parsed",
        F.coalesce(
            F.try_to_timestamp(F.col("date"), F.lit("MMMM d, yyyy")),
            F.try_to_timestamp(F.col("date"), F.lit("yyyy-MM-dd")),
            F.try_to_timestamp(F.col("date"), F.lit("yyyy")),
            F.try_to_timestamp(F.concat(F.col("date"), F.lit("-01-01")), F.lit("yyyy-MM-dd")),
        ),
    )
    .withColumn(
        "year_month",
        F.when(F.col("date_parsed").isNotNull(), F.date_format("date_parsed", "yyyy-MM")).otherwise(F.lit("Unknown")),
    )
    .dropDuplicates(["patientid", "filename", "view", "date"])
)

print(f"До: {raw.count()} | После: {df.count()}")
df.groupBy("diagnosis").count().orderBy(F.desc("count")).show(truncate=False)
df.createOrReplaceTempView("covid_xray")"""
    ),
    md(
        """## 5. SQL-аналитика (5 обязательных запросов)

1. Базовая статистика по диагнозам  
2. Распределение по полу и диагнозам  
3. Оконная функция: топ-3 по возрасту в каждой группе диагнозов  
4. Временные тренды по датам исследований  
5. Статистика по проекциям снимков и связь с диагнозами"""
    ),
    code(
        r'''# Запрос 1. Базовая статистика по диагнозам
q1 = spark.sql("""
SELECT
    diagnosis,
    COUNT(*) AS studies,
    COUNT(DISTINCT patientid) AS patients,
    ROUND(AVG(age), 1) AS avg_age,
    ROUND(MIN(age), 1) AS min_age,
    ROUND(MAX(age), 1) AS max_age,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_studies
FROM covid_xray
GROUP BY diagnosis
ORDER BY studies DESC
""")
q1.show(truncate=False)
q1.toPandas().to_csv(OUT_DIR / "q1_diagnosis_stats.csv", index=False)'''
    ),
    code(
        r'''# Запрос 2. Распределение по полу и диагнозам
q2 = spark.sql("""
SELECT diagnosis, sex, COUNT(*) AS studies, ROUND(AVG(age), 1) AS avg_age
FROM covid_xray
GROUP BY diagnosis, sex
ORDER BY diagnosis, sex
""")
q2.show(truncate=False)
q2.toPandas().to_csv(OUT_DIR / "q2_sex_diagnosis.csv", index=False)'''
    ),
    code(
        r'''# Запрос 3. Оконная функция — топ-3 по возрасту в каждой группе диагнозов
q3 = spark.sql("""
SELECT diagnosis, patientid, age, sex, view, year_month
FROM (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY diagnosis ORDER BY age DESC, patientid) AS rn
    FROM covid_xray
) t
WHERE rn <= 3
ORDER BY diagnosis, age DESC
""")
q3.show(50, truncate=False)
q3.toPandas().to_csv(OUT_DIR / "q3_top3_age_by_diagnosis.csv", index=False)'''
    ),
    code(
        r'''# Запрос 4. Временные тренды по датам исследований
q4 = spark.sql("""
SELECT
    year_month,
    COUNT(*) AS studies,
    SUM(CASE WHEN diagnosis = 'COVID-19' THEN 1 ELSE 0 END) AS covid_studies,
    SUM(CASE WHEN diagnosis = 'Pneumonia' THEN 1 ELSE 0 END) AS pneumonia_studies,
    COUNT(DISTINCT patientid) AS patients
FROM covid_xray
WHERE year_month != 'Unknown'
GROUP BY year_month
ORDER BY year_month
""")
q4.show(50, truncate=False)
q4.toPandas().to_csv(OUT_DIR / "q4_time_trends.csv", index=False)'''
    ),
    code(
        r'''# Запрос 5. Проекции снимков и связь с диагнозами
q5 = spark.sql("""
SELECT
    view,
    diagnosis,
    COUNT(*) AS studies,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY view), 2) AS pct_within_view
FROM covid_xray
GROUP BY view, diagnosis
ORDER BY view, studies DESC
""")
q5.show(50, truncate=False)
q5.toPandas().to_csv(OUT_DIR / "q5_view_diagnosis.csv", index=False)'''
    ),
    md(
        """## 6. Обработка в PySpark
Фильтрация выборки для мониторинга (COVID-19, возраст ≥ 50, основные проекции) и сохранение в Parquet."""
    ),
    code(
        r"""filtered = df.filter(
    (F.col("diagnosis") == "COVID-19")
    & (F.col("age") >= 50)
    & (F.col("view").isin("PA", "AP", "AP Supine", "AP Erect"))
)
print("Filtered rows:", filtered.count())

parquet_path = OUT_DIR / "covid_xray_clean.parquet"
filtered_path = OUT_DIR / "covid19_age50plus.parquet"
df.write.mode("overwrite").parquet(str(parquet_path))
filtered.write.mode("overwrite").parquet(str(filtered_path))

check = spark.read.parquet(str(parquet_path))
print(f"Parquet OK: {check.count()} rows, {len(check.columns)} cols")
print("Saved:", parquet_path)
print("Saved:", filtered_path)"""
    ),
    md(
        """## 7. Визуализация
Четыре обязательных графика: pie диагнозов, bar возрастных групп, line временных трендов, heatmap проекций × диагнозов."""
    ),
    code(
        r"""# toPandas: без timestamp-колонок (совместимость Spark 4 / pandas)
pdf = df.select(
    "patientid", "age", "sex", "diagnosis", "age_group", "view", "year_month", "finding_raw"
).toPandas()

# 1. Круговая диаграмма диагнозов
diag_counts = pdf["diagnosis"].value_counts()
fig, ax = plt.subplots(figsize=(9, 7))
ax.pie(diag_counts.values, labels=diag_counts.index, autopct="%1.1f%%",
       colors=sns.color_palette("Set2", n_colors=len(diag_counts)), startangle=90)
ax.set_title("Распределение диагнозов (унифицированные)")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_diagnosis_pie.png", dpi=150)
plt.show()

# 2. Столбчатая по возрастным группам
order = ["0-17", "18-29", "30-44", "45-59", "60-74", "75+", "Unknown"]
age_counts = pdf["age_group"].value_counts().reindex([o for o in order if o in set(pdf["age_group"])])
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x=age_counts.index, y=age_counts.values, ax=ax, palette="Blues_d")
ax.set_title("Распределение по возрастным группам")
ax.set_xlabel("Возрастная группа")
ax.set_ylabel("Количество исследований")
fig.tight_layout()
fig.savefig(FIG_DIR / "02_age_groups_bar.png", dpi=150)
plt.show()

# 3. Временные тренды
trend = q4.toPandas()
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(trend["year_month"], trend["studies"], marker="o", label="Все исследования")
ax.plot(trend["year_month"], trend["covid_studies"], marker="s", label="COVID-19")
ax.set_title("Временные тренды исследований")
ax.set_xlabel("Год-месяц")
ax.set_ylabel("Количество")
ax.tick_params(axis="x", rotation=45)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "03_time_trends.png", dpi=150)
plt.show()

# 4. Heatmap диагнозы × проекции
heat = pdf.groupby(["view", "diagnosis"]).size().unstack(fill_value=0)
top_views = pdf["view"].value_counts().head(6).index.tolist()
heat = heat.loc[[v for v in top_views if v in heat.index]]
fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(heat, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
ax.set_title("Heatmap: диагнозы × проекции снимков")
ax.set_xlabel("Диагноз")
ax.set_ylabel("Проекция (view)")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_view_diagnosis_heatmap.png", dpi=150)
plt.show()"""
    ),
    md(
        """## 8. Выводы

1. В датасете доминирует класс **COVID-19** после унификации иерархических лейблов `finding`.  
2. Средний/медианный возраст пациентов около **50+** лет; для COVID-19 доля исследований 50+ значима — это важный сигнал для эпидемиологического мониторинга.  
3. Основные проблемы данных — пропуски `age`/`sex` и неоднородные даты/диагнозы; без предобработки SQL-аналитика была бы смещена.  
4. Проекции **PA/AP/AP Supine** покрывают основную массу снимков и коррелируют с клиническим контекстом (в т.ч. тяжёлые случаи в supine).  
5. Сохранение в **Parquet** даёт колонночный формат, удобный для повторных Spark/BI-запросов.

### Рекомендации
- Валидировать метаданные на этапе сбора (обязательные age/sex/date в ISO).  
- Вести справочник диагнозов вместо свободного текста.  
- Масштабировать пайплайн на кластер Spark при росте объёма изображений/метаданных."""
    ),
    code(
        r"""spark.stop()
print("SparkSession остановлена. Проект выполнен.")"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

out = ROOT / "analysis.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print("Wrote", out, "cells=", len(cells))
