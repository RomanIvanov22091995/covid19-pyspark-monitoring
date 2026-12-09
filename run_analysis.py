#!/usr/bin/env python3
"""
COVID-19 Chest X-Ray Metadata Analysis Pipeline (PySpark)
Эпидемиологический мониторинг на основе метаданных рентгеновских снимков.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# --- Java / Spark env (локальный Temurin JDK в .jdk/) ---
ROOT = Path(__file__).resolve().parent
JDK_HOME = ROOT / ".jdk" / "jdk-17.0.21.1+2" / "Contents" / "Home"
if JDK_HOME.exists():
    os.environ["JAVA_HOME"] = str(JDK_HOME)
    os.environ["PATH"] = str(JDK_HOME / "bin") + os.pathsep + os.environ.get("PATH", "")

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

DATA_PATH = ROOT / "data" / "metadata.csv"
OUT_DIR = ROOT / "output"
FIG_DIR = ROOT / "figures"
PARQUET_DIR = OUT_DIR / "covid_xray_clean.parquet"

for d in (OUT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.figsize": (10, 6),
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "font.size": 11,
    }
)


def create_spark() -> SparkSession:
    spark = (
        SparkSession.builder.appName("COVID19-Epidemiological-Monitoring")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ---------- UDF: унификация диагнозов ----------
def unify_finding(finding: str | None) -> str:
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


# ---------- UDF: возрастные группы ----------
def age_group(age) -> str:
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


def parse_study_date(date_str: str | None):
    """Парсинг разнородных дат датасета в timestamp."""
    if date_str is None:
        return None
    s = str(date_str).strip()
    if not s:
        return None
    # год-only
    if len(s) == 4 and s.isdigit():
        return f"{s}-01-01"
    # уже ISO-like
    return s


def main() -> None:
    print("=" * 70)
    print("1. Подготовка среды: SparkSession")
    print("=" * 70)
    spark = create_spark()
    print(f"Spark version: {spark.version}")
    print(f"JAVA_HOME: {os.environ.get('JAVA_HOME')}")

    # ---------- Load ----------
    print("\n" + "=" * 70)
    print("2. Загрузка данных")
    print("=" * 70)
    raw = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .option("quote", '"')
        .csv(str(DATA_PATH))
    )
    # убрать пустую колонку в конце CSV
    empty_cols = [c for c in raw.columns if c is None or c.strip() == ""]
    if empty_cols:
        raw = raw.drop(*empty_cols)

    print(f"Строк: {raw.count()}, колонок: {len(raw.columns)}")
    raw.printSchema()

    # ---------- Quality analysis (до очистки) ----------
    print("\n" + "=" * 70)
    print("3. Анализ качества данных (пропуски / аномалии)")
    print("=" * 70)
    total = raw.count()
    missing_rows = []
    for c in raw.columns:
        nulls = raw.filter(F.col(c).isNull() | (F.trim(F.col(c)) == "")).count()
        missing_rows.append((c, nulls, round(100.0 * nulls / total, 2)))
    missing_pdf = pd.DataFrame(missing_rows, columns=["column", "nulls", "pct"])
    missing_pdf = missing_pdf.sort_values("pct", ascending=False)
    print(missing_pdf.head(15).to_string(index=False))
    missing_pdf.to_csv(OUT_DIR / "missing_values_report.csv", index=False)

    # аномалии возраста
    age_num = raw.withColumn("age_num", F.col("age").cast("double"))
    anomalies = age_num.filter(
        F.col("age_num").isNotNull()
        & ((F.col("age_num") < 0) | (F.col("age_num") > 120))
    ).count()
    print(f"\nАномальные значения age (<0 или >120): {anomalies}")

    age_stats = age_num.select(
        F.count("age_num").alias("n"),
        F.avg("age_num").alias("mean"),
        F.expr("percentile_approx(age_num, 0.5)").alias("median"),
        F.min("age_num").alias("min"),
        F.max("age_num").alias("max"),
    ).collect()[0]
    print(
        f"Age stats: n={age_stats['n']}, mean={age_stats['mean']:.2f}, "
        f"median={age_stats['median']}, min={age_stats['min']}, max={age_stats['max']}"
    )

    # ---------- Preprocessing ----------
    print("\n" + "=" * 70)
    print("4. Предобработка данных")
    print("=" * 70)

    unify_udf = F.udf(unify_finding, StringType())
    age_group_udf = F.udf(age_group, StringType())

    # мода пола
    sex_mode = (
        raw.filter(F.col("sex").isin("M", "F"))
        .groupBy("sex")
        .count()
        .orderBy(F.desc("count"))
        .first()["sex"]
    )
    median_age = float(age_stats["median"]) if age_stats["median"] is not None else 54.0
    view_mode = (
        raw.filter(F.col("view").isNotNull() & (F.trim(F.col("view")) != ""))
        .groupBy("view")
        .count()
        .orderBy(F.desc("count"))
        .first()["view"]
    )
    print(f"Impute: sex mode={sex_mode}, age median={median_age}, view mode={view_mode}")

    df = (
        raw.select(
            "patientid",
            "age",
            "sex",
            "finding",
            "view",
            "date",
            "modality",
            "filename",
            "location",
        )
        .withColumn("age", F.col("age").cast("double"))
        # аномалии возраста -> null, затем median
        .withColumn(
            "age",
            F.when((F.col("age") < 0) | (F.col("age") > 120), None).otherwise(F.col("age")),
        )
        .withColumn("age", F.coalesce(F.col("age"), F.lit(median_age)))
        .withColumn(
            "sex",
            F.when(F.col("sex").isin("M", "F"), F.col("sex")).otherwise(F.lit(sex_mode)),
        )
        .withColumn(
            "view",
            F.when(
                F.col("view").isNull() | (F.trim(F.col("view")) == ""), F.lit(view_mode)
            ).otherwise(F.trim(F.col("view"))),
        )
        .withColumn("finding_raw", F.col("finding"))
        .withColumn("diagnosis", unify_udf(F.col("finding")))
        .withColumn("age_group", age_group_udf(F.col("age")))
        # Spark 4: try_to_timestamp возвращает NULL на невалидных строках (не падает)
        .withColumn(
            "date_parsed",
            F.coalesce(
                F.try_to_timestamp(F.col("date"), F.lit("MMMM d, yyyy")),
                F.try_to_timestamp(F.col("date"), F.lit("yyyy-MM-dd")),
                F.try_to_timestamp(F.col("date"), F.lit("yyyy")),
                F.try_to_timestamp(F.concat(F.col("date"), F.lit("-01-01")), F.lit("yyyy-MM-dd")),
            ),
        )
        .withColumn("study_year", F.year("date_parsed"))
        .withColumn("study_month", F.month("date_parsed"))
        .withColumn(
            "year_month",
            F.when(
                F.col("date_parsed").isNotNull(),
                F.date_format("date_parsed", "yyyy-MM"),
            ).otherwise(F.lit("Unknown")),
        )
        .dropDuplicates(["patientid", "filename", "view", "date"])
    )

    before = raw.count()
    after = df.count()
    print(f"До очистки: {before}, после (dedup + select): {after}, удалено дублей/строк: {before - after}")
    print("Диагнозы после унификации:")
    df.groupBy("diagnosis").count().orderBy(F.desc("count")).show(truncate=False)

    df.createOrReplaceTempView("covid_xray")

    # ---------- SQL analytics ----------
    print("\n" + "=" * 70)
    print("5. SQL-аналитика (5 обязательных запросов)")
    print("=" * 70)

    q1 = spark.sql(
        """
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
        """
    )
    print("\nЗапрос 1. Базовая статистика по диагнозам:")
    q1.show(truncate=False)
    q1.toPandas().to_csv(OUT_DIR / "q1_diagnosis_stats.csv", index=False)

    q2 = spark.sql(
        """
        SELECT
            diagnosis,
            sex,
            COUNT(*) AS studies,
            ROUND(AVG(age), 1) AS avg_age
        FROM covid_xray
        GROUP BY diagnosis, sex
        ORDER BY diagnosis, sex
        """
    )
    print("\nЗапрос 2. Распределение по полу и диагнозам:")
    q2.show(truncate=False)
    q2.toPandas().to_csv(OUT_DIR / "q2_sex_diagnosis.csv", index=False)

    q3 = spark.sql(
        """
        SELECT diagnosis, patientid, age, sex, view, year_month
        FROM (
            SELECT
                *,
                ROW_NUMBER() OVER (PARTITION BY diagnosis ORDER BY age DESC, patientid) AS rn
            FROM covid_xray
        ) t
        WHERE rn <= 3
        ORDER BY diagnosis, age DESC
        """
    )
    print("\nЗапрос 3. Топ-3 по возрасту в каждой группе диагнозов (оконная функция):")
    q3.show(50, truncate=False)
    q3.toPandas().to_csv(OUT_DIR / "q3_top3_age_by_diagnosis.csv", index=False)

    q4 = spark.sql(
        """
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
        """
    )
    print("\nЗапрос 4. Временные тренды по датам исследований:")
    q4.show(50, truncate=False)
    q4.toPandas().to_csv(OUT_DIR / "q4_time_trends.csv", index=False)

    q5 = spark.sql(
        """
        SELECT
            view,
            diagnosis,
            COUNT(*) AS studies,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY view), 2) AS pct_within_view
        FROM covid_xray
        GROUP BY view, diagnosis
        ORDER BY view, studies DESC
        """
    )
    print("\nЗапрос 5. Проекции снимков и связь с диагнозами:")
    q5.show(50, truncate=False)
    q5.toPandas().to_csv(OUT_DIR / "q5_view_diagnosis.csv", index=False)

    # ---------- PySpark processing ----------
    print("\n" + "=" * 70)
    print("6. Обработка в PySpark: фильтрация + Parquet")
    print("=" * 70)

    # критерий: COVID-19, возраст >= 50, основные проекции
    filtered = df.filter(
        (F.col("diagnosis") == "COVID-19")
        & (F.col("age") >= 50)
        & (F.col("view").isin("PA", "AP", "AP Supine", "AP Erect"))
    )
    print(f"Отфильтровано COVID-19, age>=50, основные проекции: {filtered.count()} записей")

    # сохранить полный очищенный датасет и выборку
    if PARQUET_DIR.exists():
        import shutil

        shutil.rmtree(PARQUET_DIR)
    df.write.mode("overwrite").parquet(str(PARQUET_DIR))
    filtered_path = OUT_DIR / "covid19_age50plus.parquet"
    if filtered_path.exists():
        import shutil

        shutil.rmtree(filtered_path)
    filtered.write.mode("overwrite").parquet(str(filtered_path))
    print(f"Сохранено: {PARQUET_DIR}")
    print(f"Сохранено: {filtered_path}")

    # проверка чтения parquet
    check = spark.read.parquet(str(PARQUET_DIR))
    print(f"Проверка Parquet: {check.count()} строк, {len(check.columns)} колонок")

    # ---------- Visualizations ----------
    print("\n" + "=" * 70)
    print("7. Визуализация")
    print("=" * 70)

    # toPandas падает на timestamp+timezone в связке Spark4/pandas — берём нужные колонки
    pdf = (
        df.select(
            "patientid",
            "age",
            "sex",
            "diagnosis",
            "age_group",
            "view",
            "year_month",
            "finding_raw",
        )
        .toPandas()
    )

    # 1. Pie: диагнозы
    diag_counts = pdf["diagnosis"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = sns.color_palette("Set2", n_colors=len(diag_counts))
    wedges, texts, autotexts = ax.pie(
        diag_counts.values,
        labels=diag_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.75,
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax.set_title("Распределение диагнозов (унифицированные)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_diagnosis_pie.png", dpi=150)
    plt.close(fig)
    print("Saved 01_diagnosis_pie.png")

    # 2. Bar: возрастные группы
    order = ["0-17", "18-29", "30-44", "45-59", "60-74", "75+", "Unknown"]
    age_counts = pdf["age_group"].value_counts().reindex([o for o in order if o in pdf["age_group"].unique()])
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=age_counts.index, y=age_counts.values, ax=ax, palette="Blues_d")
    ax.set_title("Распределение исследований по возрастным группам")
    ax.set_xlabel("Возрастная группа")
    ax.set_ylabel("Количество исследований")
    for i, v in enumerate(age_counts.values):
        ax.text(i, v + max(age_counts.values) * 0.01, str(int(v)), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_age_groups_bar.png", dpi=150)
    plt.close(fig)
    print("Saved 02_age_groups_bar.png")

    # 3. Time trends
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
    plt.close(fig)
    print("Saved 03_time_trends.png")

    # 4. Heatmap view x diagnosis
    heat = (
        pdf.groupby(["view", "diagnosis"])
        .size()
        .unstack(fill_value=0)
    )
    # топ проекций
    top_views = pdf["view"].value_counts().head(6).index.tolist()
    heat = heat.loc[[v for v in top_views if v in heat.index]]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(heat, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title("Heatmap: диагнозы × проекции снимков")
    ax.set_xlabel("Диагноз")
    ax.set_ylabel("Проекция (view)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_view_diagnosis_heatmap.png", dpi=150)
    plt.close(fig)
    print("Saved 04_view_diagnosis_heatmap.png")

    # ---------- Summary metrics for presentation ----------
    summary = {
        "total_raw": before,
        "total_clean": after,
        "covid_share_pct": round(100.0 * (pdf["diagnosis"] == "COVID-19").mean(), 1),
        "median_age": median_age,
        "sex_mode": sex_mode,
        "missing_age_pct_raw": round(
            missing_pdf.loc[missing_pdf["column"] == "age", "pct"].values[0], 1
        ),
        "missing_sex_pct_raw": round(
            missing_pdf.loc[missing_pdf["column"] == "sex", "pct"].values[0], 1
        ),
        "covid_age50plus": filtered.count(),
        "top_view": view_mode,
    }
    pd.Series(summary).to_csv(OUT_DIR / "summary_metrics.csv")
    print("\nSummary metrics:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # ключевые выводы
    covid_pdf = pdf[pdf["diagnosis"] == "COVID-19"]
    over50 = (covid_pdf["age"] >= 50).mean() * 100
    print(f"\nДоля COVID-19 пациентов/снимков age>=50: {over50:.1f}%")
    print(f"Средний возраст COVID-19: {covid_pdf['age'].mean():.1f}")

    print("\nГотово. Артефакты в output/ и figures/")
    spark.stop()


if __name__ == "__main__":
    main()
