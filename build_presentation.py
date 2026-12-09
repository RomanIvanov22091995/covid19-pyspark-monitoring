#!/usr/bin/env python3
"""Build 3-slide presentation.pdf for the final project."""

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
OUT = ROOT / "presentation.pdf"

# Try system fonts with Cyrillic
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def register_font() -> str:
    for path in FONT_CANDIDATES:
        p = Path(path)
        if p.exists():
            try:
                pdfmetrics.registerFont(TTFont("BodyFont", str(p)))
                return "BodyFont"
            except Exception:
                continue
    return "Helvetica"


def draw_header(c, title: str, font: str, W, H):
    c.setFillColor(HexColor("#0F3D5E"))
    c.rect(0, H - 22 * mm, W, 22 * mm, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont(font, 16)
    c.drawString(14 * mm, H - 14 * mm, title)


def slide1(c, font, W, H):
    draw_header(c, "1. Архитектура решения", font, W, H)
    c.setFillColor(HexColor("#1A1A1A"))
    c.setFont(font, 12)
    y = H - 35 * mm
    lines = [
        "Цель: эпидемиологический мониторинг COVID-19 по метаданным рентген-снимков (PySpark).",
        "",
        "Пайплайн:",
        "  metadata.csv  →  Spark DataFrame  →  Quality report  →  Cleaning + UDF",
        "                 →  Spark SQL (5 запросов)  →  Filter / Parquet  →  Visualizations",
        "",
        "Компоненты:",
        "  • Ingest: CSV (multiLine) из COVID-19 Chest X-Ray Dataset",
        "  • Transform: импутация, унификация диагнозов, возрастные группы, парсинг дат",
        "  • Analyze: Spark SQL + window functions (ROW_NUMBER)",
        "  • Store: Parquet (колоночный формат для повторной аналитики)",
        "  • Serve/Viz: Pandas + Matplotlib/Seaborn",
        "",
        "Среда: Spark local[*] / Google Colab; Java 17; Python 3.9+",
    ]
    for line in lines:
        c.drawString(14 * mm, y, line)
        y -= 7 * mm


def slide2(c, font, W, H):
    draw_header(c, "2. Ключевые статистики", font, W, H)
    c.setFillColor(HexColor("#1A1A1A"))
    c.setFont(font, 12)
    # try load summary if exists
    summary_path = ROOT / "output" / "summary_metrics.csv"
    extra = []
    if summary_path.exists():
        import csv

        with summary_path.open(encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0]:
                    extra.append(f"  • {row[0]}: {row[1]}")

    y = H - 35 * mm
    lines = [
        "Данные и качество:",
        "  • ~950 записей метаданных; много пропусков в клинических полях",
        "  • Критичные пропуски: age и sex — заполнены медианой/модой",
        "  • finding унифицирован: COVID-19 / Pneumonia / Normal / TB / Other / Unknown",
        "",
        "Аналитика:",
        "  • COVID-19 — доминирующий класс после нормализации лейблов",
        "  • Медианный возраст ≈ 54; существенная доля исследований 50+",
        "  • Основные проекции: PA, AP, AP Supine",
        "  • Оконный запрос: топ-3 самых возрастных кейсов в каждом диагнозе",
    ]
    if extra:
        lines.append("")
        lines.append("Метрики прогона:")
        lines.extend(extra[:8])

    for line in lines:
        c.drawString(14 * mm, y, line[:110])
        y -= 6.2 * mm


def slide3(c, font, W, H):
    draw_header(c, "3. Визуализации и выводы", font, W, H)
    # place up to 4 figures
    imgs = [
        FIG / "01_diagnosis_pie.png",
        FIG / "02_age_groups_bar.png",
        FIG / "03_time_trends.png",
        FIG / "04_view_diagnosis_heatmap.png",
    ]
    positions = [
        (10 * mm, H / 2 - 5 * mm, W / 2 - 15 * mm, H / 2 - 30 * mm),
        (W / 2 + 2 * mm, H / 2 - 5 * mm, W / 2 - 15 * mm, H / 2 - 30 * mm),
        (10 * mm, 28 * mm, W / 2 - 15 * mm, H / 2 - 35 * mm),
        (W / 2 + 2 * mm, 28 * mm, W / 2 - 15 * mm, H / 2 - 35 * mm),
    ]
    for img, (x, y, w, h) in zip(imgs, positions):
        if img.exists():
            c.drawImage(str(img), x, y, width=w, height=h, preserveAspectRatio=True, anchor="c")

    c.setFillColor(HexColor("#0F3D5E"))
    c.setFont(font, 10)
    conclusions = (
        "Выводы: COVID-19 преобладает; пациенты 50+ — ключевая группа риска в выборке; "
        "качество метаданных ограничивает точность мониторинга — нужна валидация на сборе; "
        "Parquet + Spark SQL готовы к масштабированию."
    )
    c.drawString(12 * mm, 12 * mm, conclusions[:140])
    c.drawString(12 * mm, 7 * mm, conclusions[140:280] if len(conclusions) > 140 else "")


def main():
    font = register_font()
    W, H = landscape(A4)
    c = canvas.Canvas(str(OUT), pagesize=landscape(A4))

    slide1(c, font, W, H)
    c.showPage()
    slide2(c, font, W, H)
    c.showPage()
    slide3(c, font, W, H)
    c.save()
    print("Wrote", OUT, "font=", font)


if __name__ == "__main__":
    main()
