"""Таблицы отчёта. Все статистики здесь описательные, в модель не передаются."""

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .prep import FEATURES, INPUTS, iqr_bounds, outlier_flags


def quality(df):
    """Сводка и доли пропусков. Знаменатель для всех ячеек зависит от ширины таблицы."""
    price = pd.to_numeric(df["price"], errors="raise")
    flags = outlier_flags(price)
    lo, hi = iqr_bounds(price)
    rows = [
        ("Строки", len(df)), ("Столбцы", len(df.columns)),
        ("Пропущенные ячейки", df.isna().sum().sum()),
        ("Доля пропущенных ячеек", df.isna().mean().mean()),
        ("Строки с пропусками", df.isna().any(axis=1).sum()),
        ("Полные дубликаты сверх первых", df.duplicated().sum()),
        ("Нижняя граница IQR по price", lo), ("Верхняя граница IQR по price", hi),
        ("Цена вне границ IQR", flags["IQR"].sum()),
        ("Цена с |z| > 3", flags["z_score"].sum()),
    ]
    rows.extend((f"Доля пропусков в {c}", df[c].isna().mean()) for c in df)
    return pd.DataFrame(rows, columns=["Показатель", "Значение"])


def summary(df):
    """Сводка цен в исходных единицах по типу площади и по всей таблице."""
    result = (df.groupby("area_type", observed=True)["price"]
              .agg(["size", "min", "median", "mean", "max"]).reset_index()
              .sort_values("size", ascending=False))
    result.columns = ["area_type", "rows", "price_min", "price_median", "price_mean", "price_max"]
    p = df["price"]
    total = pd.DataFrame([["Все типы", len(df), p.min(), p.median(), p.mean(), p.max()]],
                         columns=result.columns)
    return pd.concat([result, total], ignore_index=True).round(2)


def make_tables(raw, filled, names, n_train, n_test):
    """Собрать итоговые листы. Пустая ячейка сводной таблицы означает отсутствие группы."""
    pivot = filled.pivot_table(index="area_type", columns="plan", values="price",
                               aggfunc="median", observed=True).reset_index().round(2)
    features = pd.DataFrame(FEATURES.items(), columns=["Признак", "Как получен"])
    features["Входит в X"] = features["Признак"].isin(INPUTS).map({True: "Да", False: "Нет"})
    shape = pd.DataFrame({"Выборка": ["train", "test"], "Строки": [n_train, n_test],
                          "Признаки": [len(names)] * 2})
    return {"quality_before": quality(raw), "quality_after": quality(filled),
            "summary": summary(filled), "features": features, "median_price": pivot,
            "split": shape, "model_columns": pd.DataFrame({"Столбцы X": names})}


def write_excel(tables, path):
    """Сохранить таблицы с фильтрами, закреплением заголовков и удобной шириной."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
            ws = writer.sheets[name]
            ws.auto_filter.ref = ws.dimensions
            ws.sheet_view.showGridLines = False
            ws.row_dimensions[1].height = 25
            for j, cells in enumerate(ws.columns, start=1):
                width = max(len(str(cell.value)) for cell in cells) + 5
                ws.column_dimensions[get_column_letter(j)].width = min(78, max(16, width))
                for cell in cells:
                    head = cell.row == 1
                    color = "17486A" if head else ("EAF3F7" if cell.row % 2 == 0 else "FFFFFF")
                    cell.fill = PatternFill("solid", fgColor=color)
                    cell.font = Font(name="Calibri", size=11, bold=head, color="FFFFFF" if head else "14344F")
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                    if not head:
                        ws.row_dimensions[cell.row].height = 34 if name == "features" else 21
                        if name.startswith("quality") and j == 2:
                            if str(ws.cell(cell.row, 1).value).startswith("Доля"):
                                cell.number_format = "0.000%"
                        if name in ["summary", "median_price"] and cell.data_type == "n":
                            cell.number_format = "#,##0" if cells[0].value == "rows" else "#,##0.00"

