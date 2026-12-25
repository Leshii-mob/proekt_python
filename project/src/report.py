"""Автоматическая сборка отчёта из CSV по лекции 4, раздел 16."""

from pathlib import Path
import sys

import joblib
import matplotlib
import pandas as pd

if __name__ == "__main__":
    matplotlib.use("Agg")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from src import prep
from src.plots import PLOTS, plot
from src.tables import make_tables, write_excel


def make_report(source, target):
    """Прочитать выгрузку, подготовить выборки и записать все результаты в target."""
    source, target = Path(source), Path(target)
    raw = prep.read_data(source)
    data = prep.clean(raw)
    X_train, X_test, y_train, y_test = prep.split_data(data)
    preprocessor = prep.build_preprocessor()
    train, test = prep.prepare_matrices(preprocessor, X_train, X_test)
    filled = prep.filled_table(data, preprocessor)
    tables = make_tables(raw, filled, train.columns, len(train), len(test))

    target.mkdir(parents=True, exist_ok=True)
    write_excel(tables, target / "report.xlsx")
    tables["summary"].to_csv(target / "summary.csv", index=False, encoding="utf-8-sig")
    for name, part in {"cleaned": filled, "X_train": train, "X_test": test,
                       "y_train": y_train, "y_test": y_test}.items():
        part.to_csv(target / f"{name}.csv", index=False, encoding="utf-8-sig")
    # Номера исходных строк вынесены отдельно, в X они не попадают.
    ids = pd.concat([pd.DataFrame({"split": label, "raw_index": x.index})
                     for label, x in [("train", train), ("test", test)]], ignore_index=True)
    ids.to_csv(target / "split_index.csv", index=False, encoding="utf-8-sig")
    joblib.dump(preprocessor, target / "preprocessor.joblib", compress=3)

    for name in PLOTS:
        fig = plot(name, raw, data.loc[X_train.index])
        fig.savefig(target / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return len(raw), len(filled), train.shape, test.shape


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Запуск: python src/report.py data/raw/data.csv reports")
    try:
        n, m, train_shape, test_shape = make_report(sys.argv[1], sys.argv[2])
    except (ValueError, OSError) as exc:
        sys.exit(f"Не удалось собрать отчёт. {exc}")
    print(f"Строк до очистки {n}, после {m}. X_train {train_shape}, X_test {test_shape}.")
    print("Отчёт готов в папке", Path(sys.argv[2]).resolve())

