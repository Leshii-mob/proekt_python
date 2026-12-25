"""Подготовка объявлений о жилье. Вариант заданий ЛР4 и ЛР7 для Bengaluru."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

SEED = 42
TARGET = "price"
COLUMNS = ["area_type", "availability", "location", "size", "society",
           "total_sqft", "bath", "balcony", TARGET]
NUM = ["log_area", "rooms", "bath", "balcony"]
CAT = ["area_type", "location", "plan", "ready_year"]
FLAGS = ["area_range", "area_missing", "bath_missing", "balcony_missing",
         "rooms_missing", "society_missing"]
INPUTS = NUM + CAT + FLAGS
FEATURES = {
    "rooms": "Число из size. Для 1 RK это одна комната, а не отдельная спальня.",
    "plan": "Обозначение планировки из size (BHK, Bedroom или RK).",
    "ready_year": "Год готовности или статус. Дату сделки из него получить нельзя.",
    "area_range": "Вместо точной площади указан диапазон.",
    "log_area": "Натуральный логарифм от 1 + площади в кв. футах.",
    "area_missing": "Площадь отсутствует или единица требует уточнения.",
    "bath_missing": "В исходной строке не указано число ванных.",
    "balcony_missing": "В исходной строке не указано число балконов.",
    "rooms_missing": "Число комнат неизвестно.",
    "society_missing": "Не указано название жилого комплекса.",
}


def read_data(source):
    """Прочитать CSV по схеме ЛР4. Отсутствие столбца объяснит validate."""
    try:
        return pd.read_csv(source, sep=",", encoding="utf-8-sig", decimal=".",
                           na_values=["NA", "N/A", "null", "?", "-", ""],
                           usecols=lambda col: col in COLUMNS, low_memory=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError("Пустой CSV, нет заголовка и строк.") from error


def validate(df):
    """Проверить структуру и допустимость чисел, не меняя исходную таблицу."""
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        raise ValueError("Отсутствуют столбцы " + ", ".join(missing))
    if df.empty:
        raise ValueError("Пустая таблица. Нужна хотя бы одна строка.")
    d = df[COLUMNS].copy()
    for col in ["bath", "balcony", TARGET]:
        try:
            s = pd.to_numeric(d[col], errors="raise").astype("float64")
        except (ValueError, TypeError) as error:
            raise ValueError(f"В {col} ожидается число или пропуск. {error}") from error
        values = s.dropna()
        if not np.isfinite(values).all():
            raise ValueError(f"Бесконечное значение в {col}.")
        if col == TARGET and (values.empty or (values <= 0).any()):
            raise ValueError("Нужна хотя бы одна цена. Все известные price должны быть > 0.")
        if col != TARGET and ((values < 0) | (values % 1 != 0)).any():
            raise ValueError(f"В {col} допустимы только целые числа от нуля.")
        d[col] = s
    return d


def fix_types(df):
    """Почистить пробелы и регистр, снизить расход памяти (ЛР4, ЛР7 §§ 3–4)."""
    d = df.copy()
    for col in ["area_type", "availability", "location", "size", "society", "total_sqft"]:
        d[col] = (d[col].astype("string").str.strip()
                  .str.replace(r"\s+", " ", regex=True).replace("", pd.NA))
    d["location"] = d["location"].str.lower()
    d["area_type"] = d["area_type"].str.lower().astype("category")
    for col in ["bath", "balcony"]:
        d[col] = pd.to_numeric(d[col], downcast="float")
    return d


def remove_duplicates(df):
    """Нет ID квартиры. Оставить первое совпадение по всем девяти полям."""
    return df.drop_duplicates(keep="first").copy()


def handle_missing(df):
    """Не выдумывать цены. Флаги строить до заполнения (ЛР7 § 6)."""
    d = df.dropna(subset=[TARGET]).copy()
    for col in ["bath", "balcony", "society"]:
        d[col + "_missing"] = d[col].isna().astype("int8")
    for col in ["society", "location", "availability", "size"]:
        d[col] = d[col].fillna("unknown")
    d["area_type"] = d["area_type"].astype("string").fillna("unknown").astype("category")
    return d


def parse_area(s):
    """Перевести числа, интервалы и однозначные единицы в квадратные футы."""
    text = s.astype("string").str.lower().str.replace(r"\s+", "", regex=True)
    number = r"(\d+(?:\.\d+)?)"
    parts = text.str.extract("^" + number + "(?:-" + number + r")?([a-z.]*)$")
    left = pd.to_numeric(parts[0]).astype(float)
    right = pd.to_numeric(parts[1]).astype(float).fillna(left)
    units = {"": 1.0, "sq.ft": 1.0, "sqft": 1.0, "sq.meter": 1 / 0.3048**2,
             "sq.yards": 9.0, "acres": 43560.0}
    # Локальные единицы оставляем для проверки, не приравниваем к кв. футам.
    known = list(units) + ["perch", "cents", "guntha", "grounds"]
    bad = s.notna() & (~parts[2].isin(known) | (left <= 0) | (right < left))
    if bad.any():
        raise ValueError(f"Проверьте total_sqft. Примеры ошибок {s[bad].head(3).tolist()}")
    return ((left + right) / 2 * parts[2].map(units)).astype(float)


def parse_availability(s):
    """19-Dec трактуем как декабрь 2019 года. Разбор не зависит от языка ОС."""
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    text = s.str.lower()
    parts = text.str.extract(r"^(\d{2})-([a-z]{3})$")
    month = parts[1].map({m: f"{i:02}" for i, m in enumerate(months, 1)})
    dates = pd.to_datetime("20" + parts[0] + "-" + month, format="%Y-%m", errors="coerce")
    status = text.map({"ready to move": "ready", "immediate possession": "immediate",
                       "unknown": "unknown"})
    bad = dates.isna() & status.isna()
    if bad.any():
        raise ValueError(f"Неизвестный формат availability {s[bad].head(3).tolist()}")
    period = dates.dt.strftime("%Y-%m").fillna(status)
    year = dates.dt.year.astype("Int64").astype("string").fillna(status)
    return period, year


def add_features(df):
    """Разобрать планировку, площадь и срок готовности (ЛР7 §§ 4, 5, 9)."""
    d = df.copy()
    size = d["size"].str.upper().str.extract(r"^(\d+)\s*(BHK|BEDROOM|RK)$")
    d["rooms"] = pd.to_numeric(size[0], downcast="float").astype("float32")
    bad = (d["size"] != "unknown") & (d["rooms"].isna() | (d["rooms"] < 1))
    if bad.any():
        raise ValueError(f"Проверьте size {d.loc[bad, 'size'].head(3).tolist()}")
    d["plan"] = size[1].fillna("unknown")
    d["rooms_missing"] = d["rooms"].isna().astype("int8")
    d["availability"], d["ready_year"] = parse_availability(d["availability"])
    d["area_range"] = d["total_sqft"].str.contains("-", regex=False, na=False).astype("int8")
    d["total_sqft"] = parse_area(d["total_sqft"])
    d["area_missing"] = d["total_sqft"].isna().astype("int8")
    return d


def iqr_bounds(s, k=1.5):
    """Границы Тьюки из ЛР7, раздел 8."""
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def outlier_flags(s):
    """Два диагностических метода. Эти маски не попадают в признаки."""
    lo, hi = iqr_bounds(s)
    std = s.std()
    z = (s - s.mean()) / std if std > 0 else s * 0
    return pd.DataFrame({"IQR": (s < lo) | (s > hi), "z_score": z.abs() > 3}).fillna(False)


def handle_outliers(df):
    """Сжать правый хвост площади без отбора по цене или по статистике test."""
    d = df.copy()
    d["log_area"] = np.log1p(d["total_sqft"])
    return d


def clean(df):
    """Только фиксированные правила. Индекс сохраняет связь с исходной строкой."""
    return (df.pipe(validate).pipe(fix_types).pipe(remove_duplicates)
            .pipe(handle_missing).pipe(add_features).pipe(handle_outliers))


def split_data(d):
    """Разбить объявления на 80/20 до вычисления статистик, без стратификации."""
    if len(d) < 2:
        raise ValueError("После очистки для разбиения нужно хотя бы две строки.")
    return train_test_split(d[INPUTS], d[TARGET], test_size=0.2, random_state=SEED)


def build_preprocessor():
    """Вариант ColumnTransformer из ЛР7 § 13. Обучение выполнит вызывающий код."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", RobustScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown",
                                 keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT),
                              ("flag", "passthrough", FLAGS)], remainder="drop")


def prepare_matrices(preprocessor, X_train, X_test):
    """Обучить на train, вернуть две конечные числовые таблицы в одном порядке."""
    train = preprocessor.fit_transform(X_train)
    test = preprocessor.transform(X_test)
    names = preprocessor.get_feature_names_out()
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("В матрицах обнаружены пропуски или бесконечные значения.")
    return (pd.DataFrame(train, columns=names, index=X_train.index),
            pd.DataFrame(test, columns=names, index=X_test.index))


def filled_table(d, preprocessor):
    """Вернуть таблицу до масштабирования с теми же медианами, что в конвейере."""
    result = d.copy()
    imputer = preprocessor.named_transformers_["num"].named_steps["impute"]
    result[NUM] = imputer.transform(d[NUM])
    result["total_sqft"] = result["total_sqft"].fillna(np.expm1(result["log_area"]))
    return result

