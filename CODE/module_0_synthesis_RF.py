"""
========================================================================
МОДУЛЬ 0 — ПРЕДСКАЗАНИЕ ФАЗЫ И РАЗМЕРА Fe3O4 ПО ПАРАМЕТРАМ СИНТЕЗА
Курсовая работа: «Многоуровневая система ИИ-верификации наночастиц
магнетита (Fe3O4)», Университет ИТМО, НОЦ инфохимии, 2026.

Архитектурное решение модуля (v2.4):
    - Бинарная задача классификации: «Fe3O4 vs остальные фазы»
      (а не 8-классовая, т.к. 33 магнетита из 765 = критический дисбаланс)
    - class_weight='balanced' + SMOTE на тренировочной выборке
    - GroupKFold по столбцу Reference (170 уникальных статей,
      ~4.5 строки на статью) — leak-free CV
    - Метрики: macro-F1 + per-class recall + confusion matrix +
      ROC AUC; accuracy указывается в скобках как baseline
    - Feature engineering: total_time, max_temp, n_stages,
      числовой парсинг из текстовых колонок концентрации
    - Target encoding для high-cardinality колонок (Add.1, Solvent 1,
      precursor — > 30 уникальных значений)
    - Регрессия размера: только наночастицы < 1000 нм, таргет log(size),
      метрика R^2 + MAE_nm
    - Сравнение моделей: Random Forest (основная) vs XGBoost vs
      LightGBM vs Logistic Regression (baseline)

Источник данных:
    PNNL DataHub:  https://data.pnnl.gov/group/nodes/dataset/33553
    Файл:          Iron_oxide_synthesis_dataset.xlsx
    Структура:     788 raw → 765 валидных строк, 33 признака
    Лицензия:      MIT (по README, не CC BY 4.0 как было в инструкции v2.2)
    Контакт:       Dr. Xin Zhang (xin.zhang@pnnl.gov), PNNL
    Авторы:        J. Liu, ..., K.M. Rosso, X. Zhang
    Связанная статья: Liu et al. CEJ 2023 (DOI: 10.1016/j.cej.2023.145216,
                       arXiv 2303.11244)

Автор: Suleyman Yusupov (ИТМО), научный руководитель — TBD.
Дата:  2026-04-27.
========================================================================
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------
# КОНФИГУРАЦИЯ
# ----------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Iron_oxide_synthesis_dataset.xlsx"
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
RESULTS_DIR.mkdir(exist_ok=True)

# Зерно для воспроизводимости.
RANDOM_STATE = 42

# Граница, после которой частицы считаются микроразмерными.
# Регрессию размера ограничиваем только наноразмером (< 1000 нм).
NANO_SIZE_LIMIT_NM = 1000.0

# Порог для target encoding: если уникальных значений в колонке больше — кодируем
# через target encoding, иначе one-hot.
HIGH_CARDINALITY_THRESHOLD = 30

# Колонки X-фич из датасета (по README).
NUMERIC_RAW_COLS = [
    "pH",
    "Temp.1(oC)", "Time.1",
    "Temp.2(oC)", "Time.2",
    "Temp.3(oC)", "Time.3",
    "volume1 (mL)", "volume2", "volume3",
]

CONCENTRATION_TEXT_COLS = ["[precursor]", "[Add.1]", "[Add.2]", "[Add.3]"]

CATEGORICAL_RAW_COLS = [
    "precursor",
    "Add.1", "Add.2", "Add.3",
    "Solvent 1", "Solvent 2", "Solvent 3",
]

# Колонки с метками.
TARGET_PHASE_COL = "pruduct"   # опечатка авторов датасета — оригинальное имя
TARGET_SIZE_COL = "size"
GROUP_COL = "Reference"


@dataclass
class TrainingConfig:
    """Контейнер конфигурации эксперимента Модуля 0."""

    n_folds: int = 5
    use_smote: bool = True
    save_artifacts: bool = True
    skip_xgboost: bool = False
    skip_lightgbm: bool = False
    skip_size_regression: bool = False
    metrics_log: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# ПАРСИНГ ТЕКСТОВЫХ ПОЛЕЙ В ЧИСЛА
# ----------------------------------------------------------------------


def parse_concentration(value: Any) -> float:
    """Парсит строку концентрации вида '0.05 mM', '50 mM', '0.1 M' → float (mM).

    Возвращает NaN, если строка нечисловая (например, 'source of gaseous ammonia').
    """
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    # Ищем число + единицу
    m = re.search(r"([0-9]+\.?[0-9]*)\s*(mm|m\b|μm|um)?", s)
    if not m:
        return np.nan
    try:
        v = float(m.group(1))
    except ValueError:
        return np.nan
    unit = m.group(2) or ""
    # Привести к мМ
    if unit == "m":          # M = моль/л = 1000 мМ
        v *= 1000.0
    elif unit in ("μm", "um"):
        v *= 1e-3            # μM → mM
    # 'mm' или пусто — считаем уже в мМ
    return v


def parse_size_nm(value: Any) -> float:
    """Парсит размер в нм из текстовых строк.

    Поддерживает диапазоны ('100-300 nm'), единичные значения ('30nm'),
    микроны ('2 μm', '5 mm'). Возвращает середину диапазона в нм.
    """
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().replace("\xa0", " ")
    # Сначала пробуем распознать диапазон
    m = re.search(
        r"([0-9]+\.?[0-9]*)\s*[-–~to]+\s*([0-9]+\.?[0-9]*)\s*(nm|μm|um|mm)?",
        s,
    )
    if m:
        a = float(m.group(1))
        b = float(m.group(2))
        unit = m.group(3) or "nm"
        v = (a + b) / 2.0
    else:
        m = re.search(r"([0-9]+\.?[0-9]*)\s*(nm|μm|um|mm)?", s)
        if not m:
            return np.nan
        v = float(m.group(1))
        unit = m.group(2) or "nm"
    # Привести к нм
    if unit in ("μm", "um"):
        v *= 1000.0
    elif unit == "mm":
        v *= 1_000_000.0
    return v


# ----------------------------------------------------------------------
# КАНОНИЗАЦИЯ ФАЗ И БИНАРНОЕ ТАРГЕТИРОВАНИЕ
# ----------------------------------------------------------------------


def canonicalize_phase(value: Any) -> str:
    """Приводит сырое имя фазы к канонической метке.

    Возможные канонические значения: magnetite, hematite, goethite,
    akaganeite, ferrihydrite, lepidocrocite, feooh-other, mixed, other.
    """
    if pd.isna(value):
        return "other"
    s = str(value).lower().strip()
    has_magnetite = "fe3o4" in s or "magnet" in s
    has_hematite = "hemat" in s
    has_goethite = "goeth" in s or "a-feooh" in s or "α-feooh" in s
    has_akaganeite = "akagan" in s or "b-feooh" in s or "β-feooh" in s
    has_ferrihydrite = "ferri" in s
    has_lepidocrocite = "lepido" in s or "γ-feooh" in s

    flags = sum([has_magnetite, has_hematite, has_goethite, has_akaganeite,
                 has_ferrihydrite, has_lepidocrocite])
    if flags > 1:
        return "mixed"
    if has_magnetite:
        return "magnetite"
    if has_hematite:
        return "hematite"
    if has_goethite:
        return "goethite"
    if has_akaganeite:
        return "akaganeite"
    if has_ferrihydrite:
        return "ferrihydrite"
    if has_lepidocrocite:
        return "lepidocrocite"
    if "feooh" in s or "iron(iii) hydroxide" in s:
        return "feooh-other"
    return "other"


# ----------------------------------------------------------------------
# ЗАГРУЗКА И ПРЕПРОЦЕССИНГ
# ----------------------------------------------------------------------


def load_dataset(path: Path) -> pd.DataFrame:
    """Загружает Excel и возвращает только валидные строки."""
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл датасета: {path}. "
            "Скачать с https://data.pnnl.gov/group/nodes/dataset/33553"
        )
    # Реальная шапка — на 2-й строке Excel-файла (header=1).
    df = pd.read_excel(path, sheet_name=0, header=1)
    df = df.dropna(subset=["precursor"]).reset_index(drop=True)
    print(f"[DATA] загружено {len(df)} валидных строк, {df.shape[1]} колонок")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Производит инженерию фич в соответствии с архитектурой v2.3:

    - Многостадийные Temp/Time → max_temp, total_time, n_stages.
    - Концентрационные текстовые поля → числовые в мМ.
    - Канонизация фазы → бинарный таргет is_magnetite.
    - Парсинг размера в нм.
    """
    out = df.copy()

    # Числовое преобразование числовых колонок (на случай если что-то
    # пришло как строка).
    for col in NUMERIC_RAW_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Парсинг концентраций.
    for col in CONCENTRATION_TEXT_COLS:
        if col in out.columns:
            out[col + "_mM"] = out[col].apply(parse_concentration)

    # Многостадийные параметры → агрегаты.
    temp_cols = [c for c in ("Temp.1(oC)", "Temp.2(oC)", "Temp.3(oC)") if c in out.columns]
    time_cols = [c for c in ("Time.1", "Time.2", "Time.3") if c in out.columns]
    out["max_temp"] = out[temp_cols].max(axis=1, skipna=True)
    out["total_time"] = out[time_cols].sum(axis=1, skipna=True, min_count=1)
    out["n_stages"] = out[temp_cols].notna().sum(axis=1).clip(lower=1)

    # Объёмы — суммарный объём.
    vol_cols = [c for c in ("volume1 (mL)", "volume2", "volume3") if c in out.columns]
    out["total_volume_ml"] = out[vol_cols].apply(
        lambda row: pd.to_numeric(row, errors="coerce").sum(skipna=True), axis=1
    )

    # Канонизация фазы.
    out["phase_canon"] = out[TARGET_PHASE_COL].apply(canonicalize_phase)
    out["is_magnetite"] = (out["phase_canon"] == "magnetite").astype(int)

    # Парсинг размера.
    out["size_nm"] = out[TARGET_SIZE_COL].apply(parse_size_nm)

    return out


def select_features(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Возвращает (numeric_cols, low_card_cat_cols, high_card_cat_cols).

    Решение по кодированию категориальных:
    - low_card  (≤ HIGH_CARDINALITY_THRESHOLD уникальных)  → one-hot
    - high_card (>  HIGH_CARDINALITY_THRESHOLD уникальных) → target encoding
    """
    # Числовые: исходные + инженерные.
    numeric = ["pH", "max_temp", "total_time", "n_stages", "total_volume_ml"]
    numeric += [c + "_mM" for c in CONCENTRATION_TEXT_COLS if (c + "_mM") in df.columns]
    numeric = [c for c in numeric if c in df.columns]

    low_card_cat: list[str] = []
    high_card_cat: list[str] = []
    for c in CATEGORICAL_RAW_COLS:
        if c not in df.columns:
            continue
        nunique = df[c].nunique()
        if nunique > HIGH_CARDINALITY_THRESHOLD:
            high_card_cat.append(c)
        else:
            low_card_cat.append(c)

    print(f"[FEATURES] numeric: {len(numeric)} | low-card cat: {len(low_card_cat)} | "
          f"high-card cat: {len(high_card_cat)}")
    print(f"           low-card: {low_card_cat}")
    print(f"           high-card: {high_card_cat}")
    return numeric, low_card_cat, high_card_cat


# ----------------------------------------------------------------------
# TARGET ENCODING (k-fold, без leak'а)
# ----------------------------------------------------------------------


class KFoldTargetEncoder:
    """Ручная реализация target encoding с разбиением по фолдам.

    На обучении: для каждого фолда берёт среднее таргета по остальным
    фолдам — никакой leak. На предсказании: глобальное среднее по
    обучающей выборке.

    Регуляризация — Bayesian smoothing с глобальным mean и параметром m.
    """

    def __init__(self, smoothing: float = 10.0, random_state: int = RANDOM_STATE):
        self.smoothing = smoothing
        self.random_state = random_state
        self.mapping_: dict = {}
        self.global_mean_: float = 0.0

    def _smooth_mean(self, n: int, mean: float) -> float:
        return (n * mean + self.smoothing * self.global_mean_) / (n + self.smoothing)

    def fit_transform(self, X: pd.Series, y: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
        from sklearn.model_selection import KFold

        X = X.fillna("__nan__").astype(str).reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)
        self.global_mean_ = float(y.mean())

        # Считаем глобальный mapping для inference.
        global_stats = pd.DataFrame({"x": X, "y": y}).groupby("x")["y"].agg(["mean", "count"])
        self.mapping_ = {
            cat: self._smooth_mean(int(row["count"]), float(row["mean"]))
            for cat, row in global_stats.iterrows()
        }

        # Out-of-fold encoding для тренировки.
        encoded = np.full(len(X), self.global_mean_, dtype=float)
        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        for tr_idx, val_idx in kf.split(X):
            stats = pd.DataFrame({"x": X.iloc[tr_idx], "y": y.iloc[tr_idx]}).groupby("x")["y"].agg(["mean", "count"])
            local_map = {
                cat: self._smooth_mean(int(row["count"]), float(row["mean"]))
                for cat, row in stats.iterrows()
            }
            encoded[val_idx] = X.iloc[val_idx].map(local_map).fillna(self.global_mean_).values
        return encoded

    def transform(self, X: pd.Series) -> np.ndarray:
        X = X.fillna("__nan__").astype(str)
        return X.map(self.mapping_).fillna(self.global_mean_).values


def apply_target_encoding(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    cols: list[str],
    y_train: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, KFoldTargetEncoder]]:
    """Применяет target encoding к указанным колонкам обучения и теста."""
    encoders = {}
    for col in cols:
        enc = KFoldTargetEncoder()
        df_train[col + "_te"] = enc.fit_transform(df_train[col], y_train)
        df_test[col + "_te"] = enc.transform(df_test[col])
        encoders[col] = enc
    return df_train, df_test, encoders


# ----------------------------------------------------------------------
# ПРЕПРОЦЕССОР (numeric + low-card cat)
# ----------------------------------------------------------------------


def build_preprocessor(
    numeric_cols: list[str], low_card_cat_cols: list[str], te_cols: list[str]
) -> ColumnTransformer:
    """Стандартный препроцессор: импутация + масштабирование + one-hot.

    te_cols — это уже численные колонки после target encoding.
    """
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [
        ("num", numeric_pipe, numeric_cols + te_cols),
    ]
    if low_card_cat_cols:
        transformers.append(("cat", cat_pipe, low_card_cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


# ----------------------------------------------------------------------
# МОДЕЛИ
# ----------------------------------------------------------------------


def build_random_forest():
    """Random Forest — основная модель Модуля 0 (как в Liu et al. 2023).

    class_weight='balanced' — компенсация дисбаланса 33 vs 732.
    """
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=3,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_xgboost_clf(scale_pos_weight: float):
    """XGBoost с весом положительного класса для дисбаланса."""
    import xgboost as xgb
    return xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        objective="binary:logistic",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )


def build_lightgbm_clf(scale_pos_weight: float):
    """LightGBM с весом положительного класса."""
    import lightgbm as lgb
    return lgb.LGBMClassifier(
        n_estimators=500,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def build_logistic_baseline():
    """Логистическая регрессия — базовая линия."""
    return LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


# ----------------------------------------------------------------------
# SMOTE НА ОБУЧАЮЩЕЙ ВЫБОРКЕ ВНУТРИ ФОЛДА
# ----------------------------------------------------------------------


def apply_smote(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Oversampling меньшинства методом SMOTE.

    Если imbalanced-learn не установлен — возвращает исходные данные с
    предупреждением.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        print("[SMOTE] imbalanced-learn не установлен; пропускаем oversampling.")
        return X, y
    n_minority = min(np.bincount(y))
    if n_minority < 2:
        print(f"[SMOTE] меньшинство = {n_minority} образцов; SMOTE невозможен.")
        return X, y
    k_neighbors = min(5, n_minority - 1)
    sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
    X_res, y_res = sm.fit_resample(X, y)
    print(f"[SMOTE] {np.bincount(y).tolist()} → {np.bincount(y_res).tolist()}")
    return X_res, y_res


# ----------------------------------------------------------------------
# CROSS-VALIDATION С GROUPKFOLD
# ----------------------------------------------------------------------


def evaluate_with_groupkfold(
    df_features: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    numeric_cols: list[str],
    low_card_cat_cols: list[str],
    high_card_cat_cols: list[str],
    cfg: TrainingConfig,
) -> dict[str, Any]:
    """Полный CV-цикл: GroupKFold → target encoding на тренировочных
    фолдах → препроцессор → SMOTE → 4 модели → метрики.

    Возвращает словарь с метриками по моделям и confusion matrix.
    """
    gkf = GroupKFold(n_splits=cfg.n_folds)

    fold_metrics: dict[str, list[dict]] = {
        "RandomForest": [],
        "XGBoost": [],
        "LightGBM": [],
        "LogReg": [],
    }
    fold_confmats: dict[str, list[np.ndarray]] = {k: [] for k in fold_metrics.keys()}

    pos_count = int(y.sum())
    neg_count = int(len(y) - pos_count)
    scale_pos_weight = neg_count / max(pos_count, 1)
    print(f"[BALANCE] negative={neg_count}, positive={pos_count}, "
          f"scale_pos_weight={scale_pos_weight:.2f}")

    for fold_idx, (train_idx, test_idx) in enumerate(
        gkf.split(df_features, y, groups=groups), start=1
    ):
        df_tr = df_features.iloc[train_idx].copy()
        df_te = df_features.iloc[test_idx].copy()
        y_tr = y[train_idx]
        y_te = y[test_idx]

        # Target encoding обучаем на тренировочной выборке этого фолда.
        if high_card_cat_cols:
            df_tr, df_te, _ = apply_target_encoding(df_tr, df_te, high_card_cat_cols, y_tr)
            te_cols = [c + "_te" for c in high_card_cat_cols]
        else:
            te_cols = []

        preprocessor = build_preprocessor(numeric_cols, low_card_cat_cols, te_cols)
        X_tr_proc = preprocessor.fit_transform(df_tr)
        X_te_proc = preprocessor.transform(df_te)

        # SMOTE.
        if cfg.use_smote:
            X_tr_proc, y_tr_resampled = apply_smote(X_tr_proc, y_tr)
        else:
            y_tr_resampled = y_tr

        # Модели и обучение.
        models = {"RandomForest": build_random_forest(), "LogReg": build_logistic_baseline()}
        if not cfg.skip_xgboost:
            try:
                models["XGBoost"] = build_xgboost_clf(scale_pos_weight)
            except ImportError:
                pass
        if not cfg.skip_lightgbm:
            try:
                models["LightGBM"] = build_lightgbm_clf(scale_pos_weight)
            except ImportError:
                pass

        for name, est in models.items():
            est.fit(X_tr_proc, y_tr_resampled)
            y_pred = est.predict(X_te_proc)
            y_proba = (
                est.predict_proba(X_te_proc)[:, 1]
                if hasattr(est, "predict_proba")
                else y_pred.astype(float)
            )
            cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
            fold_confmats[name].append(cm)
            metrics = {
                "fold": fold_idx,
                "macro_F1": f1_score(y_te, y_pred, average="macro", zero_division=0),
                "recall_pos": recall_score(y_te, y_pred, pos_label=1, zero_division=0),
                "recall_neg": recall_score(y_te, y_pred, pos_label=0, zero_division=0),
                "roc_auc": roc_auc_score(y_te, y_proba) if len(np.unique(y_te)) > 1 else float("nan"),
                "accuracy": accuracy_score(y_te, y_pred),
            }
            fold_metrics[name].append(metrics)

        print(f"[FOLD {fold_idx}] завершён")

    # Агрегированные метрики (среднее ± std по фолдам).
    summary: dict[str, Any] = {}
    for name, lst in fold_metrics.items():
        if not lst:
            continue
        df_m = pd.DataFrame(lst)
        agg = {
            "macro_F1_mean": df_m["macro_F1"].mean(),
            "macro_F1_std": df_m["macro_F1"].std(),
            "recall_pos_mean": df_m["recall_pos"].mean(),
            "recall_pos_std": df_m["recall_pos"].std(),
            "recall_neg_mean": df_m["recall_neg"].mean(),
            "roc_auc_mean": df_m["roc_auc"].mean(),
            "accuracy_mean": df_m["accuracy"].mean(),
        }
        summary[name] = agg

    # Усреднённая confusion matrix (сумма по фолдам).
    aggregated_cm = {name: np.sum(cms, axis=0) if cms else None for name, cms in fold_confmats.items()}
    return {"summary": summary, "fold_metrics": fold_metrics, "confusion_matrices": aggregated_cm}


# ----------------------------------------------------------------------
# РЕГРЕССИЯ РАЗМЕРА (наночастицы < 1000 нм, log-target)
# ----------------------------------------------------------------------


def evaluate_size_regression(
    df_features: pd.DataFrame,
    df_full: pd.DataFrame,
    numeric_cols: list[str],
    low_card_cat_cols: list[str],
    high_card_cat_cols: list[str],
    cfg: TrainingConfig,
) -> dict[str, Any]:
    """Регрессия размера на наночастицах < 1000 нм, таргет = log(size_nm).

    Сравнение: RandomForestRegressor vs Ridge.
    """
    # Фильтруем только наноразмер с распарсенным размером.
    mask = df_full["size_nm"].notna() & (df_full["size_nm"] < NANO_SIZE_LIMIT_NM)
    df_nano = df_features.loc[mask].reset_index(drop=True)
    y_size = df_full.loc[mask, "size_nm"].values
    groups = df_full.loc[mask, GROUP_COL].fillna("__nogroup__").astype(str).values

    if len(df_nano) < 50:
        print(f"[SIZE] нанофракция всего {len(df_nano)} строк — пропускаем регрессию.")
        return {}

    print(f"[SIZE] нанофракция: {len(df_nano)} строк, "
          f"y_size mean={y_size.mean():.1f} нм, std={y_size.std():.1f} нм")

    log_y = np.log(np.clip(y_size, 1.0, None))

    gkf = GroupKFold(n_splits=cfg.n_folds)
    fold_results: dict[str, list[dict]] = {"RF_reg": [], "Ridge_reg": []}

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(df_nano, log_y, groups=groups), start=1):
        df_tr = df_nano.iloc[tr_idx].copy()
        df_te = df_nano.iloc[te_idx].copy()
        y_tr_log = log_y[tr_idx]
        y_te = y_size[te_idx]

        if high_card_cat_cols:
            df_tr, df_te, _ = apply_target_encoding(df_tr, df_te, high_card_cat_cols, y_tr_log)
            te_cols = [c + "_te" for c in high_card_cat_cols]
        else:
            te_cols = []

        preprocessor = build_preprocessor(numeric_cols, low_card_cat_cols, te_cols)
        X_tr_proc = preprocessor.fit_transform(df_tr)
        X_te_proc = preprocessor.transform(df_te)

        # Random Forest регрессор.
        rf_reg = RandomForestRegressor(
            n_estimators=400, max_depth=15, min_samples_split=3,
            n_jobs=-1, random_state=RANDOM_STATE,
        )
        rf_reg.fit(X_tr_proc, y_tr_log)
        y_pred_rf = np.exp(rf_reg.predict(X_te_proc))
        fold_results["RF_reg"].append({
            "fold": fold_idx,
            "R2": r2_score(y_te, y_pred_rf),
            "MAE_nm": mean_absolute_error(y_te, y_pred_rf),
        })

        # Ridge регрессор как baseline.
        ridge = Ridge(alpha=1.0, random_state=RANDOM_STATE)
        ridge.fit(X_tr_proc, y_tr_log)
        y_pred_ri = np.exp(ridge.predict(X_te_proc))
        fold_results["Ridge_reg"].append({
            "fold": fold_idx,
            "R2": r2_score(y_te, y_pred_ri),
            "MAE_nm": mean_absolute_error(y_te, y_pred_ri),
        })

    summary = {}
    for name, lst in fold_results.items():
        df_m = pd.DataFrame(lst)
        summary[name] = {
            "R2_mean": df_m["R2"].mean(),
            "R2_std": df_m["R2"].std(),
            "MAE_nm_mean": df_m["MAE_nm"].mean(),
            "MAE_nm_std": df_m["MAE_nm"].std(),
        }
        print(f"[SIZE-{name}] R^2 = {summary[name]['R2_mean']:.3f} ± "
              f"{summary[name]['R2_std']:.3f} | "
              f"MAE = {summary[name]['MAE_nm_mean']:.1f} ± "
              f"{summary[name]['MAE_nm_std']:.1f} нм")

    return summary


# ----------------------------------------------------------------------
# ВИЗУАЛИЗАЦИЯ
# ----------------------------------------------------------------------


def plot_confusion_matrices(confmats: dict[str, np.ndarray], out_path: Path) -> None:
    """Сохраняет сетку confusion matrix по моделям."""
    valid = {k: v for k, v in confmats.items() if v is not None}
    n = len(valid)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    labels = ["other", "Fe3O4"]
    for ax, (name, cm) in zip(axes, valid.items()):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Предсказание")
        ax.set_ylabel("Истина")
        ax.set_title(name)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] confusion matrices сохранены: {out_path}")


def plot_summary_table(summary: dict[str, dict], out_path: Path) -> None:
    """Текстовый dump сводной таблицы метрик."""
    lines = ["model | macro_F1 | recall_pos | roc_auc | (accuracy)"]
    lines.append("-" * 55)
    for name, m in summary.items():
        lines.append(
            f"{name:14s} | "
            f"{m['macro_F1_mean']:.3f}±{m['macro_F1_std']:.2f} | "
            f"{m['recall_pos_mean']:.3f}±{m['recall_pos_std']:.2f} | "
            f"{m['roc_auc_mean']:.3f} | "
            f"({m['accuracy_mean']:.3f})"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n=== СВОДНАЯ ТАБЛИЦА (Модуль 0, бинарная задача Fe3O4 vs other) ===")
    print("\n".join(lines))


# ----------------------------------------------------------------------
# ОСНОВНОЙ PIPELINE
# ----------------------------------------------------------------------


def main(cfg: TrainingConfig) -> dict[str, Any]:
    print("=" * 70)
    print("МОДУЛЬ 0 — Synthesis phase + size prediction (Fe3O4 vs other)")
    print("=" * 70)

    # 1. Загрузка и инженерия признаков.
    df_raw = load_dataset(DATA_PATH)
    df = feature_engineering(df_raw)
    print(f"[CLASS] is_magnetite распределение: "
          f"{df['is_magnetite'].value_counts().to_dict()}")
    print(f"[CLASS] majority baseline accuracy = "
          f"{(df['is_magnetite'] == 0).mean():.3f}")

    # 2. Выбор фич.
    numeric_cols, low_card_cat, high_card_cat = select_features(df)

    # 3. Подготовка X / y / groups.
    feature_cols = numeric_cols + low_card_cat + high_card_cat
    df_features = df[feature_cols].copy()
    y = df["is_magnetite"].values.astype(int)
    groups = df[GROUP_COL].fillna("__nogroup__").astype(str).values
    print(f"[GROUPS] уникальных групп (статей): {len(np.unique(groups))}")

    # 4. Бинарная классификация с GroupKFold.
    cls_results = evaluate_with_groupkfold(
        df_features, y, groups, numeric_cols, low_card_cat, high_card_cat, cfg
    )
    plot_summary_table(cls_results["summary"], RESULTS_DIR / "module_0_classification_summary.txt")
    plot_confusion_matrices(
        cls_results["confusion_matrices"],
        RESULTS_DIR / "module_0_confusion_matrices.png",
    )

    # 5. Регрессия размера.
    size_results: dict[str, Any] = {}
    if not cfg.skip_size_regression:
        size_results = evaluate_size_regression(
            df_features, df, numeric_cols, low_card_cat, high_card_cat, cfg
        )

    # 6. Сохранение JSON-метрик и финальной модели.
    if cfg.save_artifacts:
        out_metrics = {
            "config": {
                "n_folds": cfg.n_folds,
                "use_smote": cfg.use_smote,
                "high_card_threshold": HIGH_CARDINALITY_THRESHOLD,
                "nano_size_limit_nm": NANO_SIZE_LIMIT_NM,
                "n_samples": int(len(df)),
                "n_magnetite": int(y.sum()),
                "n_groups": int(len(np.unique(groups))),
            },
            "classification": cls_results["summary"],
            "size_regression": size_results,
        }
        # Сохраняем сериализуемый вид confusion matrix.
        out_metrics["confusion_matrices"] = {
            name: cm.tolist() if cm is not None else None
            for name, cm in cls_results["confusion_matrices"].items()
        }
        with open(RESULTS_DIR / "module_0_metrics.json", "w", encoding="utf-8") as f:
            json.dump(out_metrics, f, indent=2, ensure_ascii=False)
        print(f"[SAVE] метрики сохранены: {RESULTS_DIR / 'module_0_metrics.json'}")

        # Сохраняем финальный pipeline (RF на ПОЛНОЙ выборке) для инференса.
        # Target encoding на полных данных + RF.
        df_features_full = df_features.copy()
        target_encoders: dict[str, KFoldTargetEncoder] = {}
        if high_card_cat:
            for col in high_card_cat:
                enc = KFoldTargetEncoder()
                df_features_full[col + "_te"] = enc.fit_transform(df_features_full[col], y)
                target_encoders[col] = enc
            te_cols = [c + "_te" for c in high_card_cat]
        else:
            te_cols = []
        preprocessor = build_preprocessor(numeric_cols, low_card_cat, te_cols)
        X_full = preprocessor.fit_transform(df_features_full)
        rf_final = build_random_forest()
        if cfg.use_smote:
            X_full_resampled, y_resampled = apply_smote(X_full, y)
        else:
            X_full_resampled, y_resampled = X_full, y
        rf_final.fit(X_full_resampled, y_resampled)
        # Сохраняем bundle с encoders — нужно для inference в pipeline_main.run_module_0,
        # иначе _te колонки не могут быть восстановлены и модель работает деградированно.
        joblib.dump(
            {
                "preprocessor": preprocessor,
                "model": rf_final,
                "target_encoders": target_encoders,
                "high_card_cat": high_card_cat,
                "low_card_cat": low_card_cat,
                "numeric_cols": numeric_cols,
                "global_mean": float(y.mean()),
            },
            RESULTS_DIR / "module_0_rf_model.pkl",
        )
        print(f"[SAVE] RF model saved: {RESULTS_DIR / 'module_0_rf_model.pkl'}")

    return {"classification": cls_results, "size_regression": size_results}


if __name__ == "__main__":
    cfg = TrainingConfig()
    main(cfg)
