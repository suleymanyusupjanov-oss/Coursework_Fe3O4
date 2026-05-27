"""
========================================================================
МОДУЛЬ 2 — ПРЕДСКАЗАНИЕ EXCHANGE BIAS (H_eb) ПО ПАРАМЕТРАМ СИНТЕЗА
Курсовая работа: «Многоуровневая система ИИ-верификации наночастиц
магнетита (Fe3O4)», Университет ИТМО, НОЦ инфохимии, 2026.

Архитектурное решение модуля (v2.3):
    - ПРЯМОЙ режим: параметры синтеза/материалов → H_eb (Эрстед)
      (обратная задача отброшена как плохо обусловленная)
    - log(H_eb + epsilon) трансформация таргета (Box-Cox-подобная
      стабилизация распределения, борьба с длинным хвостом)
    - clip отрицательных предсказаний на инференсе
    - Sanity-check: H_eb ∈ [0.1, 500] мТл (физически разумный диапазон)
    - Сравнение 4 моделей: XGBoost (winner Kapranova), LightGBM,
      CatBoost, KAN (Kolmogorov–Arnold Networks)
    - SHAP-анализ для интерпретации feature importance

Источник данных:
    GitHub:  https://github.com/ai-chem/MagnetExchangeBias
    Файлы:   DATA/final_data_exchange_bias.csv  (980 строк, 41 признак)
             DATA/validation_dataset.csv        (50 строк, hold-out)

Целевая статья:
    Kapranova K.A., Vandysheva R.A., Vinnik D.A. et al. (2025).
    Prediction of Exchange Bias for Magnetic Heterostructure
    Nanoparticles with Machine Learning. J. Phys. Chem. C.
    DOI: 10.1021/acs.jpcc.4c07028
    Опубликованный результат: XGBoost R^2 = 0.74-0.75 (test/val).

Автор: Suleyman Yusupov (ИТМО), научный руководитель — TBD.
Дата:  2026-04-27.
========================================================================
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend (Cowork sandbox без X-сервера)
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------
# КОНФИГУРАЦИЯ ПУТЕЙ И ГИПЕРПАРАМЕТРОВ
# ----------------------------------------------------------------------

# Базовый путь к проекту (разрешает относительные пути в обоих рабочих
# директориях: сам проект или временная папка outputs).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT  # CSV-файлы лежат в корне проекта
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
RESULTS_DIR.mkdir(exist_ok=True)

# Случайное зерно для воспроизводимости всех экспериментов.
RANDOM_STATE = 42

# Сдвиг для логарифмической трансформации таргета: log(H_eb + EPS).
# Берём 1.0 Э, чтобы избежать log(0) и сохранить интерпретируемость
# (любое значение H_eb < 1 Э на практике неотличимо от шума ВСМ).
LOG_EPS = 1.0

# Физический диапазон H_eb для sanity-check (Эрстед).
# 1 мТл = 10 Э, поэтому 0.1-500 мТл = 1-5000 Э.
H_EB_MIN_OE = 1.0
H_EB_MAX_OE = 5000.0

# Целевая колонка в датасете.
TARGET_COL = "exc_bias_oe"

# Колонки, относящиеся К ТОЙ ЖЕ петле гистерезиса, что и H_eb
# (использовать как фичи = data leakage в строгом смысле).
# В STRICT-режиме — исключаем; в FULL-режиме (как у Kapranova) — оставляем.
LEAKY_MAGNETIC_COLS = [
    "sat_em_g",          # намагниченность насыщения
    "coer_oe",            # коэрцитивная сила
    "mr (emu/g)",         # остаточная намагниченность
    "ver_shift_emu_g",    # вертикальный сдвиг петли
    "exc_dir",            # знак сдвига (производная от H_eb)
    "ver_s_dir",          # знак вертикального сдвига
]

# Категориальные колонки (имена материалов).
CATEGORICAL_COLS = ["core", "shell", "formula"]


@dataclass
class TrainingConfig:
    """Контейнер конфигурации экспериментa."""

    feature_mode: str = "FULL"       # 'FULL' (как у Kapranova) или 'STRICT' (без measurement leak)
    use_log_target: bool = True      # log(H_eb + EPS) трансформация
    n_folds: int = 5                 # k-fold CV
    test_size: float = 0.2           # внутренний test split для удобства SHAP
    save_artifacts: bool = True      # сохранять модели, метрики, графики
    skip_kan: bool = False           # KAN тяжёлый, можно пропустить при отладке
    skip_catboost: bool = False
    skip_lightgbm: bool = False
    metrics_log: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ----------------------------------------------------------------------


def load_datasets(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загружает основной обучающий датасет и hold-out валидацию.

    Возвращает (df_train, df_val).
    """
    train_path = data_dir / "final_data_exchange_bias.csv"
    val_path = data_dir / "validation_dataset.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Не найден основной датасет: {train_path}. "
            f"Скачать с https://github.com/ai-chem/MagnetExchangeBias"
        )
    if not val_path.exists():
        raise FileNotFoundError(
            f"Не найден валидационный датасет: {val_path}."
        )

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    # Удаляем технические колонки если они есть (Unnamed: 0, link doi).
    for col in ["Unnamed: 0", "link doi"]:
        for df in (df_train, df_val):
            if col in df.columns:
                df.drop(columns=col, inplace=True)

    print(f"[DATA] final_data_exchange_bias.csv: {df_train.shape}")
    print(f"[DATA] validation_dataset.csv     : {df_val.shape}")

    return df_train, df_val


def select_features(df: pd.DataFrame, mode: str) -> tuple[list[str], list[str]]:
    """Выбирает признаки в зависимости от режима.

    mode='STRICT' — убираем магнитные измерения, оставляем только
                    структурно-материаловедческие признаки + условия
                    эксперимента. Самая честная интерпретация
                    «ПРЯМОГО режима параметры синтеза → H_eb».

    mode='FULL'   — все признаки (как в исходной статье Kapranova).
                    Воспроизводит R^2 ≈ 0.74-0.75 из публикации.

    Возвращает (numeric_features, categorical_features).
    """
    drop_cols = {TARGET_COL}
    if mode.upper() == "STRICT":
        drop_cols.update(LEAKY_MAGNETIC_COLS)

    all_features = [c for c in df.columns if c not in drop_cols]
    categorical = [c for c in CATEGORICAL_COLS if c in all_features]
    numeric = [c for c in all_features if c not in categorical]

    print(f"[FEATURES] mode={mode}: numeric={len(numeric)}, categorical={len(categorical)}")
    return numeric, categorical


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Стандартный препроцессор: импутация + масштабирование + one-hot."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


# ----------------------------------------------------------------------
# ТРАНСФОРМАЦИЯ ТАРГЕТА И SANITY-CHECK
# ----------------------------------------------------------------------


def transform_target(y: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    """y → log(y + eps). Для отрицательных y (физически невозможны)
    предварительно clip в 0."""
    y_clipped = np.clip(y, a_min=0.0, a_max=None)
    return np.log(y_clipped + eps)


def inverse_target(y_log: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    """Обратная трансформация + clip в физический диапазон."""
    y = np.exp(y_log) - eps
    y = np.clip(y, a_min=0.0, a_max=H_EB_MAX_OE)
    return y


def sanity_check_predictions(y_pred: np.ndarray, name: str) -> dict[str, Any]:
    """Логирует физическую осмысленность предсказаний."""
    n_below = (y_pred < H_EB_MIN_OE).sum()
    n_above = (y_pred > H_EB_MAX_OE).sum()
    n_total = len(y_pred)
    report = {
        "model": name,
        "n_total": int(n_total),
        "n_below_min_oe": int(n_below),
        "n_above_max_oe": int(n_above),
        "min_pred_oe": float(y_pred.min()),
        "max_pred_oe": float(y_pred.max()),
        "median_pred_oe": float(np.median(y_pred)),
    }
    print(
        f"[SANITY] {name}: pred range [{report['min_pred_oe']:.1f}, "
        f"{report['max_pred_oe']:.1f}] Oe, "
        f"below_min={n_below}, above_max={n_above}"
    )
    return report


# ----------------------------------------------------------------------
# МЕТРИКИ
# ----------------------------------------------------------------------


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> dict[str, float]:
    """R^2 + MAE + RMSE на исходной шкале (Эрстед)."""
    metrics = {
        f"{prefix}R2": float(r2_score(y_true, y_pred)),
        f"{prefix}MAE_oe": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}RMSE_oe": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }
    return metrics


# ----------------------------------------------------------------------
# МОДЕЛИ
# ----------------------------------------------------------------------


def build_xgboost():
    """XGBoost — основной выбор (winner в Kapranova et al. 2025).

    Гиперпараметры — близкие к опубликованным в SI статьи; для нашей
    реализации могут уточняться через Optuna в дальнейшем.
    """
    import xgboost as xgb

    return xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )


def build_lightgbm():
    """LightGBM — быстрый ансамбль с histogram-based splits."""
    import lightgbm as lgb

    return lgb.LGBMRegressor(
        n_estimators=600,
        max_depth=-1,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=10,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def build_catboost():
    """CatBoost — родная поддержка категориальных признаков."""
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        random_seed=RANDOM_STATE,
        verbose=False,
        loss_function="RMSE",
    )


def build_kan(n_features: int):
    """KAN (Kolmogorov-Arnold Network) — современная альтернатива MLP.

    Используется библиотека `pykan` (Liu et al. 2024, arXiv 2404.19756).
    Архитектура из статьи Kapranova: 2 hidden слоя с малым width, т.к.
    KAN параметрически эффективны.
    """
    try:
        from kan import KAN
    except ImportError:  # pragma: no cover
        raise ImportError(
            "pip install pykan  # требуется для KAN-сравнения"
        )
    # Архитектура: входной_слой → hidden(8) → hidden(4) → выход(1)
    model = KAN(width=[n_features, 8, 4, 1], grid=5, k=3, seed=RANDOM_STATE)
    return model


# ----------------------------------------------------------------------
# ОБЁРТКА ДЛЯ KAN: SKLEARN-СОВМЕСТИМЫЙ ИНТЕРФЕЙС
# ----------------------------------------------------------------------


class KANRegressorWrapper:
    """Минималистичная обёртка KAN под sklearn-style API.

    Принимает опциональные X_val/y_val в .fit() — это нужно для корректного
    мониторинга обобщаемости (pykan использует test_input для early-stopping).
    Без отдельного val-set передача train==test в pykan лишает его сигнала
    об обобщении и делает внутренние метрики KAN бессмысленными.
    Фикс 22.05.2026.
    """

    def __init__(self, n_features: int, steps: int = 50, lr: float = 1e-2):
        self.n_features = n_features
        self.steps = steps
        self.lr = lr
        self.model = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ):
        import torch

        self.model = build_kan(self.n_features)
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
        # Если val не передан — выделяем 20% train под него (random split).
        # Это всё равно лучше, чем подавать train как test.
        if X_val is None or y_val is None:
            from sklearn.model_selection import train_test_split as _split
            X_tr_inner, X_val_inner, y_tr_inner, y_val_inner = _split(
                X, y, test_size=0.2, random_state=RANDOM_STATE
            )
            X_t = torch.tensor(X_tr_inner, dtype=torch.float32)
            y_t = torch.tensor(y_tr_inner.reshape(-1, 1), dtype=torch.float32)
            X_v = torch.tensor(X_val_inner, dtype=torch.float32)
            y_v = torch.tensor(y_val_inner.reshape(-1, 1), dtype=torch.float32)
        else:
            X_v = torch.tensor(X_val, dtype=torch.float32)
            y_v = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)

        dataset = {
            "train_input": X_t,
            "train_label": y_t,
            "test_input": X_v,
            "test_label": y_v,
        }
        self.model.train(dataset, opt="LBFGS", steps=self.steps, lr=self.lr, log=10)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("KAN не обучен — сначала вызовите .fit()")
        with torch.no_grad():
            preds = self.model(torch.tensor(X, dtype=torch.float32)).numpy().ravel()
        return preds


# ----------------------------------------------------------------------
# ОБУЧЕНИЕ И ОЦЕНКА ОДНОЙ МОДЕЛИ
# ----------------------------------------------------------------------


def fit_and_evaluate(
    model_name: str,
    estimator,
    X_train_proc: np.ndarray,
    X_test_proc: np.ndarray,
    X_val_proc: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_val: np.ndarray,
    use_log: bool,
) -> dict[str, Any]:
    """Обучает модель и считает метрики на 3 уровнях.

    train_split → in-sample (для отслеживания переобучения)
    test_split  → внутренний hold-out (20 % от final_data)
    val         → независимая validation_dataset.csv (50 строк)
    """
    print(f"\n[{model_name}] обучение...")
    y_train_t = transform_target(y_train) if use_log else y_train
    # KAN требует отдельный val-set для корректного early-stopping
    # (фикс 22.05.2026 — раньше передавался train как test).
    if isinstance(estimator, KANRegressorWrapper):
        y_test_t = transform_target(y_test) if use_log else y_test
        estimator.fit(X_train_proc, y_train_t, X_test_proc, y_test_t)
    else:
        estimator.fit(X_train_proc, y_train_t)

    def predict_real(X_proc):
        y_pred_t = estimator.predict(X_proc)
        return inverse_target(y_pred_t) if use_log else np.clip(y_pred_t, 0, H_EB_MAX_OE)

    y_pred_train = predict_real(X_train_proc)
    y_pred_test = predict_real(X_test_proc)
    y_pred_val = predict_real(X_val_proc)

    metrics = {}
    metrics.update(compute_metrics(y_train, y_pred_train, prefix="train_"))
    metrics.update(compute_metrics(y_test, y_pred_test, prefix="test_"))
    metrics.update(compute_metrics(y_val, y_pred_val, prefix="val_"))

    sanity = sanity_check_predictions(y_pred_val, model_name)

    print(
        f"[{model_name}] train R^2={metrics['train_R2']:.3f} | "
        f"test R^2={metrics['test_R2']:.3f} | "
        f"val R^2={metrics['val_R2']:.3f} | "
        f"val MAE={metrics['val_MAE_oe']:.1f} Oe | "
        f"val RMSE={metrics['val_RMSE_oe']:.1f} Oe"
    )

    return {
        "metrics": metrics,
        "sanity": sanity,
        "estimator": estimator,
        "y_pred_test": y_pred_test,
        "y_pred_val": y_pred_val,
    }


# ----------------------------------------------------------------------
# SHAP-АНАЛИЗ (ТОЛЬКО ДЛЯ XGBOOST)
# ----------------------------------------------------------------------


def run_shap_analysis(
    estimator,
    X_test_proc: np.ndarray,
    feature_names: list[str],
    out_path: Path,
) -> None:
    """SHAP TreeExplainer + summary plot. Сохраняет PNG."""
    try:
        import shap
    except ImportError:
        print("[SHAP] shap не установлен (pip install shap), пропускаем.")
        return

    print("[SHAP] вычисление значений Shapley...")
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_test_proc)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test_proc,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] график сохранён: {out_path}")


# ----------------------------------------------------------------------
# ВИЗУАЛИЗАЦИЯ predicted vs experimental
# ----------------------------------------------------------------------


def plot_pred_vs_true(
    results: dict[str, dict],
    y_val: np.ndarray,
    out_path: Path,
) -> None:
    """Сетка scatter-плотов: предсказание vs эксперимент по моделям."""
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    lim_max = max(y_val.max(), max(r["y_pred_val"].max() for r in results.values()))
    for ax, (name, r) in zip(axes, results.items()):
        y_pred = r["y_pred_val"]
        ax.scatter(y_val, y_pred, alpha=0.7, s=40, edgecolor="k", linewidth=0.4)
        ax.plot([0, lim_max], [0, lim_max], "r--", lw=1.0, label="идеальное")
        ax.set_xlabel("Эксперимент H_eb (Oe)")
        ax.set_ylabel("Предсказание H_eb (Oe)")
        ax.set_title(f"{name}\nR^2 (val) = {r['metrics']['val_R2']:.3f}")
        ax.set_xlim(0, lim_max * 1.05)
        ax.set_ylim(0, lim_max * 1.05)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] pred vs true сохранён: {out_path}")


# ----------------------------------------------------------------------
# ОСНОВНОЙ PIPELINE
# ----------------------------------------------------------------------


def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> list[str]:
    """Извлекает имена выходных признаков (с учётом one-hot)."""
    names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            ohe: OneHotEncoder = trans.named_steps["onehot"]
            names.extend(ohe.get_feature_names_out(cols).tolist())
    return names


def main(cfg: TrainingConfig) -> dict[str, Any]:
    print("=" * 70)
    print(f"МОДУЛЬ 2 — Exchange Bias prediction (mode={cfg.feature_mode})")
    print("=" * 70)

    # 1. Загрузка
    df_train, df_val = load_datasets(DATA_DIR)

    # 2. Выбор фич
    numeric_cols, categorical_cols = select_features(df_train, cfg.feature_mode)

    # Гарантируем, что все нужные колонки есть в обоих датасетах
    common_features = [c for c in numeric_cols + categorical_cols if c in df_val.columns]
    numeric_cols = [c for c in numeric_cols if c in common_features]
    categorical_cols = [c for c in categorical_cols if c in common_features]

    X_train_full = df_train[numeric_cols + categorical_cols].copy()
    y_train_full = df_train[TARGET_COL].astype(float).values
    X_val = df_val[numeric_cols + categorical_cols].copy()
    y_val = df_val[TARGET_COL].astype(float).values

    # Внутренний test split (для SHAP и оценки in-sample переобучения)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train_full,
        y_train_full,
        test_size=cfg.test_size,
        random_state=RANDOM_STATE,
    )

    # 3. Препроцессинг
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_tr_proc = preprocessor.fit_transform(X_tr)
    X_te_proc = preprocessor.transform(X_te)
    X_val_proc = preprocessor.transform(X_val)
    feature_names = get_feature_names_from_preprocessor(preprocessor)
    print(f"[PREPROC] выходных признаков после one-hot: {len(feature_names)}")

    # 4. Список моделей
    model_builders: list[tuple[str, Any]] = [
        ("XGBoost", build_xgboost()),
    ]
    if not cfg.skip_lightgbm:
        try:
            model_builders.append(("LightGBM", build_lightgbm()))
        except ImportError:
            print("[INFO] lightgbm не установлен, пропускаем (pip install lightgbm).")
    if not cfg.skip_catboost:
        try:
            model_builders.append(("CatBoost", build_catboost()))
        except ImportError:
            print("[INFO] catboost не установлен, пропускаем (pip install catboost).")
    if not cfg.skip_kan:
        try:
            kan = KANRegressorWrapper(n_features=X_tr_proc.shape[1], steps=30)
            model_builders.append(("KAN", kan))
        except ImportError:
            print("[INFO] pykan не установлен, пропускаем (pip install pykan).")

    # 5. Обучение и оценка
    results: dict[str, dict] = {}
    for name, est in model_builders:
        try:
            res = fit_and_evaluate(
                name,
                est,
                X_tr_proc,
                X_te_proc,
                X_val_proc,
                y_tr,
                y_te,
                y_val,
                use_log=cfg.use_log_target,
            )
            results[name] = res
        except Exception as exc:  # pragma: no cover
            print(f"[ERROR] {name} упал с ошибкой: {exc}")
            continue

    # 6. Сводная таблица метрик
    summary_rows = []
    for name, r in results.items():
        row = {"model": name}
        row.update(r["metrics"])
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    print("\n=== СВОДНАЯ ТАБЛИЦА ===")
    print(summary_df.to_string(index=False))

    # 7. SHAP только на XGBoost (TreeExplainer самый стабильный)
    shap_path = RESULTS_DIR / f"module_2_shap_summary_{cfg.feature_mode}.png"
    if "XGBoost" in results:
        run_shap_analysis(
            results["XGBoost"]["estimator"],
            X_te_proc,
            feature_names,
            shap_path,
        )

    # 8. График predicted vs true
    pred_path = RESULTS_DIR / f"module_2_pred_vs_true_{cfg.feature_mode}.png"
    plot_pred_vs_true(results, y_val, pred_path)

    # 9. Сохранение артефактов
    if cfg.save_artifacts:
        # Полный pipeline (preprocessor + XGBoost) сохраняем для инференса.
        if "XGBoost" in results:
            best_pipe = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", results["XGBoost"]["estimator"]),
                ]
            )
            joblib.dump(best_pipe, RESULTS_DIR / f"module_2_xgb_model_{cfg.feature_mode}.pkl")
            print(f"[SAVE] XGBoost pipeline сохранён в RESULTS/")

        # Метрики JSON
        metrics_json = {
            "config": {
                "feature_mode": cfg.feature_mode,
                "use_log_target": cfg.use_log_target,
                "n_features_after_preproc": len(feature_names),
                "n_train": int(len(X_tr)),
                "n_test_internal": int(len(X_te)),
                "n_val_external": int(len(X_val)),
            },
            "results": {name: r["metrics"] for name, r in results.items()},
            "sanity": {name: r["sanity"] for name, r in results.items()},
        }
        with open(RESULTS_DIR / f"module_2_metrics_{cfg.feature_mode}.json", "w", encoding="utf-8") as f:
            json.dump(metrics_json, f, indent=2, ensure_ascii=False)
        print(f"[SAVE] метрики сохранены в RESULTS/module_2_metrics_{cfg.feature_mode}.json")

    return {"summary": summary_df, "results": results}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


if __name__ == "__main__":
    # Запускаем в обоих режимах для честного сравнения
    # (FULL воспроизводит результат Kapranova; STRICT — наша «честная» версия).
    full_run = main(TrainingConfig(feature_mode="FULL"))
    strict_run = main(TrainingConfig(feature_mode="STRICT"))

    print("\n\n=== ИТОГИ ===")
    print("FULL  (воспроизведение Kapranova):")
    print(full_run["summary"].to_string(index=False))
    print("\nSTRICT (без magnetic-leak фич):")
    print(strict_run["summary"].to_string(index=False))
