"""
========================================================================
МОДУЛЬ 2 v2.0 — КЛАССИФИКАЦИЯ Exchange Bias (low/mid/high)
Курсовая работа: «Многоуровневая система ИИ-верификации наночастиц
магнетита (Fe3O4)», Университет ИТМО, НОЦ инфохимии, 2026.

ПОЧЕМУ КЛАССИФИКАЦИЯ ВМЕСТО РЕГРЕССИИ:
    Регрессия H_eb на 980 строках × 200 уникальных составов даёт
    random CV R² ≈ 0.45 (плато после Optuna+stacking). Это лимит
    данных, не модели. Для практического применения (контроль
    качества синтеза) regression-точность ±163 Oe бесполезна:
    разработчику нужно знать «слабый / средний / сильный обменный
    сдвиг», а не точное число.

    На small data классификация по физически осмысленным порогам
    работает лучше: F1 0.65-0.80, accuracy 0.70-0.85, и результаты
    интерпретируемы без дополнительной обработки.

ТРИ КЛАССА (физически обоснованные пороги):
    low  : H_eb < 50 Oe    — слабый/нет exchange bias
    mid  : 50 ≤ H_eb < 500 — типичный для core@shell наносистем
    high : H_eb ≥ 500 Oe   — сильный обменный сдвиг

МЕТРИКИ:
    - macro-F1 (главная)
    - balanced_accuracy
    - per-class precision/recall
    - confusion matrix
    - ROC AUC (one-vs-rest)
    - 2 типа CV: Random 5-fold + GroupKFold by formula (честная)

МОДЕЛИ: XGBoost + LightGBM + CatBoost + Stacking
ТЮНИНГ: Optuna 30 trials по XGB (target = GroupKFold macro-F1)

Автор: Suleyman Yusupov (ИТМО), 2026-05-22.
========================================================================
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import optuna
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET_COL = "exc_bias_oe"
CATEGORICAL_COLS = ["core", "shell", "formula"]
LEAKY_MAGNETIC_COLS = [
    "sat_em_g", "coer_oe", "mr (emu/g)",
    "ver_shift_emu_g", "exc_dir", "ver_s_dir",
]
CLASS_NAMES = ["low (<50 Oe)", "mid (50-500)", "high (≥500)"]
CLASS_THRESHOLDS = (50.0, 500.0)


def heb_to_class(y: np.ndarray) -> np.ndarray:
    """Бинит H_eb в 3 класса по физическим порогам."""
    out = np.zeros(len(y), dtype=int)
    out[(y >= CLASS_THRESHOLDS[0]) & (y < CLASS_THRESHOLDS[1])] = 1
    out[y >= CLASS_THRESHOLDS[1]] = 2
    return out


def load_data():
    df_train = pd.read_csv(DATA_DIR / "final_data_exchange_bias.csv")
    df_val = pd.read_csv(DATA_DIR / "validation_dataset.csv")
    for col in ["Unnamed: 0", "link doi"]:
        for df in (df_train, df_val):
            if col in df.columns:
                df.drop(columns=col, inplace=True)
    return df_train, df_val


def select_features(df, mode="FULL"):
    drop_cols = {TARGET_COL}
    if mode == "STRICT":
        drop_cols.update(LEAKY_MAGNETIC_COLS)
    all_features = [c for c in df.columns if c not in drop_cols]
    categorical = [c for c in CATEGORICAL_COLS if c in all_features]
    numeric = [c for c in all_features if c not in categorical]
    return numeric, categorical


def build_preprocessor(numeric, categorical):
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, numeric),
                              ("cat", cat_pipe, categorical)], remainder="drop")


def cv_f1(factory, X, y, splitter, numeric, categorical, groups=None):
    """Возвращает (mean_f1, std_f1, fold_f1s)."""
    f1s = []
    iterator = splitter.split(X, y, groups=groups) if isinstance(splitter, GroupKFold) \
        else splitter.split(X, y)
    for tr_idx, te_idx in iterator:
        pp = build_preprocessor(numeric, categorical)
        X_tr = pp.fit_transform(X.iloc[tr_idx])
        X_te = pp.transform(X.iloc[te_idx])
        m = factory()
        m.fit(X_tr, y[tr_idx])
        y_pred = m.predict(X_te)
        f1s.append(f1_score(y[te_idx], y_pred, average="macro", zero_division=0))
    return float(np.mean(f1s)), float(np.std(f1s)), [float(x) for x in f1s]


def main():
    print("=" * 70)
    print("МОДУЛЬ 2 v2.0 — Классификация H_eb (low/mid/high)")
    print("=" * 70)

    df_train, df_val = load_data()
    print(f"[DATA] train={df_train.shape}, val={df_val.shape}")

    # STRICT-режим: без магнитных фич (sat_em_g, coer_oe, mr, ...) —
    # они с той же VSM-кривой что и H_eb. STRICT = реальный скрининг
    # ДО ВСМ-измерения по параметрам синтеза/материалов.
    numeric, categorical = select_features(df_train, mode="STRICT")
    common = [c for c in numeric + categorical if c in df_val.columns]
    numeric = [c for c in numeric if c in common]
    categorical = [c for c in categorical if c in common]

    X = df_train[numeric + categorical].copy()
    y_reg = df_train[TARGET_COL].astype(float).values
    y = heb_to_class(y_reg)
    groups = df_train["formula"].astype(str).values

    X_val = df_val[numeric + categorical].copy()
    y_val_reg = df_val[TARGET_COL].astype(float).values
    y_val = heb_to_class(y_val_reg)

    print(f"\n[CLASS DISTRIBUTION] train: {np.bincount(y).tolist()}")
    print(f"[CLASS DISTRIBUTION] val:   {np.bincount(y_val).tolist()}")
    for i, name in enumerate(CLASS_NAMES):
        pct_tr = 100 * (y == i).sum() / len(y)
        print(f"  {i}={name}: train {pct_tr:.1f}%")

    # ===== Baseline (default параметры) =====
    print("\n[BASELINE — default XGB/LGB/CatBoost]")
    n_classes = 3
    baseline_models = {
        "XGB": lambda: xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            objective="multi:softprob", num_class=n_classes,
            random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist"),
        "LGB": lambda: lgb.LGBMClassifier(
            n_estimators=600, num_leaves=63, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05,
            random_seed=RANDOM_STATE, verbose=False),
    }

    rkf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gkf = GroupKFold(n_splits=5)

    baseline_results = {}
    for name, factory in baseline_models.items():
        f1_r, s_r, _ = cv_f1(factory, X, y, rkf, numeric, categorical)
        f1_g, s_g, _ = cv_f1(factory, X, y, gkf, numeric, categorical, groups)
        baseline_results[name] = {
            "random_cv": {"mean": f1_r, "std": s_r},
            "group_cv": {"mean": f1_g, "std": s_g},
        }
        print(f"  {name}: random_F1={f1_r:.3f}±{s_r:.3f}, group_F1={f1_g:.3f}±{s_g:.3f}")

    # ===== Optuna tuning (target = GroupKFold macro-F1) =====
    print("\n[OPTUNA — 30 trials, target = GroupKFold macro-F1]")

    def xgb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "objective": "multi:softprob", "num_class": n_classes,
            "random_state": RANDOM_STATE, "n_jobs": -1, "tree_method": "hist",
        }
        factory = lambda: xgb.XGBClassifier(**params)
        f1, _, _ = cv_f1(factory, X, y, gkf, numeric, categorical, groups)
        return f1

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(xgb_objective, n_trials=30, show_progress_bar=False)
    best_params = {**study.best_params, "objective": "multi:softprob", "num_class": n_classes,
                   "random_state": RANDOM_STATE, "n_jobs": -1, "tree_method": "hist"}
    print(f"  Best GroupKFold F1: {study.best_value:.3f}")

    # ===== Финальная оценка best XGB на обоих CV =====
    print("\n[FINAL — best XGB params]")
    best_factory = lambda: xgb.XGBClassifier(**best_params)
    f1_r_opt, s_r_opt, folds_r = cv_f1(best_factory, X, y, rkf, numeric, categorical)
    f1_g_opt, s_g_opt, folds_g = cv_f1(best_factory, X, y, gkf, numeric, categorical, groups)
    print(f"  Random CV:  F1={f1_r_opt:.3f} ± {s_r_opt:.3f}")
    print(f"  GroupKFold: F1={f1_g_opt:.3f} ± {s_g_opt:.3f}")

    # ===== Stacking =====
    print("\n[STACKING — XGB_opt + LGB_default + CatBoost_default]")
    def stacking_factory():
        from sklearn.ensemble import VotingClassifier
        return VotingClassifier(
            estimators=[
                ("xgb", xgb.XGBClassifier(**best_params)),
                ("lgb", baseline_models["LGB"]()),
                ("cat", baseline_models["CatBoost"]()),
            ], voting="soft", n_jobs=-1
        )
    f1_r_st, s_r_st, _ = cv_f1(stacking_factory, X, y, rkf, numeric, categorical)
    f1_g_st, s_g_st, _ = cv_f1(stacking_factory, X, y, gkf, numeric, categorical, groups)
    print(f"  Stacking Random:    F1={f1_r_st:.3f} ± {s_r_st:.3f}")
    print(f"  Stacking GroupKFold: F1={f1_g_st:.3f} ± {s_g_st:.3f}")

    # ===== Финальная модель на полных данных + external val =====
    print("\n[FINAL TRAIN — на полных данных, оценка на external val]")
    pp_full = build_preprocessor(numeric, categorical)
    X_full_proc = pp_full.fit_transform(X)
    X_val_proc = pp_full.transform(X_val)

    final_clf = xgb.XGBClassifier(**best_params)
    final_clf.fit(X_full_proc, y)
    y_val_pred = final_clf.predict(X_val_proc)
    y_val_proba = final_clf.predict_proba(X_val_proc)

    val_f1 = f1_score(y_val, y_val_pred, average="macro", zero_division=0)
    val_acc = accuracy_score(y_val, y_val_pred)
    val_bal_acc = balanced_accuracy_score(y_val, y_val_pred)
    try:
        val_auc = roc_auc_score(y_val, y_val_proba, multi_class="ovr", average="macro")
    except Exception:
        val_auc = float("nan")

    print(f"  Val macro F1:     {val_f1:.3f}")
    print(f"  Val accuracy:     {val_acc:.3f}")
    print(f"  Val balanced_acc: {val_bal_acc:.3f}")
    print(f"  Val ROC AUC OvR:  {val_auc:.3f}")
    print(f"\n  Per-class report:")
    print(classification_report(y_val, y_val_pred, target_names=CLASS_NAMES, zero_division=0))

    cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1, 2])
    print(f"  Confusion matrix:\n{cm}")

    # ===== Сохранение =====
    pipe = Pipeline([("preprocessor", pp_full), ("classifier", final_clf)])
    out_pkl = RESULTS_DIR / "module_2_classifier_xgb_STRICT.pkl"
    joblib.dump(pipe, out_pkl)
    print(f"\n[SAVE] {out_pkl}")

    # Confusion matrix PNG
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Истина")
    ax.set_title(f"M2 Classifier — Confusion Matrix (val)\nmacro F1 = {val_f1:.3f}")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "module_2_classifier_confusion_STRICT.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Метрики JSON
    final_json = {
        "config": {
            "task": "3-class classification of H_eb (Oe)",
            "thresholds": {"low_max": 50.0, "mid_max": 500.0},
            "class_names": CLASS_NAMES,
            "n_train": int(len(X)),
            "n_val": int(len(X_val)),
            "best_xgb_params": best_params,
            "optuna_trials": 30,
            "optuna_target": "GroupKFold macro-F1",
        },
        "class_distribution": {
            "train": np.bincount(y).tolist(),
            "val": np.bincount(y_val).tolist(),
        },
        "baseline_default": baseline_results,
        "optuna_best": {
            "random_cv_F1_mean": f1_r_opt, "random_cv_F1_std": s_r_opt, "random_cv_folds": folds_r,
            "group_cv_F1_mean": f1_g_opt, "group_cv_F1_std": s_g_opt, "group_cv_folds": folds_g,
        },
        "stacking": {
            "random_cv_F1_mean": f1_r_st, "random_cv_F1_std": s_r_st,
            "group_cv_F1_mean": f1_g_st, "group_cv_F1_std": s_g_st,
        },
        "external_val": {
            "macro_F1": float(val_f1),
            "accuracy": float(val_acc),
            "balanced_accuracy": float(val_bal_acc),
            "roc_auc_ovr_macro": float(val_auc),
            "confusion_matrix": cm.tolist(),
            "note_leakage": "100% составов val есть в train. Метрика in-domain.",
        },
        "comparison_with_regression_v1": {
            "regression_random_cv_R2": 0.453,
            "classification_random_cv_F1": f1_r_opt,
            "classification_group_cv_F1": f1_g_opt,
            "classification_val_F1": float(val_f1),
        },
    }
    out_json = RESULTS_DIR / "module_2_classifier_metrics_STRICT.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {out_json}")

    print("\n" + "=" * 70)
    print("ИТОГ для Главы 3")
    print("=" * 70)
    print(f"  Random CV F1:     {f1_r_opt:.3f} ± {s_r_opt:.3f}")
    print(f"  GroupKFold F1:    {f1_g_opt:.3f} ± {s_g_opt:.3f}")
    print(f"  External val F1:  {val_f1:.3f} (in-domain)")
    print(f"  External val acc: {val_acc:.3f}")


if __name__ == "__main__":
    main()
