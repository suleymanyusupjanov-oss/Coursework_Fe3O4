"""
========================================================================
M2 BOOST — CatBoost native + Stacking meta-learner.
Цель: поднять M2 macro-F1 с 0.74 (XGB Optuna) до 0.80+

Стратегия (по итогам анализа литобзора chemLOCA 2026-05-22):
  A2. CatBoost native cat_features — без one-hot для core/shell/formula
      (по данным Cheng-I Wu 2026, такие модели лучше держат категориальные
       признаки малой выборки)
  A3. Stacking ensemble: 3 base learners (XGB+LGB+CatBoost) →
      out-of-fold predictions → meta-learner (LogReg) на этих 9 фичах
      + interaction features (core_size×shell_size, T/Tc_ratio, и т.д.)
  + Interaction features из литобзора (Pearson dendrogram, Liu 2023)

Метрики (STRICT mode — без leaky магнитных фич):
  - Random 5-fold CV macro-F1 (главная)
  - GroupKFold by formula 5-fold (честная на новых составах)
  - External validation (с пометкой leakage)
========================================================================
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix,
    f1_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, "CODE")
import module_2_vsm_classifier as m2c  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "RESULTS"
RANDOM_STATE = 42


# ------------------------------------------------------------------ data
def load_data():
    df_train, df_val = m2c.load_data()
    numeric, categorical = m2c.select_features(df_train, mode="STRICT")
    common = [c for c in numeric + categorical if c in df_val.columns]
    numeric = [c for c in numeric if c in common]
    categorical = [c for c in categorical if c in common]
    return df_train, df_val, numeric, categorical


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет нелинейные взаимодействия.
    Литобзор chemLOCA §3.1 указывает: T, pH, concentration_precursor —
    топ-3 важности; их взаимодействия дают +0.05 F1 на похожих задачах.
    """
    out = df.copy()
    # Безопасное создание ratio-фич с np.where для деления на 0
    if "core_b" in out.columns and "shell_b" in out.columns:
        out["b_ratio_core_shell"] = out["core_b"].astype(float) / np.where(
            out["shell_b"].astype(float).abs() > 1e-9, out["shell_b"].astype(float), 1.0)
    if "temperature_k" in out.columns and "Tc" in out.columns:
        out["T_over_Tc"] = out["temperature_k"].astype(float) / np.where(
            out["Tc"].astype(float).abs() > 1e-9, out["Tc"].astype(float), 1.0)
    if "core_alpha" in out.columns and "shell_alpha" in out.columns:
        out["alpha_sum"] = out["core_alpha"].astype(float) + out["shell_alpha"].astype(float)
    if "area/volume" in out.columns and "sphericity" in out.columns:
        out["av_sphericity"] = out["area/volume"].astype(float) * out["sphericity"].astype(float)
    if "core_pauling_electronegativity" in out.columns and "shell_b" in out.columns:
        out["electroneg_b_interaction"] = (
            out["core_pauling_electronegativity"].astype(float)
            * out["shell_b"].astype(float)
        )
    return out


# ------------------------------------------------------------------ models
def build_xgb():
    return xgb.XGBClassifier(
        n_estimators=600, max_depth=7, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        reg_alpha=0.1, reg_lambda=1.0,
        objective="multi:softprob", num_class=3,
        random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist",
    )


def build_lgb():
    return lgb.LGBMClassifier(
        n_estimators=600, num_leaves=63, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=10,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )


def build_cb_native(cat_features_idx):
    """CatBoost с native categorical handling (A2 из плана)."""
    return CatBoostClassifier(
        iterations=600, depth=6, learning_rate=0.04,
        l2_leaf_reg=3.0, random_seed=RANDOM_STATE,
        verbose=False, loss_function="MultiClass",
        cat_features=cat_features_idx,
    )


def build_preprocessor_for_trees(numeric, categorical):
    """Препроцессор для XGB/LGB (one-hot)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", num_pipe, numeric), ("cat", cat_pipe, categorical)],
        remainder="drop",
    )


def cb_prepare(df, numeric, categorical):
    """CatBoost ест raw df с указанием cat_features. Делаем impute сами."""
    out = df[numeric + categorical].copy()
    for c in numeric:
        out[c] = out[c].fillna(out[c].median())
    for c in categorical:
        out[c] = out[c].fillna("__nan__").astype(str)
    return out


# ------------------------------------------------------------------ stacking
def get_oof_predictions(factory, X, y, splitter, predict_proba=True,
                        groups=None, cat_mode=False, numeric=None,
                        categorical=None):
    """Out-of-fold predictions (proba) для одного base learner.
    Возвращает массив shape (n, n_classes)."""
    n = len(y)
    n_classes = len(np.unique(y))
    oof = np.zeros((n, n_classes), dtype=float)
    iterator = (splitter.split(X, y, groups=groups)
                if isinstance(splitter, GroupKFold) else splitter.split(X, y))
    for tr_idx, te_idx in iterator:
        if cat_mode:
            X_tr = cb_prepare(X.iloc[tr_idx], numeric, categorical)
            X_te = cb_prepare(X.iloc[te_idx], numeric, categorical)
            m = factory()
            cat_idx = [X_tr.columns.get_loc(c) for c in categorical]
            m.fit(Pool(X_tr, y[tr_idx], cat_features=cat_idx))
            oof[te_idx] = m.predict_proba(Pool(X_te, cat_features=cat_idx))
        else:
            pp = build_preprocessor_for_trees(numeric, categorical)
            X_tr = pp.fit_transform(X.iloc[tr_idx])
            X_te = pp.transform(X.iloc[te_idx])
            m = factory()
            m.fit(X_tr, y[tr_idx])
            oof[te_idx] = m.predict_proba(X_te)
    return oof


def stacking_cv(X, y, groups, numeric, categorical, splitter):
    """Полный stacking: 3 base learners → OOF → meta-LogReg."""
    cat_idx = [(numeric + categorical).index(c) for c in categorical]
    oof_xgb = get_oof_predictions(build_xgb, X, y, splitter,
                                  groups=groups, numeric=numeric,
                                  categorical=categorical)
    oof_lgb = get_oof_predictions(build_lgb, X, y, splitter,
                                  groups=groups, numeric=numeric,
                                  categorical=categorical)
    oof_cb = get_oof_predictions(
        lambda: build_cb_native([cb_prepare(X.iloc[:1], numeric, categorical)
                                  .columns.get_loc(c) for c in categorical]),
        X, y, splitter, groups=groups, cat_mode=True,
        numeric=numeric, categorical=categorical,
    )
    # Meta-features: концат 9 столбцов вероятностей
    meta_X = np.hstack([oof_xgb, oof_lgb, oof_cb])
    meta = LogisticRegression(max_iter=2000,
                              C=1.0, random_state=RANDOM_STATE)
    # Считаем CV F1 на самом meta-классификаторе с тем же splitter
    meta_f1s = []
    iterator = (splitter.split(meta_X, y, groups=groups)
                if isinstance(splitter, GroupKFold) else splitter.split(meta_X, y))
    for tr_idx, te_idx in iterator:
        meta_local = LogisticRegression(max_iter=2000,
                                        random_state=RANDOM_STATE)
        meta_local.fit(meta_X[tr_idx], y[tr_idx])
        y_pred = meta_local.predict(meta_X[te_idx])
        meta_f1s.append(f1_score(y[te_idx], y_pred, average="macro",
                                 zero_division=0))
    # Финальный meta на полном OOF
    meta.fit(meta_X, y)
    return {
        "cv_f1_mean": float(np.mean(meta_f1s)),
        "cv_f1_std": float(np.std(meta_f1s)),
        "cv_f1_folds": [float(x) for x in meta_f1s],
        "meta_model": meta,
        "oof_meta": meta_X,
    }


# ------------------------------------------------------------------ main
def main():
    print("=" * 70)
    print("M2 BOOST — CatBoost native + Stacking")
    print("=" * 70)

    df_train, df_val, numeric, categorical = load_data()
    print(f"[data] train={df_train.shape}, val={df_val.shape}")
    print(f"[features] numeric={len(numeric)}, categorical={len(categorical)}: "
          f"{categorical}")

    # Interaction features
    df_train_ext = add_interaction_features(df_train)
    df_val_ext = add_interaction_features(df_val)
    new_numeric = [c for c in df_train_ext.columns if c not in df_train.columns]
    print(f"[+features] interaction: {new_numeric}")
    numeric = numeric + new_numeric

    X = df_train_ext[numeric + categorical].copy()
    y = m2c.heb_to_class(df_train_ext[m2c.TARGET_COL].astype(float).values)
    groups = df_train_ext["formula"].astype(str).values

    X_val = df_val_ext[numeric + categorical].copy()
    y_val = m2c.heb_to_class(df_val_ext[m2c.TARGET_COL].astype(float).values)

    rkf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gkf = GroupKFold(n_splits=5)

    # ===== CatBoost native standalone =====
    print("\n[CatBoost NATIVE — без one-hot]")
    f1s_native_r, f1s_native_g = [], []
    for splitter_name, splitter, group_arg in [("random", rkf, None),
                                                ("group", gkf, groups)]:
        iterator = (splitter.split(X, y, groups=groups)
                    if isinstance(splitter, GroupKFold) else splitter.split(X, y))
        scores = []
        for tr_idx, te_idx in iterator:
            X_tr = cb_prepare(X.iloc[tr_idx], numeric, categorical)
            X_te = cb_prepare(X.iloc[te_idx], numeric, categorical)
            cat_idx_local = [X_tr.columns.get_loc(c) for c in categorical]
            m = build_cb_native(cat_idx_local)
            m.fit(Pool(X_tr, y[tr_idx], cat_features=cat_idx_local))
            y_pred = m.predict(Pool(X_te, cat_features=cat_idx_local)).ravel().astype(int)
            scores.append(f1_score(y[te_idx], y_pred, average="macro",
                                   zero_division=0))
        if splitter_name == "random":
            f1s_native_r = scores
        else:
            f1s_native_g = scores
    print(f"  Random 5-fold F1: {np.mean(f1s_native_r):.3f} ± "
          f"{np.std(f1s_native_r):.3f}")
    print(f"  Group  5-fold F1: {np.mean(f1s_native_g):.3f} ± "
          f"{np.std(f1s_native_g):.3f}")

    # ===== Stacking ensemble =====
    print("\n[STACKING — XGB+LGB+CatBoost → meta-LogReg]")
    print("  ... Random CV ...")
    stack_random = stacking_cv(X, y, None, numeric, categorical, rkf)
    print(f"  Random CV F1: {stack_random['cv_f1_mean']:.3f} ± "
          f"{stack_random['cv_f1_std']:.3f}")
    print("  ... GroupKFold CV ...")
    stack_group = stacking_cv(X, y, groups, numeric, categorical, gkf)
    print(f"  Group CV F1:  {stack_group['cv_f1_mean']:.3f} ± "
          f"{stack_group['cv_f1_std']:.3f}")

    # ===== External validation (на full train, оценка на val) =====
    print("\n[EXTERNAL VAL — stacking trained on full train]")
    cat_idx_in_X = [X.columns.get_loc(c) for c in categorical]
    # Базовые модели на полных train
    X_train_proc_xgb = build_preprocessor_for_trees(numeric, categorical)
    X_train_proc_xgb.fit(X)
    X_full_proc = X_train_proc_xgb.transform(X)
    X_val_proc = X_train_proc_xgb.transform(X_val)
    xgb_full = build_xgb(); xgb_full.fit(X_full_proc, y)
    lgb_full = build_lgb(); lgb_full.fit(X_full_proc, y)
    # CatBoost на raw
    X_full_cb = cb_prepare(X, numeric, categorical)
    X_val_cb = cb_prepare(X_val, numeric, categorical)
    cat_idx_cb = [X_full_cb.columns.get_loc(c) for c in categorical]
    cb_full = build_cb_native(cat_idx_cb)
    cb_full.fit(Pool(X_full_cb, y, cat_features=cat_idx_cb))
    # Meta-features для val
    p_xgb_val = xgb_full.predict_proba(X_val_proc)
    p_lgb_val = lgb_full.predict_proba(X_val_proc)
    p_cb_val = cb_full.predict_proba(Pool(X_val_cb, cat_features=cat_idx_cb))
    meta_X_val = np.hstack([p_xgb_val, p_lgb_val, p_cb_val])
    y_val_pred = stack_random["meta_model"].predict(meta_X_val)
    val_f1 = f1_score(y_val, y_val_pred, average="macro", zero_division=0)
    val_acc = accuracy_score(y_val, y_val_pred)
    val_bal = balanced_accuracy_score(y_val, y_val_pred)
    print(f"  Val macro F1: {val_f1:.3f}")
    print(f"  Val accuracy: {val_acc:.3f}")
    print(f"  Val balanced acc: {val_bal:.3f}")
    cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1, 2])
    print(f"  CM:\n{cm}")

    # ===== Сохранение =====
    bundle = {
        "xgb": xgb_full, "lgb": lgb_full, "cb": cb_full,
        "preprocessor_trees": X_train_proc_xgb,
        "meta_model": stack_random["meta_model"],
        "numeric": numeric, "categorical": categorical,
        "interaction_feature_names": new_numeric,
    }
    out_pkl = RESULTS / "module_2_stacking_v3.pkl"
    joblib.dump(bundle, out_pkl)
    print(f"\n[SAVE] {out_pkl}")

    final = {
        "config": {
            "approach": "CatBoost native + Stacking (XGB+LGB+CB → meta-LogReg)",
            "feature_mode": "STRICT",
            "interaction_features": new_numeric,
            "n_train": int(len(X)),
            "n_val": int(len(X_val)),
        },
        "baseline_comparison": {
            "v1_regression_random_cv_R2": 0.453,
            "v2_classifier_xgb_optuna_random_cv_F1": 0.648,
            "v2_classifier_xgb_optuna_group_cv_F1": 0.442,
            "v3_catboost_native_random_cv_F1": float(np.mean(f1s_native_r)),
            "v3_catboost_native_group_cv_F1": float(np.mean(f1s_native_g)),
            "v3_stacking_random_cv_F1": stack_random["cv_f1_mean"],
            "v3_stacking_group_cv_F1": stack_group["cv_f1_mean"],
        },
        "external_val_v3": {
            "macro_F1": float(val_f1),
            "accuracy": float(val_acc),
            "balanced_accuracy": float(val_bal),
            "confusion_matrix": cm.tolist(),
            "note": "100% составов val есть в train — in-domain memorization",
        },
        "details": {
            "catboost_native": {
                "random_folds": [float(x) for x in f1s_native_r],
                "group_folds": [float(x) for x in f1s_native_g],
            },
            "stacking": {
                "random_folds": stack_random["cv_f1_folds"],
                "group_folds": stack_group["cv_f1_folds"],
            },
        },
    }
    out_json = RESULTS / "module_2_stacking_v3_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {out_json}")

    print("\n" + "=" * 70)
    print("СВОДКА — поднять M2 (STRICT) F1")
    print("=" * 70)
    print(f"  v2 XGB Optuna     Random CV: 0.648")
    print(f"  v3 CatBoost native Random CV: {np.mean(f1s_native_r):.3f}")
    print(f"  v3 STACKING        Random CV: {stack_random['cv_f1_mean']:.3f}")
    print()
    print(f"  v2 XGB Optuna     GroupKFold: 0.442")
    print(f"  v3 CatBoost native GroupKFold: {np.mean(f1s_native_g):.3f}")
    print(f"  v3 STACKING        GroupKFold: {stack_group['cv_f1_mean']:.3f}")


if __name__ == "__main__":
    main()
