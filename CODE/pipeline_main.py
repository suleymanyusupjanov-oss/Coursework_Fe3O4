"""
========================================================================
ЦИФРОВОЙ ПАСПОРТ НАНОЧАСТИЦЫ — ИНТЕГРАЦИОННЫЙ PIPELINE 4 МОДУЛЕЙ
Курсовая работа: «Многоуровневая система ИИ-верификации наночастиц
магнетита (Fe3O4)», Университет ИТМО, НОЦ инфохимии, 2026.

Архитектура:

    SAMPLE/ (входная папка с одним образцом)
    ├── synthesis_params.json   → М0 (предсказание фазы по синтез-параметрам)
    ├── xrd_spectrum.xy         → М1 (детекция примеси Fe2O3 в Fe3O4)
    ├── vsm_params.json         → М2 (предсказание Exchange Bias)
    └── raman_spectrum.txt      → М3 (3-уровневый детектор фазы)
                                 ↓
    pipeline_main.py
        detect_available_data()        — какие входы есть
        run_module_0/1/2/3()           — каждый модуль независимо
        combine_results()              — rule-based mediator
        generate_passport()            — JSON + TXT + PNG
                                 ↓
    RESULTS/
    ├── passport_<sample_id>.json      — структурированные данные
    ├── passport_<sample_id>.txt       — человеко-читаемый отчёт
    └── passport_<sample_id>.png       — визуальная сводка

Логика агрегации (combine_results):
    VERDICT = PASS  — все доступные модули согласны на Fe3O4
                      без значимых flags
    VERDICT = WARN  — один модуль не согласен ИЛИ
                      Burn Detector сработал ИЛИ confidence низкая
    VERDICT = FAIL  — ≥2 модуля не согласны ИЛИ
                      M1 α > 0.20 ИЛИ
                      M3 классифицировал как hematite/maghemite

Демо-режим (--demo):
    Берёт одну строку из каждого датасета как искусственный «образец»:
        M0 → строка с Fe3O4 из Iron_oxide_synthesis_dataset.xlsx
        M1 → RRUFF Magnetite R060191 XRD
        M2 → одна строка из validation_dataset.csv
        M3 → RRUFF Magnetite R060191 Raman 532 нм
    Полезен для защиты курсовой — показать работу pipeline без
    реального образца с ВСМ/РФА/Раман-приборов ИТМО.

Запуск:
    python CODE/pipeline_main.py                      # реальный образец
    python CODE/pipeline_main.py --demo               # демо
    python CODE/pipeline_main.py --sample-dir SAMPLE  # своя папка
    python CODE/pipeline_main.py --skip-modules m2 m3 # частичная верификация

Автор: Suleyman Yusupov (ИТМО), научный руководитель — TBD.
Дата:  2026-04-27.
========================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------
# КОНФИГУРАЦИЯ ПУТЕЙ
# ----------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_ROOT / "CODE"
DATA_DIR = PROJECT_ROOT / "DATA"
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
SAMPLE_DIR_DEFAULT = PROJECT_ROOT / "SAMPLE"
RESULTS_DIR.mkdir(exist_ok=True)
SAMPLE_DIR_DEFAULT.mkdir(exist_ok=True)

# Делаем CODE доступным для импорта вспомогательных функций модулей
sys.path.insert(0, str(CODE_DIR))

# ----------------------------------------------------------------------
# ПУТИ К ОБУЧЕННЫМ МОДЕЛЯМ (создаются скриптами модулей)
# ----------------------------------------------------------------------

MODEL_PATHS = {
    "M0": RESULTS_DIR / "module_0_rf_model.pkl",
    "M1": RESULTS_DIR / "module_1_gbr_model.pkl",
    # M2 двойной режим (после ревизии 22.05.2026):
    # - M2_CLASSIFIER_STRICT — категория low/mid/high H_eb по параметрам синтеза
    #   (БЕЗ ВСМ-фич), 94 % acc, реальный pre-VSM скрининг
    # - M2_REGRESSOR_FULL_OPTUNA — точное H_eb (Oe) при наличии ВСМ-фич,
    #   Random CV R² = 0.45, MAE 163 Oe, post-VSM verification
    "M2_FULL": RESULTS_DIR / "module_2_xgb_model_FULL.pkl",                   # legacy
    "M2_REGRESSOR_FULL_OPTUNA": RESULTS_DIR / "module_2_xgb_model_FULL_optuna.pkl",
    "M2_CLASSIFIER_STRICT": RESULTS_DIR / "module_2_classifier_xgb_STRICT.pkl",
    "M2_STRICT": RESULTS_DIR / "module_2_xgb_model_STRICT.pkl",                # legacy
    # M3 хранится в нативном PyTorch формате: state_dict отдельно от config.
    # Загрузка через module_3_raman_1DCNN.load_cnn_from_pt().
    "M3": RESULTS_DIR / "module_3_cnn_model.pt",
    "M3_CONFIG": RESULTS_DIR / "module_3_cnn_config.pt",
}

# Классы M2 classifier (синхронизировано с module_2_vsm_classifier.CLASS_NAMES)
M2_CLASS_NAMES = ["low (<50 Oe)", "mid (50-500)", "high (≥500)"]
M2_CLASS_THRESHOLDS = (50.0, 500.0)

# Версии обученных моделей. Обновляются при каждом retrain
# (формат: M<n>_v<номер>_<дата YYYY-MM-DD>).
MODEL_VERSIONS = {
    "M0": "M0_v1_2026-04-27",
    "M1": "M1_v1_2026-04-27",
    "M2_FULL": "M2_v1_2026-04-26",
    "M2_STRICT": "M2_v1_2026-04-26",
    "M2_REGRESSOR_FULL_OPTUNA": "M2reg_v2_optuna_2026-05-22",  # +Optuna 40 trials
    "M2_CLASSIFIER_STRICT": "M2cls_v1_2026-05-22",             # 3-class, 94 % val acc
    # M3_v2: после ночного SA (146 итераций) → канонический mode параметров
    # nf=29 ks=11 nd=98 do=0.30 lr=0.0009; финальное обучение 30 эпох
    # на полных данных; формат сохранения — torch.save state_dict + config
    "M3": "M3_v2_2026-04-28",
}

# ----------------------------------------------------------------------
# ИМЕНА ВХОДНЫХ ФАЙЛОВ
# ----------------------------------------------------------------------

INPUT_FILES = {
    "M0": "synthesis_params.json",
    "M1": "xrd_spectrum.xy",
    "M2": "vsm_params.json",
    "M3": "raman_spectrum.txt",
}


# ----------------------------------------------------------------------
# СТРУКТУРЫ ДАННЫХ
# ----------------------------------------------------------------------


@dataclass
class ModuleResult:
    """Унифицированный результат от любого модуля."""

    module: str
    available: bool
    prediction: Optional[str] = None      # phase label или None
    confidence: Optional[float] = None    # 0.0 — 1.0
    flags: list[str] = field(default_factory=list)
    raw_metrics: dict = field(default_factory=dict)
    error: Optional[str] = None
    model_version: Optional[str] = None   # M<n>_v<номер>_<дата>

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# КЭШИРОВАННАЯ ЗАГРУЗКА МОДЕЛЕЙ
# ----------------------------------------------------------------------


def compute_file_sha256(path: Path) -> str:
    """Возвращает SHA-256 хеш файла как hex-строку.
    Используется для audit trail в JSON-паспорте."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(key: str) -> Any:
    """Загружает обученную модель по ключу из MODEL_PATHS.

    Для M0/M1/M2 — joblib (sklearn-pipelines).
    Для M3 — torch.load(state_dict) + torch.load(config) с реконструкцией
    архитектуры через module_3_raman_1DCNN.load_cnn_from_pt().

    Возвращает None если модель отсутствует или не загрузилась.
    """
    path = MODEL_PATHS.get(key)
    if path is None or not path.exists():
        return None
    try:
        if key == "M0":
            # FIX: M0 bundle содержит KFoldTargetEncoder, который при
            # обучении сохранён как __main__.KFoldTargetEncoder. Нужно
            # подложить его в __main__ перед joblib.load, иначе
            # AttributeError. Это стандартная проблема pickle для классов
            # из скриптов запускаемых как __main__.
            import sys
            import module_0_synthesis_RF as m0
            sys.modules["__main__"].KFoldTargetEncoder = m0.KFoldTargetEncoder
            return joblib.load(path)
        if key == "M3":
            # PyTorch: state_dict + config реконструируются в Raman1DCNN
            config_path = MODEL_PATHS.get("M3_CONFIG")
            if config_path is None or not config_path.exists():
                print(f"[WARN] M3: не найден config-файл {config_path}")
                return None
            import module_3_raman_1DCNN as m3
            return m3.load_cnn_from_pt(path, config_path)
        return joblib.load(path)
    except Exception as exc:
        print(f"[WARN] не удалось загрузить {key} ({path.name}): {exc}")
        return None


# ----------------------------------------------------------------------
# ДЕТЕКЦИЯ ВХОДНЫХ ДАННЫХ
# ----------------------------------------------------------------------


def detect_available_data(sample_dir: Path, skip_modules: set[str]) -> dict[str, Path | None]:
    """Возвращает {module: path или None}.

    Модуль считается доступным, если:
       - его файл существует в sample_dir
       - модуль не в списке skip_modules
       - его обученная модель в RESULTS_DIR существует (проверяется здесь же,
         чтобы не вводить в заблуждение «входной файл есть, всё ок»;
         фикс 22.05.2026)
    """
    # Какая модель нужна каждому модулю.
    # M2 v2 (ревизия 22.05.2026): достаточно ЛИБО classifier_strict (для
    # screening по synthesis_params), ЛИБО regressor (для VSM-инференса),
    # ЛИБО обоих — обработка ветвится внутри run_module_2.
    model_keys = {
        "M0": ["M0"],
        "M1": ["M1"],
        "M2": ["M2_CLASSIFIER_STRICT", "M2_REGRESSOR_FULL_OPTUNA", "M2_FULL"],
        "M3": ["M3", "M3_CONFIG"],
    }

    available: dict[str, Path | None] = {}
    for module, fname in INPUT_FILES.items():
        if module in skip_modules:
            available[module] = None
            continue
        fp = sample_dir / fname
        if not fp.exists():
            available[module] = None
            continue
        # Проверка наличия обученной модели — для M2 достаточно ХОТЯ БЫ ОДНОЙ
        required = model_keys.get(module, [])
        if module == "M2":
            present = [k for k in required if MODEL_PATHS.get(k, Path()).exists()]
            if not present:
                print(f"  [WARN] {module}: входной файл есть, но НИ ОДНОЙ модели {required}")
                available[module] = None
                continue
        else:
            missing = [k for k in required if not MODEL_PATHS.get(k, Path()).exists()]
            if missing:
                print(f"  [WARN] {module}: входной файл есть, но модель {missing} отсутствует")
                available[module] = None
                continue
        available[module] = fp
    return available


# ----------------------------------------------------------------------
# МОДУЛЬ 0 — ПРЕДСКАЗАНИЕ ФАЗЫ ПО СИНТЕЗУ
# ----------------------------------------------------------------------


def run_module_0(input_path: Path | None) -> ModuleResult:
    """Загружает synthesis_params.json и предсказывает is_magnetite.

    Ожидаемые поля JSON соответствуют колонкам Iron_oxide_synthesis_dataset.xlsx:
        precursor, [precursor] (как число в мМ), pH, Temp.1(oC), Time.1,
        Add.1, Add.2, Add.3, Solvent 1, Solvent 2, Solvent 3,
        volume1 (mL), volume2, volume3
    Любые недостающие поля → NaN/'__nan__' и заполняются импутером.
    """
    if input_path is None:
        return ModuleResult(module="M0", available=False)

    try:
        params = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ModuleResult(module="M0", available=True, error=f"JSON parse: {exc}")

    bundle = load_model("M0")
    if bundle is None:
        return ModuleResult(module="M0", available=True,
                            error="Модель module_0_rf_model.pkl не найдена. "
                                  "Запустите CODE/module_0_synthesis_RF.py.")

    # bundle — это dict {'preprocessor': ..., 'model': ...}
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]

    # Воспроизводим feature engineering из M0
    import module_0_synthesis_RF as m0  # noqa: E402

    try:
        # Превращаем JSON в одну строку DataFrame с теми же колонками,
        # что выдаёт m0.feature_engineering()
        row = {col: params.get(col) for col in (
            m0.NUMERIC_RAW_COLS + m0.CONCENTRATION_TEXT_COLS + m0.CATEGORICAL_RAW_COLS
        )}
        # Добавим обязательные служебные колонки, чтобы pipeline сработал
        row["precursor"] = params.get("precursor", "FeCl3")
        # Stub-колонки для target-полей: feature_engineering из M0 их читает
        # (TARGET_PHASE_COL='pruduct', TARGET_SIZE_COL='size'), но при
        # one-shot инференсе пользовательский synthesis_params.json
        # содержит только X-фичи без target. Без stub'ов — KeyError.
        # ИСПРАВЛЕНИЕ БАГА (28.04.2026): production-ready inference.
        row.setdefault("pruduct", "unknown_phase")
        row.setdefault("size", "")
        df = pd.DataFrame([row])
        df = m0.feature_engineering(df)

        # Те же фичи, что использовались при обучении
        numeric_cols = ["pH", "max_temp", "total_time", "n_stages", "total_volume_ml"]
        numeric_cols += [c + "_mM" for c in m0.CONCENTRATION_TEXT_COLS if (c + "_mM") in df.columns]
        numeric_cols = [c for c in numeric_cols if c in df.columns]
        categorical = [c for c in m0.CATEGORICAL_RAW_COLS if c in df.columns]
        df_features = df[numeric_cols + categorical].copy()

        # БАГ-ФИКС v2 (28.04.2026): используем сохранённые KFoldTargetEncoder
        # из bundle. Это даёт реальные target-encoded значения вместо 0.0
        # fallback и устраняет деградацию модели на one-shot inference.
        target_encoders = bundle.get("target_encoders", {})
        high_card_cat_train = bundle.get("high_card_cat", [])
        global_mean = bundle.get("global_mean", 0.043)
        for col in categorical:
            if col not in df_features.columns:
                df_features[col] = "__nan__"
        for col in high_card_cat_train:
            if col in target_encoders:
                # Применяем сохранённый encoder (вернёт smoothed mean для категории)
                df_features[col + "_te"] = target_encoders[col].transform(df_features[col])
            else:
                # Fallback: глобальный mean (~0.043 для is_magnetite)
                df_features[col + "_te"] = global_mean
        X_proc = preprocessor.transform(df_features)
        proba = model.predict_proba(X_proc)[0]
        # Защита от вырожденного классификатора (обучен только на одном классе):
        # без проверки len(proba) > 1 модель с одним классом вернёт proba=[1.0]
        # и pred=0 → silent wrong "other_phase" с confidence=1.0
        if len(proba) < 2:
            return ModuleResult(
                module="M0", available=True,
                error=f"Вырожденный классификатор: predict_proba вернул {len(proba)} классов "
                      f"(ожидалось 2 для бинарной задачи Fe3O4 vs other). "
                      f"Возможно модель обучена на одном классе."
            )
        p_fe3o4 = float(proba[1])
        pred = 1 if p_fe3o4 >= 0.5 else 0
        prediction = "Fe3O4" if pred == 1 else "other_phase"
        confidence = float(proba[pred])

        flags = []
        if confidence < 0.6:
            flags.append("low_confidence_M0")

        return ModuleResult(
            module="M0",
            available=True,
            prediction=prediction,
            confidence=confidence,
            flags=flags,
            raw_metrics={
                "P_Fe3O4": float(proba[1]) if len(proba) > 1 else float("nan"),
                "P_other": float(proba[0]),
            },
            model_version=MODEL_VERSIONS.get("M0"),
        )
    except Exception as exc:
        return ModuleResult(module="M0", available=True, error=f"inference: {exc}")


# ----------------------------------------------------------------------
# МОДУЛЬ 1 — ДОЛЯ ПРИМЕСИ Fe2O3 ПО XRD
# ----------------------------------------------------------------------


def _read_xy_spectrum(path: Path) -> np.ndarray:
    """Читает 2-колоночный CSV-формат (2θ, intensity).
    Поддерживает RRUFF-стиль с `##`-заголовком и comma-separator."""
    try:
        data = np.loadtxt(path, comments="#", delimiter=",")
    except ValueError:
        data = np.loadtxt(path, comments="#")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Не удалось распарсить спектр из {path.name}")
    return data


def run_module_1(input_path: Path | None) -> ModuleResult:
    """Подаёт XRD-спектр в pre-trained GBR; возвращает α (доля Fe2O3)."""
    if input_path is None:
        return ModuleResult(module="M1", available=False)

    model = load_model("M1")
    if model is None:
        return ModuleResult(module="M1", available=True,
                            error="Модель module_1_gbr_model.pkl не найдена.")

    try:
        import module_1_xrd_GBR as m1  # noqa: E402
        data = _read_xy_spectrum(input_path)
        tt, inten = data[:, 0], data[:, 1]
        grid = np.linspace(m1.TWO_THETA_MIN, m1.TWO_THETA_MAX, m1.N_POINTS)
        inten_resampled = np.interp(grid, tt, inten, left=0.0, right=0.0)
        if inten_resampled.max() > 0:
            inten_resampled = inten_resampled / inten_resampled.max()
        inten_resampled = np.clip(inten_resampled, 0.0, 1.0)

        alpha = float(np.clip(model.predict(inten_resampled.reshape(1, -1))[0], 0.0, 1.0))

        flags = []
        if alpha > 0.20:
            flags.append("high_impurity_alpha_gt_0.20")
        elif alpha > 0.05:
            flags.append("trace_impurity_0.05_to_0.20")

        # Threshold logic v3 (после ревизии 28.04.2026):
        # GBR-модель имеет regression-to-mean bias (~0.17 для чистого магнетита),
        # поэтому граница "Fe3O4" расширена до alpha < 0.20.
        # Confidence — интуитивно: чем меньше alpha (для Fe3O4 prediction)
        # или больше alpha (для Fe2O3 prediction), тем выше уверенность.
        # Линейное падение к 0 на границе 0.20 было слишком punitive
        # (α=0.17 давало conf=0.13, что вводило в заблуждение).
        if alpha < 0.20:
            prediction = "Fe3O4"
            # conf = 1 - alpha: интуитивно «насколько чистый»
            # α=0.0 → conf=1.0 (идеальный)
            # α=0.17 → conf=0.83 (с trace_impurity)
            # α=0.20 → conf=0.80 (граница)
            confidence = float(1.0 - alpha)
        elif alpha > 0.80:
            prediction = "Fe2O3"
            confidence = float(alpha)
        else:
            prediction = "mixed"
            # Максимум confidence в середине mixed-диапазона (α=0.5)
            confidence = 1.0 - 2.0 * abs(alpha - 0.5)

        return ModuleResult(
            module="M1",
            available=True,
            prediction=prediction,
            confidence=confidence,
            flags=flags,
            raw_metrics={"alpha_impurity_Fe2O3": alpha},
            model_version=MODEL_VERSIONS.get("M1"),
        )
    except Exception as exc:
        return ModuleResult(module="M1", available=True, error=f"inference: {exc}")


# ----------------------------------------------------------------------
# МОДУЛЬ 2 — ПРЕДСКАЗАНИЕ EXCHANGE BIAS
# ----------------------------------------------------------------------


def _heb_oe_to_class(heb_oe: float) -> int:
    """0=low, 1=mid, 2=high по физическим порогам M2 classifier."""
    if heb_oe < M2_CLASS_THRESHOLDS[0]:
        return 0
    if heb_oe < M2_CLASS_THRESHOLDS[1]:
        return 1
    return 2


def run_module_2(
    vsm_path: Path | None,
    synthesis_path: Path | None = None,
) -> ModuleResult:
    """Двойной режим М2 (ревизия 22.05.2026, исправлено 22.05.2026):

    ОБА режима читают ОДИН ФАЙЛ — vsm_params.json (схема ai-chem/MagnetExchangeBias):
      core, shell, formula, sphericity, core_b/alpha/beta/gamma, shell_*,
      temperature_k, fc_field_t, Tc, h_range_max_koe, area/volume,
      num_of_magn_ions, ... + (опц.) magnetic measurements
      (sat_em_g, coer_oe, mr, ver_shift_emu_g, exc_dir, ver_s_dir)

    1. **STRICT classifier** — категория H_eb low/mid/high. Обучен
       БЕЗ LEAKY_MAGNETIC_COLS (без выходных измерений на той же
       VSM-кривой). Реальный screening: 94 % acc на in-domain val,
       65 % macro-F1 на random 5-fold CV, 44 % F1 на GroupKFold by formula.
       Не требует ВСМ-измерения H_eb для предсказания категории.

    2. **FULL regressor** — точное H_eb (Oe) при наличии ВСМ-параметров.
       Random 5-fold CV R²≈0.45, MAE≈163 Oe. Post-VSM verification.

    Параметр `synthesis_path` сохранён для обратной совместимости (legacy),
    но не используется — оба режима работают через vsm_path.

    consistency_flag:
       - "agree"     — regression-категория совпадает с classifier-категорией
       - "disagree"  — расхождение → подозрительный образец
       - "n/a"       — один из режимов недоступен
    """
    _ = synthesis_path  # not used — оставлен для совместимости вызовов
    if vsm_path is None:
        return ModuleResult(module="M2", available=False)

    raw_metrics: dict[str, Any] = {}
    flags: list[str] = []
    primary_prediction: str | None = None
    primary_confidence: float | None = None
    primary_version_key: str = "M2_CLASSIFIER_STRICT"

    try:
        params_vsm = json.loads(vsm_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ModuleResult(module="M2", available=True,
                            error=f"JSON parse: {exc}")
    df_vsm = pd.DataFrame([params_vsm])

    # --- 1) STRICT classifier (приоритетный — screening) -------------
    cls_class_idx: int | None = None
    cls_pipe = load_model("M2_CLASSIFIER_STRICT")
    if cls_pipe is None:
        flags.append("M2_classifier_model_missing")
    else:
        try:
            cls_class_idx = int(cls_pipe.predict(df_vsm)[0])
            proba = cls_pipe.predict_proba(df_vsm)[0]
            cls_label = M2_CLASS_NAMES[cls_class_idx]
            cls_conf = float(proba[cls_class_idx])
            raw_metrics["screening_class_idx"] = cls_class_idx
            raw_metrics["screening_class_label"] = cls_label
            raw_metrics["screening_proba"] = {
                M2_CLASS_NAMES[i]: float(proba[i]) for i in range(len(proba))
            }
            primary_prediction = f"H_eb_class={cls_label}"
            primary_confidence = cls_conf
            if cls_conf < 0.5:
                flags.append("M2_classifier_low_confidence")
        except Exception as exc:
            flags.append(f"M2_classifier_error:{exc}")

    # --- 2) FULL regressor (post-VSM verification) -------------------
    reg_class_idx: int | None = None
    pipe = load_model("M2_REGRESSOR_FULL_OPTUNA") or load_model("M2_FULL")
    if pipe is None:
        flags.append("M2_regressor_model_missing")
    else:
        try:
            import module_2_vsm_xgboost as m2  # noqa: E402
            y_log = pipe.predict(df_vsm)
            y_pred = float(np.clip(np.exp(y_log[0]) - m2.LOG_EPS,
                                   0.0, m2.H_EB_MAX_OE))
            raw_metrics["H_eb_oe"] = y_pred
            raw_metrics["H_eb_mt"] = y_pred / 10.0
            reg_class_idx = _heb_oe_to_class(y_pred)
            raw_metrics["regression_class_idx"] = reg_class_idx
            raw_metrics["regression_class_label"] = M2_CLASS_NAMES[reg_class_idx]
            if y_pred < m2.H_EB_MIN_OE:
                flags.append("Heb_below_physical_min")
            if y_pred > m2.H_EB_MAX_OE * 0.9:
                flags.append("Heb_near_max")
            # Fallback primary если classifier не сработал
            if primary_prediction is None:
                primary_prediction = (
                    "Fe3O4_with_FM_AFM_interface" if y_pred > 50
                    else "weak_or_no_exchange_bias"
                )
                primary_confidence = 0.85 if 5 <= y_pred <= 2000 else 0.55
                primary_version_key = "M2_REGRESSOR_FULL_OPTUNA"
        except Exception as exc:
            flags.append(f"M2_regressor_error:{exc}")

    # --- 3) Consistency flag (если оба режима сработали) -------------
    if cls_class_idx is not None and reg_class_idx is not None:
        if cls_class_idx == reg_class_idx:
            raw_metrics["consistency_flag"] = "agree"
        else:
            raw_metrics["consistency_flag"] = "disagree"
            flags.append(
                f"M2_consistency_mismatch:"
                f"screening={M2_CLASS_NAMES[cls_class_idx]}"
                f"_vs_regression={M2_CLASS_NAMES[reg_class_idx]}"
            )
    else:
        raw_metrics["consistency_flag"] = "n/a"

    if primary_prediction is None:
        return ModuleResult(
            module="M2", available=True,
            error="Ни classifier, ни regressor не смогли отработать. "
                  "См. flags для деталей."
        )

    return ModuleResult(
        module="M2",
        available=True,
        prediction=primary_prediction,
        confidence=primary_confidence,
        flags=flags,
        raw_metrics=raw_metrics,
        model_version=MODEL_VERSIONS.get(primary_version_key),
    )


# ----------------------------------------------------------------------
# МОДУЛЬ 3 — 3-УРОВНЕВЫЙ ДЕТЕКТОР RAMAN
# ----------------------------------------------------------------------


def run_module_3(input_path: Path | None) -> ModuleResult:
    """Уровень 1 (rule-based) обязательно; Уровень 3 (CNN) — если модель есть."""
    if input_path is None:
        return ModuleResult(module="M3", available=False)

    try:
        import module_3_raman_1DCNN as m3  # noqa: E402
        data = _read_xy_spectrum(input_path)
        x, y = data[:, 0], data[:, 1]
        grid = np.linspace(m3.RAMAN_MIN, m3.RAMAN_MAX, m3.N_POINTS)
        y_resampled = np.interp(grid, x, y, left=0.0, right=0.0)
        if y_resampled.max() > 0:
            y_resampled = y_resampled / y_resampled.max()
        y_resampled = np.clip(y_resampled, 0.0, 1.0)

        # Уровень 1 — rule-based burn detector
        burn_info = m3.burn_detector_rule_based(y_resampled, grid)
        flags = []
        if burn_info["is_burnt"]:
            flags.append("M3_burn_detected")
        if burn_info["has_maghemite"]:
            flags.append("M3_maghemite_signature")

        # Уровень 3 — 1D CNN, если обучен
        cnn = load_model("M3")
        prediction = None
        confidence = None
        if cnn is not None:
            probs = cnn.predict_proba(y_resampled.reshape(1, -1).astype(np.float32))[0]
            pred_idx = int(np.argmax(probs))
            prediction = m3.CLASS_NAMES[pred_idx]
            confidence = float(probs[pred_idx])
            if confidence < 0.7:
                flags.append("M3_low_cnn_confidence")
        else:
            # Fallback на rule-based decision (без CNN)
            if burn_info["has_maghemite"]:
                prediction = "maghemite"
            elif burn_info["is_burnt"]:
                prediction = "hematite"
            else:
                prediction = "magnetite"
            confidence = 0.5  # rule-based — низкая уверенность по умолчанию
            flags.append("M3_rule_based_only_no_cnn")

        return ModuleResult(
            module="M3",
            available=True,
            prediction=prediction,
            confidence=confidence,
            flags=flags,
            raw_metrics={
                "burn_detected": bool(burn_info["is_burnt"]),
                "burn_reasons": burn_info["burn_reasons"],
                "maghemite_signature": bool(burn_info["has_maghemite"]),
                "peak_intensities": burn_info["peak_intensities"],
            },
            model_version=MODEL_VERSIONS.get("M3"),
        )
    except Exception as exc:
        return ModuleResult(module="M3", available=True, error=f"inference: {exc}")


# ----------------------------------------------------------------------
# COMBINE_RESULTS — RULE-BASED MEDIATOR
# ----------------------------------------------------------------------


def combine_results(results: dict[str, ModuleResult]) -> dict[str, Any]:
    """Агрегирует результаты 4 модулей в финальный verdict.

    Логика:
        VERDICT = PASS  — все доступные phase-предсказания согласны
                          с Fe3O4 и нет hard-flags
        VERDICT = WARN  — 1 модуль не согласен ИЛИ low_confidence
                          ИЛИ M3 burn_detected без других signals
        VERDICT = FAIL  — ≥2 модуля не согласны ИЛИ
                          M1 α > 0.20 ИЛИ
                          M3 предсказал hematite/maghemite с conf > 0.7
    """
    available = {k: v for k, v in results.items() if v.available and v.error is None}
    n_avail = len(available)

    # 1. Sub-verdicts от каждого модуля относительно «это магнетит?»
    # ВАЖНО (ревизия 22.05.2026): M2 НЕ участвует в phase-voting. H_eb —
    # характеристика FM/AFM-интерфейса, а не фазовый признак. Чистый Fe3O4
    # без обменно-связанного слоя имеет H_eb ≈ 0; не-Fe3O4 ферриты могут
    # давать H_eb > 100 Oe. Голосование по H_eb искажает combine_results.
    # M2 остаётся в raw_metrics и recommendations как информационный сигнал.
    is_magnetite_votes: dict[str, bool] = {}
    for k, r in available.items():
        if k == "M0":
            is_magnetite_votes["M0"] = r.prediction == "Fe3O4"
        elif k == "M1":
            is_magnetite_votes["M1"] = r.prediction == "Fe3O4"
        elif k == "M3":
            is_magnetite_votes["M3"] = r.prediction == "magnetite"

    n_yes = sum(is_magnetite_votes.values())
    n_no = sum(not v for v in is_magnetite_votes.values())
    n_phase_voters = len(is_magnetite_votes)  # M0+M1+M3 максимум 3

    # 2. Hard-fails
    hard_fails: list[str] = []
    if "M1" in available:
        alpha = available["M1"].raw_metrics.get("alpha_impurity_Fe2O3", 0.0)
        if alpha > 0.20:
            hard_fails.append(f"M1: примесь Fe2O3 = {alpha:.2%} > 20%")
    if "M3" in available:
        m3 = available["M3"]
        if m3.prediction in ("hematite", "maghemite") and (m3.confidence or 0) > 0.7:
            hard_fails.append(f"M3: классифицировано как {m3.prediction} "
                              f"с уверенностью {m3.confidence:.2f}")

    # 3. Soft warnings
    warnings_list: list[str] = []
    for k, r in available.items():
        for f in r.flags:
            warnings_list.append(f"{k}: {f}")

    # 4. Финальный verdict (логика v3 после ревизии 22.05.2026):
    #    - FAIL: n_avail == 0 (все модули упали с ошибкой) ИЛИ
    #            hard-fails (M1 α>0.20, M3 hematite/maghemite с conf>0.7) ИЛИ
    #            ≥2 фазовых модуля (M0/M1/M3) голосуют против Fe3O4
    #    - WARN: 1 фазовый модуль голосует против ИЛИ
    #            доступно <2 фазовых модулей (недостаточно cross-validation)
    #    - PASS: все доступные фазовые модули единогласно за Fe3O4 при ≥2
    #
    # ИЗМЕНЕНИЕ v3: при n_avail==0 (все модули с error) verdict=FAIL
    # с явным hard_fail. Раньше выдавался WARN, что методологически неверно.
    #
    # Soft warnings (trace_impurity, rule_based_only_no_cnn, etc.) НЕ
    # блокируют PASS — они отображаются отдельным блоком для информации
    # лаборанта. Graceful degradation: ошибка одного модуля не штрафует
    # verdict, если остальные модули единогласно подтверждают Fe3O4.
    if n_avail == 0:
        verdict = "FAIL"
        hard_fails.append(
            "Ни один модуль не дал результат: все 4 модуля либо отсутствуют, "
            "либо упали с ошибкой инференса. Верификация невозможна."
        )
    elif hard_fails or n_no >= 2:
        verdict = "FAIL"
    elif n_no == 1:
        verdict = "WARN"
    elif n_phase_voters < 2:
        # Недостаточно phase-модулей (M0/M1/M3) для cross-validation —
        # не можем ответственно сказать PASS даже при 1/1 за Fe3O4
        verdict = "WARN"
    else:
        # n_no == 0, n_phase_voters >= 2 → единогласное PASS
        verdict = "PASS"

    return {
        "verdict": verdict,
        "votes_is_magnetite": is_magnetite_votes,
        "n_modules_available": n_avail,
        "n_yes": n_yes,
        "n_no": n_no,
        "hard_fails": hard_fails,
        "warnings": warnings_list,
    }


# ----------------------------------------------------------------------
# GENERATE_PASSPORT — JSON + TXT + PNG
# ----------------------------------------------------------------------


def generate_recommendations(
    results: dict[str, "ModuleResult"], verdict: dict[str, Any]
) -> list[str]:
    """Генерирует список рекомендаций для лаборанта на основе flags и verdict.

    Логика — rule-based, без ML, чтобы каждая рекомендация была привязана
    к конкретной observable (flag/metric) и могла быть проверена на защите.
    """
    recs: list[str] = []

    # M0 — низкая уверенность синтез-классификатора
    m0 = results.get("M0")
    if m0 and m0.available and not m0.error:
        if (m0.confidence is not None and m0.confidence < 0.5):
            recs.append(
                "Параметры синтеза нетипичны для Fe3O4. "
                "Проверить pH (рекомендуемый диапазон 9-12) и температуру "
                "(180-220°C для гидротермального синтеза)."
            )

    # M1 — примесь гематита по XRD
    m1 = results.get("M1")
    if m1 and m1.available and not m1.error:
        alpha = m1.raw_metrics.get("alpha_impurity_Fe2O3", 0.0)
        if "high_impurity_alpha_gt_0.20" in m1.flags or alpha > 0.20:
            recs.append(
                "Критическое загрязнение гематитом (alpha > 20%). "
                "Рекомендуется повторный синтез с контролем pH (>10) "
                "и температуры (180-200°C, не выше)."
            )
        elif "trace_impurity_0.05_to_0.20" in m1.flags:
            recs.append(
                "Обнаружена следовая примесь гематита (5-20%). "
                "pH следует поднять > 10 для подавления гематита при синтезе."
            )

    # M3 — лазерный ожог или маггемит
    m3 = results.get("M3")
    if m3 and m3.available and not m3.error:
        if "M3_burn_detected" in m3.flags:
            recs.append(
                "Обнаружен лазерный ожог при Раман-измерении. "
                "Повторить измерение при мощности лазера < 0.1 мВт "
                "и/или с использованием 785 нм вместо 532 нм."
            )
        if "M3_maghemite_signature" in m3.flags:
            recs.append(
                "Обнаружен маггемит (gamma-Fe2O3) — возможно неполное "
                "окисление при синтезе или частичный лазерный ожог. "
                "Проверить условия отжига и снизить мощность лазера."
            )

    # Системные рекомендации по итоговому verdict
    v = verdict.get("verdict", "")
    if v == "WARN":
        if verdict.get("n_modules_available", 0) < 4:
            recs.append(
                "Рекомендуется дополнительная верификация недостающими методами "
                f"({verdict['n_modules_available']}/4 модулей пока подтверждают)."
            )
    elif v == "FAIL":
        recs.append(
            "Образец не прошёл верификацию. Повторный синтез обязателен. "
            "См. Hard Fails выше для конкретных причин."
        )

    if not recs:
        recs.append(
            "Образец прошёл многоуровневую верификацию без замечаний. "
            "Пригоден для дальнейшего использования."
        )
    return recs


def generate_passport(
    sample_id: str,
    sample_dir: Path,
    results: dict[str, ModuleResult],
    verdict: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Создаёт три выходных файла: JSON, TXT, PNG."""
    paths: dict[str, Path] = {}
    timestamp = datetime.now().isoformat(timespec="seconds")

    # Audit trail: SHA-256 хеши всех входных файлов, которые реально использовались
    input_files_sha256: dict[str, str] = {}
    for module_key, fname in INPUT_FILES.items():
        fp_in = sample_dir / fname
        if fp_in.exists():
            try:
                input_files_sha256[fname] = compute_file_sha256(fp_in)
            except Exception as exc:
                input_files_sha256[fname] = f"<error: {exc}>"

    # Audit trail: SHA-256 хеши обученных моделей. Без них paspport
    # неполный — можно подменить модель и получить другой verdict при
    # тех же входных данных. Добавлено 22.05.2026.
    model_files_sha256: dict[str, str] = {}
    for key, mpath in MODEL_PATHS.items():
        if mpath.exists():
            try:
                model_files_sha256[key] = compute_file_sha256(mpath)
            except Exception as exc:
                model_files_sha256[key] = f"<error: {exc}>"

    # Рекомендации лаборанту на основе flags и verdict
    recommendations = generate_recommendations(results, verdict)

    # JSON — структурированный
    passport = {
        "sample_id": sample_id,
        "timestamp": timestamp,
        "sample_dir": str(sample_dir),
        "input_files_sha256": input_files_sha256,
        "model_files_sha256": model_files_sha256,
        "model_versions": MODEL_VERSIONS,
        "modules": {k: r.to_dict() for k, r in results.items()},
        "verdict": verdict,
        "recommendations": recommendations,
    }
    json_path = output_dir / f"passport_{sample_id}.json"
    json_path.write_text(json.dumps(passport, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["json"] = json_path

    # TXT — человеко-читаемый
    txt_lines = [
        "=" * 70,
        f"ЦИФРОВОЙ ПАСПОРТ НАНОЧАСТИЦЫ — sample_id = {sample_id}",
        f"Сгенерирован: {timestamp}",
        f"Источник: {sample_dir.name}",
        "=" * 70,
        "",
    ]
    for k in ["M0", "M1", "M2", "M3"]:
        r = results.get(k)
        if r is None:
            continue
        txt_lines.append(f"--- {k}: {r.module} ---")
        if not r.available:
            txt_lines.append("  [НЕ ЗАПУЩЕН: входной файл отсутствует]")
        elif r.error:
            txt_lines.append(f"  [ОШИБКА]: {r.error}")
        else:
            pred = r.prediction or "—"
            conf = f"{r.confidence:.3f}" if r.confidence is not None else "—"
            txt_lines.append(f"  Предсказание: {pred}")
            txt_lines.append(f"  Уверенность: {conf}")
            if r.flags:
                txt_lines.append(f"  Флаги: {', '.join(r.flags)}")
            for kk, vv in r.raw_metrics.items():
                if isinstance(vv, dict):
                    continue
                if isinstance(vv, float):
                    txt_lines.append(f"    {kk}: {vv:.4g}")
                else:
                    txt_lines.append(f"    {kk}: {vv}")
        txt_lines.append("")

    txt_lines += [
        "=" * 70,
        "ИТОГОВЫЙ ВЕРДИКТ",
        "=" * 70,
        f"  VERDICT:  {verdict['verdict']}",
        f"  Доступно модулей:  {verdict['n_modules_available']}/4",
        f"  «За» Fe3O4:  {verdict['n_yes']}",
        f"  «Против»: {verdict['n_no']}",
        "",
    ]
    if verdict["hard_fails"]:
        txt_lines.append("  HARD FAILS:")
        for hf in verdict["hard_fails"]:
            txt_lines.append(f"    - {hf}")
    if verdict["warnings"]:
        txt_lines.append("  WARNINGS:")
        for w in verdict["warnings"]:
            txt_lines.append(f"    - {w}")

    # Раздел рекомендаций
    txt_lines.append("")
    txt_lines.append("=" * 70)
    txt_lines.append("РЕКОМЕНДАЦИИ")
    txt_lines.append("=" * 70)
    for i, rec in enumerate(recommendations, start=1):
        txt_lines.append(f"  {i}. {rec}")

    # Audit trail (SHA-256 + версии моделей)
    txt_lines.append("")
    txt_lines.append("=" * 70)
    txt_lines.append("AUDIT TRAIL")
    txt_lines.append("=" * 70)
    txt_lines.append("Входные файлы (SHA-256):")
    if input_files_sha256:
        for fname, h in input_files_sha256.items():
            txt_lines.append(f"  {fname}:")
            txt_lines.append(f"    {h}")
    else:
        txt_lines.append("  (нет входных файлов)")
    txt_lines.append("")
    txt_lines.append("Обученные модели (SHA-256):")
    if model_files_sha256:
        for key, h in model_files_sha256.items():
            txt_lines.append(f"  {key}: {h}")
    else:
        txt_lines.append("  (модели отсутствуют)")
    txt_lines.append("")
    txt_lines.append("Версии моделей:")
    for k, r in results.items():
        if r is not None and r.model_version:
            txt_lines.append(f"  {k}: {r.model_version}")
    txt_lines.append("")
    txt_lines.append("=" * 70)
    txt_path = output_dir / f"passport_{sample_id}.txt"
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
    paths["txt"] = txt_path

    # PNG — визуальная сводка
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)

    # (1) Заголовок + verdict-индикатор
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    color = {"PASS": "#2ecc71", "WARN": "#f39c12", "FAIL": "#e74c3c"}.get(verdict["verdict"], "#888")
    ax_title.text(0.5, 0.7, f"Цифровой паспорт: {sample_id}",
                  fontsize=18, weight="bold", ha="center")
    ax_title.text(0.5, 0.3, f"VERDICT: {verdict['verdict']}",
                  fontsize=24, weight="bold", ha="center", color=color)

    # (2) Confidence-bar по модулям
    ax_conf = fig.add_subplot(gs[1, 0])
    modules_order = ["M0", "M1", "M2", "M3"]
    confs = [results[k].confidence if (k in results and results[k].confidence is not None) else 0.0
             for k in modules_order]
    bar_colors = ["#3498db" if (k in results and results[k].available and not results[k].error)
                  else "#bdc3c7" for k in modules_order]
    ax_conf.barh(modules_order, confs, color=bar_colors, edgecolor="black")
    ax_conf.set_xlim(0, 1)
    ax_conf.set_xlabel("Confidence")
    ax_conf.set_title("Уверенность по модулям")
    ax_conf.invert_yaxis()
    ax_conf.grid(axis="x", alpha=0.3)

    # (3) Голоса is_magnetite
    ax_votes = fig.add_subplot(gs[1, 1])
    votes = verdict["votes_is_magnetite"]
    if votes:
        keys = list(votes.keys())
        values = [1 if votes[k] else 0 for k in keys]
        ax_votes.bar(keys, values, color=["#27ae60" if v else "#c0392b" for v in values],
                     edgecolor="black")
        ax_votes.set_ylim(0, 1.2)
        ax_votes.set_yticks([0, 1])
        ax_votes.set_yticklabels(["NO", "YES"])
        ax_votes.set_title("Голоса «это Fe3O4?»")
        ax_votes.grid(axis="y", alpha=0.3)
    else:
        ax_votes.axis("off")
        ax_votes.text(0.5, 0.5, "Нет данных", ha="center", va="center")

    # (4) Текстовая сводка
    ax_summary = fig.add_subplot(gs[2, :])
    ax_summary.axis("off")
    summary_lines = []
    for k in modules_order:
        r = results.get(k)
        if r is None:
            continue
        if not r.available:
            line = f"{k}: [не запущен]"
        elif r.error:
            line = f"{k}: [ошибка: {r.error[:50]}]"
        else:
            line = f"{k}: {r.prediction}  (conf={r.confidence:.3f})" if r.confidence else \
                   f"{k}: {r.prediction}"
            if r.flags:
                line += f"  [{', '.join(r.flags[:2])}]"
        summary_lines.append(line)
    ax_summary.text(0.05, 0.95, "\n".join(summary_lines), fontsize=10,
                    family="monospace", va="top")

    fig.suptitle(f"Сгенерирован {timestamp}", fontsize=9, y=0.99)
    png_path = output_dir / f"passport_{sample_id}.png"
    fig.savefig(png_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths["png"] = png_path
    return paths


# ----------------------------------------------------------------------
# DEMO MODE — собираем sample из существующих датасетов
# ----------------------------------------------------------------------


def prepare_demo_sample(demo_dir: Path) -> str:
    """Собирает один тестовый «образец» из наших датасетов и кладёт в demo_dir.
    Возвращает sample_id."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    sample_id = "DEMO_Fe3O4_R060191"

    # M0 — берём строку с product == 'fe3o4' из xlsx
    xlsx_path = PROJECT_ROOT / "Iron_oxide_synthesis_dataset.xlsx"
    if xlsx_path.exists():
        df = pd.read_excel(xlsx_path, sheet_name=0, header=1)
        df = df.dropna(subset=["precursor"])
        magn = df[df["pruduct"].astype(str).str.lower().str.contains("fe3o4", na=False)]
        if len(magn) > 0:
            row = magn.iloc[0].to_dict()
            # сериализуемые типы
            row_json = {k: (None if pd.isna(v) else (
                float(v) if isinstance(v, (np.floating,)) else
                int(v) if isinstance(v, (np.integer,)) else
                str(v))) for k, v in row.items()}
            (demo_dir / "synthesis_params.json").write_text(
                json.dumps(row_json, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[DEMO] M0: synthesis_params.json создан из строки PNNL "
                  f"(precursor={row['precursor']}, product={row['pruduct']})")

    # M1 — RRUFF Magnetite XRD
    rruff_xrd = PROJECT_ROOT / "DATA" / "RRUFF_XRD"
    cands = list(rruff_xrd.glob("Magnetite__R060191*Powder*.txt"))
    if cands:
        # копируем как xrd_spectrum.xy
        target = demo_dir / "xrd_spectrum.xy"
        target.write_bytes(cands[0].read_bytes())
        print(f"[DEMO] M1: xrd_spectrum.xy ← {cands[0].name}")

    # M2 — одна строка из validation_dataset.csv
    # Выбираем строку с НАИВЫСШИМ H_eb для демонстрации сильного
    # exchange-bias signal (предпочтительно Fe3O4-подобная система,
    # где модель должна предсказать «strong FM-AFM interface»).
    val_csv = PROJECT_ROOT / "validation_dataset.csv"
    if val_csv.exists():
        df = pd.read_csv(val_csv)
        # Сортируем по exc_bias_oe убыванию, берём первую (highest H_eb)
        if "exc_bias_oe" in df.columns:
            df_sorted = df.sort_values("exc_bias_oe", ascending=False, na_position="last")
            row = df_sorted.iloc[0].to_dict()
        else:
            row = df.iloc[0].to_dict()
        row_json = {k: (None if pd.isna(v) else (
            float(v) if isinstance(v, (np.floating,)) else
            int(v) if isinstance(v, (np.integer,)) else
            str(v))) for k, v in row.items()}
        (demo_dir / "vsm_params.json").write_text(
            json.dumps(row_json, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DEMO] M2: vsm_params.json создан "
              f"(formula={row.get('formula', '?')}, "
              f"H_eb={row.get('exc_bias_oe', '?')} Oe)")

    # M3 — RRUFF Magnetite Raman 532
    rruff_raman = PROJECT_ROOT / "DATA" / "RRUFF_spectra"
    cands = list(rruff_raman.glob("Magnetite__R060191__Raman__532*Processed*.txt"))
    if cands:
        target = demo_dir / "raman_spectrum.txt"
        target.write_bytes(cands[0].read_bytes())
        print(f"[DEMO] M3: raman_spectrum.txt ← {cands[0].name}")

    return sample_id


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Цифровой паспорт наночастицы Fe3O4")
    p.add_argument("--sample-dir", type=str, default=str(SAMPLE_DIR_DEFAULT),
                   help="Папка с входными файлами (synthesis_params.json и т.д.)")
    p.add_argument("--demo", action="store_true",
                   help="Демо-режим: собрать sample из наших датасетов")
    p.add_argument("--output-dir", type=str, default=str(RESULTS_DIR),
                   help="Куда сохранять JSON/TXT/PNG паспорт")
    p.add_argument("--sample-id", type=str, default=None,
                   help="Идентификатор образца (по умолчанию — имя папки)")
    p.add_argument("--skip-modules", nargs="+", default=[],
                   help="Список модулей пропустить, например M0 M2")
    return p.parse_args()


def main():
    args = parse_args()
    skip = set(m.upper() for m in args.skip_modules)

    if args.demo:
        sample_dir = SAMPLE_DIR_DEFAULT / "demo"
        sample_id = prepare_demo_sample(sample_dir)
    else:
        sample_dir = Path(args.sample_dir)
        sample_id = args.sample_id or sample_dir.name or "sample"

    print(f"\n{'='*70}\nЗапуск pipeline для sample_id = {sample_id}\n{'='*70}")

    available = detect_available_data(sample_dir, skip)
    print("\n[INPUTS] обнаружены:")
    for m, p in available.items():
        if m in skip:
            print(f"  {m}: ПРОПУЩЕН (--skip-modules)")
        elif p is None:
            print(f"  {m}: нет входного файла")
        else:
            print(f"  {m}: {p.name}")

    print("\n[RUN] выполняем модули...")
    # M2 теперь принимает ОБА пути:
    #   - vsm_params.json     — для regressor (FULL)
    #   - synthesis_params.json — для classifier (STRICT screening)
    # Хотя бы один должен быть.
    results = {
        "M0": run_module_0(available["M0"]),
        "M1": run_module_1(available["M1"]),
        "M2": run_module_2(
            vsm_path=available["M2"],
            synthesis_path=available["M0"],
        ),
        "M3": run_module_3(available["M3"]),
    }

    for k, r in results.items():
        if not r.available:
            print(f"  {k}: пропущен")
        elif r.error:
            print(f"  {k}: [ОШИБКА] {r.error[:80]}")
        else:
            print(f"  {k}: {r.prediction} (conf={r.confidence:.3f})" if r.confidence else
                  f"  {k}: {r.prediction}")

    print("\n[COMBINE] агрегация результатов...")
    verdict = combine_results(results)
    print(f"  VERDICT: {verdict['verdict']}  "
          f"({verdict['n_yes']}/{verdict['n_modules_available']} модулей за Fe3O4)")
    if verdict["hard_fails"]:
        for hf in verdict["hard_fails"]:
            print(f"  HARD FAIL: {hf}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = generate_passport(sample_id, sample_dir, results, verdict, output_dir)
    print(f"\n[SAVE] паспорт сгенерирован:")
    for kind, p in paths.items():
        print(f"  {kind}: {p}")


if __name__ == "__main__":
    main()
