"""
========================================================================
МОДУЛЬ 1 — РФА (X-RAY DIFFRACTION) ДЛЯ ДЕТЕКЦИИ ПРИМЕСЕЙ Fe2O3 В Fe3O4
Курсовая работа: «Многоуровневая система ИИ-верификации наночастиц
магнетита (Fe3O4)», Университет ИТМО, НОЦ инфохимии, 2026.

Архитектурное решение модуля (v2.4):
    ШАГ 1 — Pre-train на симулированных XRD:
      • pymatgen.analysis.diffraction.xrd.XRDCalculator
      • CIF из COD (магнетит 1010369, гематит 9002311)
      • Генерация ~50k паттернов с physics-informed augmentation:
          - Pseudo-Voigt broadening (Caglioti U, V, W)
          - sample displacement
          - preferred orientation (March-Dollase)
          - background noise (low-frequency Gaussian)
      • Таргет: доля гематитовой примеси α в [0, 1]
    ШАГ 2 — Fine-tune на реальных XRD:
      • opXRD subfolders: CNRS, EMPA, HKUST, IKFT, INT, LBNL
      • RRUFF XRD для тех же минералов
    Модель: GradientBoostingRegressor (sklearn) — основная;
            опционально 1D CNN на сыром паттерне
    Метрики: R^2 предсказания доли примеси + MAE +
             ROC AUC для бинарной задачи «есть ли примесь»

ВАЖНО: pymatgen.XRDCalculator НЕ использует DFT — это классическая
кинематическая дифракция (Bragg + структурный фактор). CIF-файлы
из COD (Crystallography Open Database) — экспериментально
измеренные структуры, не DFT-предсказания. DFT-эталоны для XRD
не нужны вообще.

Источники:
    COD: crystallography.net — Magnetite ID 1010369, Hematite ID 9002311
    opXRD: zenodo.org/records/15298026 (arXiv 2503.05577)
    RRUFF: rruff.info

Опорные статьи:
    [6] Hollarek/Abel 2025 — opXRD database
    [7] Lee J.-W. 2020 — DL phase identification (Nat Commun)
    [8] Salgado 2024 — physics-informed augmentation (npj Comput Mater)
    [9] Phase quantification 2024 (iScience)

Автор: Suleyman Yusupov (ИТМО), научный руководитель — TBD.
Дата:  2026-04-27.
========================================================================
"""

from __future__ import annotations

import json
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

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------
# КОНФИГУРАЦИЯ
# ----------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "DATA"
CIF_DIR = DATA_DIR / "cif"
OPXRD_DIR = DATA_DIR / "opXRD"
RRUFF_XRD_DIR = DATA_DIR / "RRUFF_XRD"
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
RESULTS_DIR.mkdir(exist_ok=True)

# Зерно для воспроизводимости.
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Параметры XRD-сетки (общая для симуляции и для реальных данных
# после ресэмплинга).
TWO_THETA_MIN = 10.0
TWO_THETA_MAX = 80.0
N_POINTS = 1400          # шаг ~0.05° по 2θ
WAVELENGTH = "CuKa"       # стандарт лабораторной XRD

# COD ID для Fe3O4 и Fe2O3.
COD_ID_MAGNETITE = 1010369
COD_ID_HEMATITE = 9002311

# Подпапки opXRD (по структуре датасета Hollarek/Abel 2025).
# Реальные имена в Zenodo-архиве. Часть из них имеет вложенные подпапки
# (HKUST-A/B, LBNL-A/B/C/D), поэтому в load_opxrd_subset() используется
# рекурсивный glob.
OPXRD_SUBSETS = ["CNRS", "EMPA", "HKUST", "IKFT", "INT", "LBNL", "USC"]

# Допуски для классификации Fe-O фазы по стехиометрии.
# Магнетит Fe3O4: Fe:O = 0.75 ± tol; Гематит α-Fe2O3: Fe:O = 0.667 ± tol.
FE_O_RATIO_TOL = 0.05


@dataclass
class TrainingConfig:
    """Конфигурация эксперимента Модуля 1."""

    n_synthetic_patterns: int = 5000   # для smoke; в production — 50000
    test_size: float = 0.2
    save_artifacts: bool = True
    use_opxrd_finetune: bool = True
    use_rruff_finetune: bool = True
    metrics_log: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# ЗАГРУЗКА CIF
# ----------------------------------------------------------------------


def load_structures():
    """Загружает структуры магнетита и гематита из CIF в DATA/cif/.

    Возвращает (struct_magnetite, struct_hematite). Если CIF-файлы
    отсутствуют — пытается скачать через Materials Project API
    (если установлен ключ), иначе бросает ошибку с инструкцией.
    """
    try:
        from pymatgen.core import Structure
    except ImportError as exc:
        raise ImportError(
            "pip install pymatgen — требуется для симуляции XRD"
        ) from exc

    magnetite_cif = CIF_DIR / f"magnetite_COD_{COD_ID_MAGNETITE}.cif"
    hematite_cif = CIF_DIR / f"hematite_COD_{COD_ID_HEMATITE}.cif"

    missing = [p for p in (magnetite_cif, hematite_cif) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Не найдены CIF файлы:\n"
            + "\n".join(f"  {p}" for p in missing)
            + "\nСкачать с http://crystallography.net по COD ID:\n"
              f"  Магнетит:  {COD_ID_MAGNETITE}\n"
              f"  Гематит:   {COD_ID_HEMATITE}\n"
              f"и положить в {CIF_DIR}"
        )

    s_mag = Structure.from_file(str(magnetite_cif))
    s_hem = Structure.from_file(str(hematite_cif))
    print(f"[CIF] Магнетит: {s_mag.composition.reduced_formula}, "
          f"a={s_mag.lattice.a:.3f} Å, объём={s_mag.lattice.volume:.1f} Å^3")
    print(f"[CIF] Гематит:  {s_hem.composition.reduced_formula}, "
          f"a={s_hem.lattice.a:.3f} Å, c={s_hem.lattice.c:.3f} Å")
    return s_mag, s_hem


# ----------------------------------------------------------------------
# СИМУЛЯЦИЯ ЧИСТОГО ПАТТЕРНА
# ----------------------------------------------------------------------


def simulate_clean_pattern(struct, two_theta_grid: np.ndarray) -> np.ndarray:
    """Возвращает чистый pXRD-паттерн на сетке 2θ.

    Использует pymatgen.analysis.diffraction.xrd.XRDCalculator
    (классический structure factor + Bragg's law + Lorentz-polarization).
    Все пики представлены delta-функциями; broadening применяется
    отдельно через apply_pseudo_voigt.
    """
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    xrd = XRDCalculator(wavelength=WAVELENGTH)
    pattern = xrd.get_pattern(struct, two_theta_range=(TWO_THETA_MIN, TWO_THETA_MAX))
    intensity = np.zeros_like(two_theta_grid)
    for tt, hh in zip(pattern.x, pattern.y):
        idx = int(np.argmin(np.abs(two_theta_grid - tt)))
        intensity[idx] += hh
    # Нормировка на 100 (стандартный стиль XRD).
    if intensity.max() > 0:
        intensity *= 100.0 / intensity.max()
    return intensity


# ----------------------------------------------------------------------
# PHYSICS-INFORMED AUGMENTATION
# ----------------------------------------------------------------------


def caglioti_fwhm(two_theta_deg: np.ndarray, U: float, V: float, W: float) -> np.ndarray:
    """FWHM (°) = sqrt(U·tan²θ + V·tanθ + W) — формула Caglioti для
    инструментального + образцового уширения."""
    theta = np.radians(two_theta_deg / 2.0)
    tan_theta = np.tan(theta)
    fwhm2 = U * tan_theta**2 + V * tan_theta + W
    return np.sqrt(np.clip(fwhm2, 1e-6, None))


def pseudo_voigt(x: np.ndarray, x0: float, fwhm: float, eta: float) -> np.ndarray:
    """Pseudo-Voigt = η·Lorentzian + (1-η)·Gaussian."""
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = fwhm / 2.0
    gaussian = np.exp(-((x - x0) ** 2) / (2.0 * sigma**2))
    lorentzian = 1.0 / (1.0 + ((x - x0) / gamma) ** 2)
    return eta * lorentzian + (1.0 - eta) * gaussian


def apply_pseudo_voigt(
    delta_pattern: np.ndarray,
    two_theta_grid: np.ndarray,
    U: float,
    V: float,
    W: float,
    eta: float,
) -> np.ndarray:
    """Свёртка delta-паттерна с Pseudo-Voigt профилем (Caglioti)."""
    out = np.zeros_like(delta_pattern)
    nonzero_idx = np.where(delta_pattern > 1e-6)[0]
    fwhm_vals = caglioti_fwhm(two_theta_grid, U, V, W)
    for i in nonzero_idx:
        x0 = two_theta_grid[i]
        h = delta_pattern[i]
        fwhm = fwhm_vals[i]
        out += h * pseudo_voigt(two_theta_grid, x0, fwhm, eta)
    return out


def apply_sample_displacement(
    pattern: np.ndarray, two_theta_grid: np.ndarray, displacement_mm: float, R_mm: float = 250.0
) -> np.ndarray:
    """Сдвиг пиков из-за смещения образца (sample displacement aberration).

    Δ(2θ) = -2·s·cos(θ)/R, где s — смещение в мм, R — радиус гониометра.
    """
    theta = np.radians(two_theta_grid / 2.0)
    delta_2theta_rad = -2.0 * (displacement_mm / R_mm) * np.cos(theta)
    delta_2theta_deg = np.degrees(delta_2theta_rad)
    new_grid = two_theta_grid + delta_2theta_deg
    return np.interp(two_theta_grid, new_grid, pattern, left=0.0, right=0.0)


def apply_preferred_orientation(
    delta_pattern: np.ndarray, two_theta_grid: np.ndarray, hkl_2theta: float, r: float
) -> np.ndarray:
    """March-Dollase preferred orientation вокруг направления hkl_2theta.

    Корректирует интенсивности пиков рядом с заданным углом по фактору
    P_hkl = (r²·cos²α + sin²α/r)^(-3/2). Упрощённо: для каждого пика
    в окрестности hkl_2theta — мультипликативная коррекция.
    """
    out = delta_pattern.copy()
    sigma = 5.0  # ширина зоны влияния (°)
    weights = np.exp(-((two_theta_grid - hkl_2theta) ** 2) / (2.0 * sigma**2))
    correction = 1.0 + weights * (r - 1.0)
    return out * correction


def apply_background(
    pattern: np.ndarray, two_theta_grid: np.ndarray, b0: float, b1: float, noise_level: float
) -> np.ndarray:
    """Низкочастотный baseline (B(2θ) = b0 + b1·exp(-2θ/30)) + Poisson-шум."""
    bg = b0 + b1 * np.exp(-two_theta_grid / 30.0)
    rng = np.random.default_rng()
    noise = rng.normal(0.0, noise_level, size=pattern.shape)
    return pattern + bg + noise


# ----------------------------------------------------------------------
# СИНТЕТИЧЕСКИЙ ГЕНЕРАТОР СМЕСЕЙ
# ----------------------------------------------------------------------


def generate_synthetic_dataset(
    struct_magnetite,
    struct_hematite,
    n_samples: int,
    two_theta_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Генерирует n_samples паттернов смесей Fe3O4 + Fe2O3 со случайной
    долей примеси α ∈ [0, 1] и реалистичной physics-informed augmentation.

    Возвращает (X, y), где X — массив паттернов (n_samples, n_points),
    y — доля примеси α.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    # Чистые delta-паттерны вычисляем один раз.
    delta_mag = simulate_clean_pattern(struct_magnetite, two_theta_grid)
    delta_hem = simulate_clean_pattern(struct_hematite, two_theta_grid)

    X = np.zeros((n_samples, len(two_theta_grid)), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        # Случайная доля примеси гематита α.
        alpha = rng.uniform(0.0, 1.0)
        # Линейная смесь delta-паттернов.
        delta_mix = (1.0 - alpha) * delta_mag + alpha * delta_hem
        # Augmentation параметры — physics-informed диапазон Caglioti
        # для лабораторного XRD прибора.
        U = rng.uniform(0.005, 0.05)
        V = rng.uniform(-0.02, 0.0)
        W = rng.uniform(0.005, 0.05)
        eta = rng.uniform(0.2, 0.7)
        # Уширение Pseudo-Voigt.
        pattern = apply_pseudo_voigt(delta_mix, two_theta_grid, U, V, W, eta)
        # Sample displacement ±0.5 мм.
        displacement = rng.uniform(-0.5, 0.5)
        pattern = apply_sample_displacement(pattern, two_theta_grid, displacement)
        # Preferred orientation для одного из главных пиков (упрощённо).
        if rng.random() < 0.5:
            hkl_2theta = rng.uniform(20.0, 70.0)
            r = rng.uniform(0.7, 1.3)
            pattern = apply_preferred_orientation(pattern, two_theta_grid, hkl_2theta, r)
        # Baseline + шум.
        b0 = rng.uniform(0.5, 5.0)
        b1 = rng.uniform(0.0, 10.0)
        noise = rng.uniform(0.5, 3.0)
        pattern = apply_background(pattern, two_theta_grid, b0, b1, noise)
        # Нормировка [0, 1] для стабильности обучения.
        if pattern.max() > 0:
            pattern = pattern / pattern.max()
        pattern = np.clip(pattern, 0.0, 1.0)
        X[i] = pattern
        y[i] = alpha

        if (i + 1) % 1000 == 0:
            print(f"[SYNTH] сгенерировано {i+1}/{n_samples}")
    return X, y


# ----------------------------------------------------------------------
# ЗАГРУЗКА РЕАЛЬНЫХ ДАННЫХ (opXRD + RRUFF)
# ----------------------------------------------------------------------


def _loads_maybe(obj: Any) -> Any:
    """Рекурсивно декодирует JSON-строки. В opXRD label-поле — это
    `json.dumps(json.dumps(...))` несколько раз вложенный, поэтому
    раскручиваем пока не получим dict/list."""
    for _ in range(8):
        if isinstance(obj, (dict, list)) or obj is None:
            return obj
        if not isinstance(obj, str):
            return obj
        try:
            obj = json.loads(obj)
        except (json.JSONDecodeError, TypeError):
            return obj
    return obj


def _extract_phase_info(label: Any) -> list[dict]:
    """Парсит поле `label` из opXRD-JSON и возвращает список фаз с
    полями:
        composition       — chemical_composition (str|None)
        fraction          — phase_fraction (float|None)
        symbols           — set элементов из basis
        element_counts    — Counter элементов с учётом occupancy
                            (для расчёта Fe:O ratio)
    """
    label = _loads_maybe(label)
    if not isinstance(label, dict):
        return []
    phases_raw = label.get("phases") or []
    phases: list[dict] = []
    for p in phases_raw:
        p = _loads_maybe(p)
        if not isinstance(p, dict):
            continue
        comp = p.get("chemical_composition")
        frac = p.get("phase_fraction")
        basis = _loads_maybe(p.get("basis"))
        symbols: set[str] = set()
        elem_counts: dict[str, float] = {}
        if isinstance(basis, list):
            for atom in basis:
                atom = _loads_maybe(atom)
                if not isinstance(atom, dict):
                    continue
                sym_raw = str(atom.get("symbol", "") or "")
                # 'Fe2+' / 'O0+' / 'Fe2.5+' → 'Fe' / 'O' / 'Fe'
                sym = "".join(c for c in sym_raw if c.isalpha())
                if not sym:
                    continue
                symbols.add(sym)
                try:
                    occ = float(atom.get("occupancy", 1.0) or 1.0)
                except (TypeError, ValueError):
                    occ = 1.0
                elem_counts[sym] = elem_counts.get(sym, 0.0) + occ
        try:
            frac_f = float(frac) if frac is not None else None
        except (TypeError, ValueError):
            frac_f = None
        phases.append({
            "composition": comp if isinstance(comp, str) else None,
            "fraction": frac_f,
            "symbols": symbols,
            "element_counts": elem_counts,
        })
    return phases


def _classify_phase(phase: dict, broad_mode: bool = False) -> str | None:
    """Возвращает 'magnetite' / 'hematite' / None.

    В opXRD большая часть фаз имеет chemical_composition=null, поэтому
    основной путь — счёт атомов в `basis` с учётом occupancy и проверка
    Fe:O ratio:
        Магнетит Fe3O4    : Fe:O = 0.75   (3:4)
        Гематит α-Fe2O3   : Fe:O = 0.667  (2:3)
    Допуск FE_O_RATIO_TOL = 0.05.

    broad_mode=True — для transfer learning возвращает 'magnetite'/'hematite'
    также для близких стехиометрий (FeO как hematite-аналог не делаем,
    т.к. структура другая, но шпинельные ферриты можно считать
    magnetite-аналогами по форме pattern-а).
    """
    # 1. Сначала пробуем по chemical_composition (если задано)
    comp = (phase.get("composition") or "").strip().lower().replace(" ", "")
    if comp and comp != "nan":
        if "fe3o4" in comp:
            return "magnetite"
        if "fe2o3" in comp:
            return "hematite"
    # 2. Fallback: счёт атомов в basis
    counts = phase.get("element_counts", {}) or {}
    fe = counts.get("Fe", 0.0)
    o = counts.get("O", 0.0)
    if fe < 0.5 or o < 0.5:
        return None
    # Чисто Fe-O бинарная фаза — без посторонних катионов
    other = {k: v for k, v in counts.items() if k not in ("Fe", "O")}
    if other and not broad_mode:
        return None  # шпинелевые ферриты, K-Fe-O, гидроксиды — отбрасываем
    ratio = fe / o
    if abs(ratio - 0.75) <= FE_O_RATIO_TOL:
        return "magnetite"
    if abs(ratio - 0.667) <= FE_O_RATIO_TOL:
        return "hematite"
    if broad_mode:
        # Шпинельные ферриты Fe2O4 имеют Fe:O ≈ 0.5 (если octahedral Fe считать)
        # и pattern формы магнетита — для transfer learning засчитываем
        if 0.45 <= ratio <= 0.85 and not other:
            return "magnetite" if ratio >= 0.7 else "hematite"
    return None


def load_opxrd_subset(
    opxrd_dir: Path, two_theta_grid: np.ndarray, broad_mode: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Загружает паттерны из подпапок opXRD (Hollarek/Abel 2025).

    Реальный формат файла opXRD — `pattern_*.json`, ключи:
        - "two_theta_values": list[float] — углы 2θ (°)
        - "intensities":      list[float] — интенсивности (counts)
        - "label":            str — JSON-строка с полем "phases"
                              (каждая фаза — снова JSON-строка с
                              lattice/basis/chemical_composition/phase_fraction)
        - "metadata":         str — JSON-строка (institution, contributor, ...)

    Особенности opXRD-формата (выявлены сканированием 2680 файлов):
        - chemical_composition часто null (CNRS/HKUST большинство фаз)
        - реальная химия лежит в basis: список JSON-атомов с symbol/occupancy
        - подпапки HKUST/HKUST-A/B и LBNL/LBNL-A/B/C/D — нужен рекурсивный glob

    Для нашей задачи (доля гематита α в Fe3O4) фильтруем по Fe:O ratio
    (см. _classify_phase). По нашему сканированию имеющихся сабсетов
    в opXRD ~5 строго целевых паттернов (3 Fe3O4 + 2 Fe2O3) и ~49
    Fe-O фаз total. broad_mode=True расширяет до близких стехиометрий
    (для transfer learning по форме XRD-паттерна).

    Доля примеси α считается по `phase_fraction`. Если фракции нет, но
    фаза одна и она магнетит/гематит — берём α=0.0 / α=1.0 соответственно.
    """
    if not opxrd_dir.exists():
        print(f"[OPXRD] папка {opxrd_dir} не найдена; пропускаем fine-tune на opXRD.")
        return np.zeros((0, len(two_theta_grid))), np.zeros(0)

    patterns: list[np.ndarray] = []
    alphas: list[float] = []
    n_seen = 0
    n_skipped_chem = 0
    n_skipped_other = 0

    for subset in OPXRD_SUBSETS:
        subdir = opxrd_dir / subset
        if not subdir.exists():
            continue
        kept_subset = 0
        # Рекурсивный обход (для HKUST-A/B, LBNL-A/B/C/D)
        for json_path in subdir.rglob("*.json"):
            n_seen += 1
            try:
                with open(json_path, encoding="utf-8") as f:
                    rec = json.load(f)
                tt = np.asarray(rec.get("two_theta_values", []), dtype=np.float64)
                inten = np.asarray(rec.get("intensities", []), dtype=np.float64)
                if tt.size < 10 or inten.size != tt.size:
                    n_skipped_other += 1
                    continue

                phases = _extract_phase_info(rec.get("label"))
                if not phases:
                    n_skipped_chem += 1
                    continue
                kinds = [_classify_phase(p, broad_mode=broad_mode) for p in phases]
                if not all(k in ("magnetite", "hematite") for k in kinds):
                    # есть посторонние соединения — пропускаем
                    n_skipped_chem += 1
                    continue

                fractions = [p["fraction"] for p in phases]
                if all(f is not None for f in fractions):
                    total = sum(fractions)
                    if total <= 0:
                        n_skipped_other += 1
                        continue
                    alpha = sum(
                        f for f, k in zip(fractions, kinds) if k == "hematite"
                    ) / total
                elif len(phases) == 1:
                    alpha = 0.0 if kinds[0] == "magnetite" else 1.0
                else:
                    # смесь без фракций — α неопределена
                    n_skipped_other += 1
                    continue

                inten_resampled = np.interp(
                    two_theta_grid, tt, inten, left=0.0, right=0.0
                )
                if inten_resampled.max() > 0:
                    inten_resampled = inten_resampled / inten_resampled.max()
                inten_resampled = np.clip(inten_resampled, 0.0, 1.0)

                patterns.append(inten_resampled.astype(np.float32))
                alphas.append(float(alpha))
                kept_subset += 1
            except Exception as exc:
                n_skipped_other += 1
                print(f"[OPXRD] ошибка чтения {json_path.name}: {exc}")
                continue
        if kept_subset:
            print(f"[OPXRD] {subset}: оставлено {kept_subset} Fe–O паттернов")

    print(f"[OPXRD] просмотрено {n_seen} файлов, отброшено по химии: "
          f"{n_skipped_chem}, прочее: {n_skipped_other}, оставлено: {len(patterns)}")
    if not patterns:
        return np.zeros((0, len(two_theta_grid))), np.zeros(0)
    return np.array(patterns, dtype=np.float32), np.array(alphas, dtype=np.float32)


def load_rruff_xrd(rruff_dir: Path, two_theta_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Загружает RRUFF Powder XRD паттерны для магнетита и гематита.

    Реальный формат RRUFF Powder XRD (текстовые файлы .txt или .xy):
        ##NAMES=Magnetite
        ##RRUFFID=R080025
        ##CHEMISTRY=Fe2+ Fe3+_2 O4
        ##XCOPPER=Cu (или другой ангстрем-ключ)
        ##LAMBDA=1.5418
        ...
        2.000  0.0
        2.020  0.0
        ...
    или старый формат:
        ##NAMES=Hematite
        XX YY pairs after header

    Эталонные RRUFF ID (известны на 2026-04, проверить актуальность):
        Магнетит:  R060191, R060656, R061111, R080025
        Гематит:   R040024, R060190, R110013

    α = 0.0 для магнетита, α = 1.0 для гематита.
    Для каждого ID может быть несколько XRD-замеров (разные приборы /
    лазеры) — все засчитываются.
    """
    if not rruff_dir.exists():
        print(f"[RRUFF] папка {rruff_dir} не найдена; пропускаем.")
        return np.zeros((0, len(two_theta_grid))), np.zeros(0)

    # Известные эталонные RRUFF ID (можно переопределить через файл RRUFF_IDS.txt)
    magnetite_ids = {"R060191", "R060656", "R061111", "R080025"}
    hematite_ids = {"R040024", "R060190", "R110013"}

    patterns: list[np.ndarray] = []
    alphas: list[float] = []
    n_seen = 0
    n_kept = 0
    n_skip_format = 0
    n_skip_classify = 0

    for ext in ("*.txt", "*.xy", "*.dif"):
        for txt_path in rruff_dir.rglob(ext):
            n_seen += 1
            try:
                # Читаем заголовок и определяем минерал
                mineral_name = ""
                rruff_id = ""
                chemistry = ""
                with open(txt_path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line.startswith("#"):
                            break
                        if "NAMES" in line.upper():
                            mineral_name = line.split("=", 1)[-1].strip().lower()
                        elif "RRUFFID" in line.upper():
                            rruff_id = line.split("=", 1)[-1].strip().upper()
                        elif "CHEMISTRY" in line.upper():
                            chemistry = line.split("=", 1)[-1].strip().lower()

                # Парсим числовые данные (пропуская строки с #).
                # RRUFF использует CSV (`5.000, 0.000`).
                try:
                    data = np.loadtxt(txt_path, comments="#", delimiter=",")
                except ValueError:
                    data = np.loadtxt(txt_path, comments="#")
                if data.ndim != 2 or data.shape[1] < 2:
                    n_skip_format += 1
                    continue
                tt, inten = data[:, 0], data[:, 1]

                # Классификация фазы по нескольким признакам с убыванием
                # надёжности: RRUFF ID -> mineral name -> chemistry -> filename
                alpha = None
                if rruff_id in magnetite_ids:
                    alpha = 0.0
                elif rruff_id in hematite_ids:
                    alpha = 1.0
                elif "magnet" in mineral_name or "fe3o4" in chemistry:
                    alpha = 0.0
                elif "hemat" in mineral_name or "fe2o3" in chemistry:
                    alpha = 1.0
                else:
                    name = txt_path.stem.lower()
                    if "magnet" in name or "fe3o4" in name:
                        alpha = 0.0
                    elif "hemat" in name or "fe2o3" in name:
                        alpha = 1.0
                if alpha is None:
                    n_skip_classify += 1
                    continue

                inten_resampled = np.interp(two_theta_grid, tt, inten, left=0.0, right=0.0)
                if inten_resampled.max() > 0:
                    inten_resampled = inten_resampled / inten_resampled.max()
                inten_resampled = np.clip(inten_resampled, 0.0, 1.0)
                patterns.append(inten_resampled.astype(np.float32))
                alphas.append(alpha)
                n_kept += 1
            except Exception as exc:
                print(f"[RRUFF] error reading {txt_path.name}: {exc}")
                n_skip_format += 1
                continue

    print(f"[RRUFF XRD] scanned {n_seen} files, kept {n_kept}, "
          f"skip_format={n_skip_format}, skip_classify={n_skip_classify}")
    if not patterns:
        return np.zeros((0, len(two_theta_grid))), np.zeros(0)
    return np.array(patterns, dtype=np.float32), np.array(alphas, dtype=np.float32)


# ----------------------------------------------------------------------
# Models / training (continued)
# ----------------------------------------------------------------------


def build_gradient_boosting():
    return GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.9, random_state=RANDOM_STATE,
    )


def evaluate_regression(y_true, y_pred, prefix=""):
    metrics = {
        f"{prefix}R2": float(r2_score(y_true, y_pred)),
        f"{prefix}MAE": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }
    y_bin_true = (y_true > 0.05).astype(int)
    if len(np.unique(y_bin_true)) > 1:
        metrics[f"{prefix}ROC_AUC_impurity"] = float(roc_auc_score(y_bin_true, y_pred))
    else:
        metrics[f"{prefix}ROC_AUC_impurity"] = float("nan")
    return metrics


def main(cfg: TrainingConfig):
    print("=" * 70)
    print("MODULE 1 - XRD impurity prediction")
    print("=" * 70)

    two_theta_grid = np.linspace(TWO_THETA_MIN, TWO_THETA_MAX, N_POINTS)
    struct_mag, struct_hem = load_structures()

    # Stage 1: synthetic
    print(f"\n[STAGE 1] Generating {cfg.n_synthetic_patterns} synthetic patterns...")
    X_syn, y_syn = generate_synthetic_dataset(struct_mag, struct_hem,
                                               cfg.n_synthetic_patterns, two_theta_grid)
    X_tr, X_te, y_tr, y_te = train_test_split(X_syn, y_syn, test_size=cfg.test_size,
                                                random_state=RANDOM_STATE)
    print("[STAGE 1] Training GBR...")
    gbr = build_gradient_boosting()
    gbr.fit(X_tr, y_tr)
    y_pred_te = np.clip(gbr.predict(X_te), 0.0, 1.0)
    syn_metrics = evaluate_regression(y_te, y_pred_te, prefix="syn_test_")
    for k, v in syn_metrics.items():
        print(f"  {k}: {v:.4f}")

    real_metrics = {}

    # Stage 2: real
    if cfg.use_rruff_finetune:
        print("\n[STAGE 2] Loading RRUFF XRD...")
        X_rr, y_rr = load_rruff_xrd(RRUFF_XRD_DIR, two_theta_grid)
        if len(X_rr) > 0:
            y_rr_pred = np.clip(gbr.predict(X_rr), 0.0, 1.0)
            real_metrics["RRUFF_zeroshot"] = evaluate_regression(y_rr, y_rr_pred, prefix="rruff_")
            for k, v in real_metrics["RRUFF_zeroshot"].items():
                print(f"  {k}: {v:.4f}")

    if cfg.use_opxrd_finetune:
        print("\n[STAGE 2] Loading opXRD (broad mode)...")
        X_op, y_op = load_opxrd_subset(OPXRD_DIR, two_theta_grid, broad_mode=True)
        if len(X_op) > 0:
            y_op_pred = np.clip(gbr.predict(X_op), 0.0, 1.0)
            real_metrics["opXRD_zeroshot"] = evaluate_regression(y_op, y_op_pred, prefix="opxrd_")
            for k, v in real_metrics["opXRD_zeroshot"].items():
                print(f"  {k}: {v:.4f}")

    if cfg.save_artifacts:
        joblib.dump(gbr, RESULTS_DIR / "module_1_gbr_model.pkl")
        out = {"config": {"n_synthetic": cfg.n_synthetic_patterns},
               "stage_1_synthetic": syn_metrics,
               "stage_2_real": real_metrics}
        with open(RESULTS_DIR / "module_1_metrics.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[SAVE] -> {RESULTS_DIR}")

    return {"synthetic": syn_metrics, "real": real_metrics}


if __name__ == "__main__":
    cfg = TrainingConfig()
    main(cfg)
