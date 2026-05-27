"""
========================================================================
BUILD BULK SAMPLES — авто-сборка корпуса для валидации Главы 2/3.

Не требует ручной digitization PDF. Использует 3 источника:
  1. RRUFF Raman + XRD (открытая база минералов, 8 целевых паттернов)
  2. opXRD Fe-O subset (lab data с DOI, 5 паттернов)
  3. Synthetic XRD через pymatgen (α=0.0/0.1/0.2/0.5/0.9) — benchmark sensitivity

Создаёт SAMPLE/papers/paper_NN_*/ с xrd_spectrum.xy + ground_truth.json
для bulk_passport.py.
========================================================================
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "CODE")
import module_1_xrd_GBR as m1  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RRUFF_RAMAN = PROJECT_ROOT / "DATA" / "RRUFF_spectra"
RRUFF_XRD = PROJECT_ROOT / "DATA" / "RRUFF_XRD"
OPXRD = PROJECT_ROOT / "DATA" / "opXRD"
PAPERS_ROOT = PROJECT_ROOT / "SAMPLE" / "papers"

RANDOM_STATE = 42


# ---------------------------------------------------------------- RRUFF
def first_match(dir_path: Path, pattern: str) -> Path | None:
    matches = list(dir_path.rglob(pattern))
    return matches[0] if matches else None


def add_rruff_sample(idx: int, mineral: str, rruff_id: str, expected_phase: str,
                     notes: str) -> bool:
    """Копирует RRUFF XRD+Raman в новую папку и пишет ground_truth."""
    folder = PAPERS_ROOT / f"paper_{idx:02d}_RRUFF_{mineral.lower()}_{rruff_id}"
    folder.mkdir(parents=True, exist_ok=True)

    xrd_src = first_match(RRUFF_XRD, f"{mineral}__{rruff_id}*Powder*.txt")
    raman_src = first_match(RRUFF_RAMAN, f"{mineral}__{rruff_id}__Raman__532*Processed*.txt")

    if xrd_src is None:
        print(f"  [skip] no XRD for {rruff_id}")
        return False

    shutil.copy(xrd_src, folder / "xrd_spectrum.xy")
    if raman_src is not None:
        shutil.copy(raman_src, folder / "raman_spectrum.txt")

    gt = {
        "paper_id": f"RRUFF_{mineral.lower()}_{rruff_id}",
        "doi": "RRUFF_open_database",
        "expected_phase": expected_phase,
        "expected_size_nm": None,
        "expected_heb_oe": None,
        "expected_heb_class": None,
        "notes": notes,
    }
    (folder / "ground_truth.json").write_text(
        json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


# ---------------------------------------------------------------- opXRD
def add_opxrd_samples(start_idx: int, n_samples: int = 5) -> int:
    """Берёт первые n Fe-O паттернов из opXRD и кладёт в SAMPLE."""
    grid = np.linspace(m1.TWO_THETA_MIN, m1.TWO_THETA_MAX, m1.N_POINTS)
    # strict_mode (broad_mode=False): только чистые Fe3O4/Fe2O3 стехиометрии
    # (без шпинельных ферритов как магнетит-аналогов).
    X_op, y_op = m1.load_opxrd_subset(OPXRD, grid, broad_mode=False)
    if len(X_op) == 0:
        print("  [opXRD] нет данных")
        return start_idx
    n = min(n_samples, len(X_op))
    for i in range(n):
        idx = start_idx + i
        alpha = float(y_op[i])
        # alpha — доля Fe2O3 примеси: 0.0=чистый Fe3O4, 1.0=чистый Fe2O3
        if alpha < 0.20:
            phase = "Fe3O4"
        elif alpha > 0.80:
            phase = "Fe2O3"
        else:
            phase = "mixed"
        folder = PAPERS_ROOT / f"paper_{idx:02d}_opXRD_FeO_{i+1}"
        folder.mkdir(parents=True, exist_ok=True)
        # Записываем XRD в формате 2-колоночного XY
        arr = np.column_stack([grid, X_op[i]])
        np.savetxt(folder / "xrd_spectrum.xy", arr, fmt="%.4f", delimiter=" ")
        gt = {
            "paper_id": f"opXRD_FeO_pattern_{i+1}",
            "doi": "10.5281/zenodo.15298026",
            "expected_phase": phase,
            "expected_alpha_impurity": alpha,
            "expected_size_nm": None,
            "notes": (
                f"opXRD (Hollarek/Abel 2025) Fe-O pattern #{i+1}. "
                f"Phase fraction α={alpha:.2f} (доля Fe2O3 примеси). "
                "Реальный экспериментальный pXRD из 9 lab-консорциума."
            ),
        }
        (folder / "ground_truth.json").write_text(
            json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    return start_idx + n


# ---------------------------------------------------------------- synthetic
def add_synthetic_samples(start_idx: int) -> int:
    """Генерирует synthetic XRD через physics-informed augmentation
    для α∈{0.0, 0.1, 0.2, 0.5, 0.9} — benchmark sensitivity."""
    grid = np.linspace(m1.TWO_THETA_MIN, m1.TWO_THETA_MAX, m1.N_POINTS)
    try:
        s_mag, s_hem = m1.load_structures()
    except FileNotFoundError as e:
        print(f"  [synthetic] нет CIF: {e}")
        return start_idx

    delta_mag = m1.simulate_clean_pattern(s_mag, grid)
    delta_hem = m1.simulate_clean_pattern(s_hem, grid)
    rng = np.random.default_rng(RANDOM_STATE)

    alphas = [0.0, 0.1, 0.2, 0.5, 0.9]
    idx = start_idx
    for alpha in alphas:
        # Делаем 1 паттерн на каждое α (бенчмарк)
        delta_mix = (1.0 - alpha) * delta_mag + alpha * delta_hem
        U = 0.02; V = -0.01; W = 0.02; eta = 0.5
        pattern = m1.apply_pseudo_voigt(delta_mix, grid, U, V, W, eta)
        pattern = m1.apply_background(pattern, grid, b0=2.0, b1=5.0, noise_level=1.5)
        if pattern.max() > 0:
            pattern = pattern / pattern.max()
        pattern = np.clip(pattern, 0.0, 1.0)

        # Пороги соответствуют M1 thresholds: α<0.20 → Fe3O4, α>0.80 → Fe2O3
        if alpha < 0.20:
            phase = "Fe3O4"
        elif alpha > 0.80:
            phase = "Fe2O3"
        else:
            # α∈[0.20, 0.80] — mixed; модель должна выдать FAIL/mixed
            phase = "mixed"

        folder = PAPERS_ROOT / f"paper_{idx:02d}_synthetic_alpha_{int(alpha*100):03d}"
        folder.mkdir(parents=True, exist_ok=True)
        arr = np.column_stack([grid, pattern])
        np.savetxt(folder / "xrd_spectrum.xy", arr, fmt="%.4f", delimiter=" ")
        gt = {
            "paper_id": f"synthetic_alpha_{alpha:.2f}",
            "doi": "synthetic_via_pymatgen_CIF",
            "expected_phase": phase,
            "expected_alpha_impurity": alpha,
            "expected_size_nm": None,
            "notes": (
                f"Synthetic XRD сгенерирован из CIF магнетита (COD 1010369) и "
                f"гематита (COD 9002311) через pymatgen.XRDCalculator с долей "
                f"гематитовой примеси α={alpha:.2f}. Physics-informed augmentation: "
                f"Caglioti PV broadening + Gaussian baseline + Poisson noise. "
                "BENCHMARK: используется для оценки чувствительности M1 к примеси."
            ),
        }
        (folder / "ground_truth.json").write_text(
            json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
        idx += 1
    return idx


# ---------------------------------------------------------------- main
def main():
    print("=" * 70)
    print("BUILD BULK SAMPLES — авто-сборка корпуса валидации")
    print("=" * 70)

    PAPERS_ROOT.mkdir(parents=True, exist_ok=True)

    # Сохраним 2 уже существующие digitized Bhakar папки + оставим Jackson/Bhakar pH9 пустыми
    # (т.е. удалим только то что мы пересоздадим)
    existing = sorted(PAPERS_ROOT.iterdir()) if PAPERS_ROOT.exists() else []
    print(f"\n[INFO] существующие папки: {len(existing)}")

    # Чистим старые RRUFF/opXRD/synthetic (если они уже были)
    for d in existing:
        if d.is_dir() and (
            "RRUFF" in d.name or "opXRD" in d.name or "synthetic" in d.name
        ):
            shutil.rmtree(d)
            print(f"  [clean] {d.name}")

    # --- RRUFF (4 magnetite + 3 hematite) ---------------------------------
    idx = 10  # начинаем с 10, чтобы paper_01..paper_04 (Bhakar/Jackson) не конфликтовали
    rruff_targets = [
        ("Magnetite", "R060191", "Fe3O4", "Magnetite #1 (532 nm Raman + Powder XRD)"),
        ("Magnetite", "R060656", "Fe3O4", "Magnetite #2 — альтернативный эталон"),
        ("Magnetite", "R061111", "Fe3O4", "Magnetite #3 — проверка стабильности на 3-м образце"),
        ("Magnetite", "R080025", "Fe3O4", "Magnetite #4 — RRUFF 2008 год"),
        ("Hematite", "R040024", "Fe2O3", "Hematite #1 — STRESS-TEST, должен дать FAIL"),
        ("Hematite", "R060190", "Fe2O3", "Hematite #2 — STRESS-TEST альтернатива"),
        ("Hematite", "R110013", "Fe2O3", "Hematite #3 — STRESS-TEST 3-й образец"),
    ]
    print("\n[RRUFF]")
    for mineral, rruff_id, phase, note in rruff_targets:
        added = add_rruff_sample(idx, mineral, rruff_id, phase, note)
        if added:
            print(f"  paper_{idx:02d}: {mineral} {rruff_id} ({phase})")
            idx += 1

    # --- opXRD (5) --------------------------------------------------------
    print("\n[opXRD]")
    new_idx = add_opxrd_samples(idx, n_samples=5)
    print(f"  добавлено {new_idx - idx} паттернов")
    idx = new_idx

    # --- Synthetic (5 α-значений) ----------------------------------------
    print("\n[synthetic]")
    new_idx = add_synthetic_samples(idx)
    print(f"  добавлено {new_idx - idx} паттернов")
    idx = new_idx

    # Сводка
    final = sorted(PAPERS_ROOT.iterdir())
    print(f"\n[ИТОГО] {len(final)} папок в SAMPLE/papers/")
    for d in final:
        files = [f.name for f in d.iterdir()]
        has_xrd = "xrd_spectrum.xy" in files
        has_gt = "ground_truth.json" in files
        print(f"  {d.name}: xrd={has_xrd} gt={has_gt}")


if __name__ == "__main__":
    main()
