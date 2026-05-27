"""
========================================================================
BULK PASSPORT GENERATOR — массовая валидация системы на корпусе образцов
Курсовая работа Fe3O4, ИТМО 2026.

Запускает pipeline_main по каждой папке-образцу в SAMPLE/papers/* и
собирает итоговую сводную таблицу для Главы 3 курсовой.

ИСПОЛЬЗОВАНИЕ:
    py -3 CODE/bulk_passport.py
    py -3 CODE/bulk_passport.py --samples-dir SAMPLE/papers
    py -3 CODE/bulk_passport.py --include paper_01 paper_05

ВЫХОД:
    RESULTS/passport_<paper_id>.{json,txt,png}
    RESULTS/validation_summary.csv  — главная таблица для Главы 2/3
    RESULTS/validation_summary.xlsx — то же в Excel для научрука

СТРУКТУРА ВХОДА:
    SAMPLE/papers/paper_01_LiuCEJ2023/
        ground_truth.json          # обязательно: эталон из статьи
        synthesis_params.json      # для M0
        xrd_spectrum.xy            # для M1 (опц.)
        vsm_params.json            # для M2 (опц.)
        raman_spectrum.txt         # для M3 (опц.)

ground_truth.json формат:
    {
        "paper_id": "Liu2023_CEJ_sample_M01",
        "doi": "10.1016/j.cej.2023.145216",
        "expected_phase": "Fe3O4",        # или "Fe2O3" / "mixed"
        "expected_size_nm": 18.5,         # опц.
        "expected_heb_oe": 245.0,         # опц., из VSM статьи
        "expected_heb_class": "mid",      # опц.: low/mid/high
        "notes": "Synthesized via co-precipitation, pH 11, 80°C"
    }
========================================================================
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_ROOT / "CODE"
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
SAMPLES_ROOT_DEFAULT = PROJECT_ROOT / "SAMPLE" / "papers"


@dataclass
class PaperRow:
    paper_id: str
    doi: str
    expected_phase: str
    expected_size_nm: float | None
    expected_heb_oe: float | None
    expected_heb_class: str | None
    verdict: str
    n_yes: int
    n_modules_avail: int
    m0_pred: str | None
    m0_conf: float | None
    m1_pred: str | None
    m1_alpha: float | None
    m2_class_screening: str | None
    m2_heb_regression_oe: float | None
    m2_consistency: str | None
    m3_pred: str | None
    hard_fails: str
    correct_phase: bool | None
    correct_heb_class: bool | None


def load_ground_truth(paper_dir: Path) -> dict[str, Any] | None:
    gt_path = paper_dir / "ground_truth.json"
    if not gt_path.exists():
        return None
    return json.loads(gt_path.read_text(encoding="utf-8"))


def run_pipeline_one(paper_dir: Path, paper_id: str) -> dict[str, Any] | None:
    """Запускает CODE/pipeline_main.py для одного образца и возвращает паспорт."""
    cmd = [
        sys.executable, "-3" if sys.platform == "win32" else "",
        str(CODE_DIR / "pipeline_main.py"),
        "--sample-dir", str(paper_dir),
        "--sample-id", paper_id,
        "--output-dir", str(RESULTS_DIR),
    ]
    # На windows запускаем через py -3
    if sys.platform == "win32":
        cmd = ["py", "-3", str(CODE_DIR / "pipeline_main.py"),
               "--sample-dir", str(paper_dir),
               "--sample-id", paper_id,
               "--output-dir", str(RESULTS_DIR)]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            cwd=PROJECT_ROOT, timeout=120,
        )
        if result.returncode != 0:
            print(f"  [!] pipeline error code {result.returncode}")
            print(f"      stderr tail: {result.stderr[-300:]}")
            return None
    except subprocess.TimeoutExpired:
        print(f"  [!] pipeline timeout (>120 sec)")
        return None
    passport_json = RESULTS_DIR / f"passport_{paper_id}.json"
    if not passport_json.exists():
        return None
    return json.loads(passport_json.read_text(encoding="utf-8"))


def extract_row(gt: dict[str, Any], passport: dict[str, Any]) -> PaperRow:
    """Извлекает одну строку сводной таблицы из ground truth + passport."""
    paper_id = gt.get("paper_id", "?")
    modules = passport.get("modules", {})
    verdict = passport.get("verdict", {})

    m0 = modules.get("M0", {})
    m1 = modules.get("M1", {})
    m2 = modules.get("M2", {})
    m3 = modules.get("M3", {})

    m1_alpha = (m1.get("raw_metrics") or {}).get("alpha_impurity_Fe2O3")
    m2_class_screen = (m2.get("raw_metrics") or {}).get("screening_class_label")
    m2_heb_reg = (m2.get("raw_metrics") or {}).get("H_eb_oe")
    m2_consistency = (m2.get("raw_metrics") or {}).get("consistency_flag")

    # Корректность фазы — по фактическим предсказаниям модулей,
    # а не только по verdict (verdict=WARN при <2 phase voters не
    # означает что предсказание неправильное; это требование cross-validation).
    correct_phase: bool | None = None
    if gt.get("expected_phase"):
        expected = gt["expected_phase"].lower()
        # Собираем предсказания M0/M1/M3
        votes_correct = []
        for k in ("M0", "M1", "M3"):
            mod = modules.get(k, {})
            if not mod.get("available") or mod.get("error"):
                continue
            pred = (mod.get("prediction") or "").lower()
            if expected == "fe3o4":
                votes_correct.append(("fe3o4" in pred) or ("magnetite" in pred))
            elif expected == "fe2o3":
                votes_correct.append(
                    ("fe2o3" in pred) or ("hematite" in pred)
                    or ("maghemite" in pred)
                )
            elif expected == "mixed":
                # mixed → корректно если модель НЕ говорит чистый Fe3O4
                # (либо "mixed", либо "Fe2O3" — оба означают «не чистый магнетит»)
                votes_correct.append(
                    "mixed" in pred or "fe2o3" in pred or "hematite" in pred
                )
        if votes_correct:
            # Большинство модулей должно быть правым
            correct_phase = sum(votes_correct) > len(votes_correct) / 2

    # Корректность H_eb-категории (если ожидается)
    correct_heb_class: bool | None = None
    if gt.get("expected_heb_class") and m2_class_screen:
        # m2_class_screen в формате "high (≥500)" или "low (<50 Oe)"
        actual_short = m2_class_screen.split(" ")[0]
        correct_heb_class = (gt["expected_heb_class"].lower() == actual_short.lower())

    return PaperRow(
        paper_id=paper_id,
        doi=gt.get("doi", ""),
        expected_phase=gt.get("expected_phase", ""),
        expected_size_nm=gt.get("expected_size_nm"),
        expected_heb_oe=gt.get("expected_heb_oe"),
        expected_heb_class=gt.get("expected_heb_class"),
        verdict=verdict.get("verdict", "?"),
        n_yes=verdict.get("n_yes", 0),
        n_modules_avail=verdict.get("n_modules_available", 0),
        m0_pred=m0.get("prediction"),
        m0_conf=m0.get("confidence"),
        m1_pred=m1.get("prediction"),
        m1_alpha=m1_alpha,
        m2_class_screening=m2_class_screen,
        m2_heb_regression_oe=m2_heb_reg,
        m2_consistency=m2_consistency,
        m3_pred=m3.get("prediction"),
        hard_fails="; ".join(verdict.get("hard_fails", [])),
        correct_phase=correct_phase,
        correct_heb_class=correct_heb_class,
    )


def main():
    parser = argparse.ArgumentParser(description="Bulk passport generator")
    parser.add_argument("--samples-dir", default=str(SAMPLES_ROOT_DEFAULT),
                        help="Корневая папка с подпапками paper_NN/")
    parser.add_argument("--include", nargs="+", default=None,
                        help="Конкретные paper_id для обработки (по имени папки)")
    args = parser.parse_args()

    samples_root = Path(args.samples_dir)
    if not samples_root.exists():
        print(f"[!] Папка не найдена: {samples_root}")
        print(f"    Создай: mkdir -p {samples_root}/paper_01_...")
        sys.exit(1)

    paper_dirs = sorted([d for d in samples_root.iterdir() if d.is_dir()])
    if args.include:
        paper_dirs = [d for d in paper_dirs if d.name in args.include]
    if not paper_dirs:
        print(f"[!] Нет папок-образцов в {samples_root}")
        sys.exit(1)

    print(f"[BULK] обработка {len(paper_dirs)} образцов:")
    rows: list[PaperRow] = []
    for paper_dir in paper_dirs:
        paper_id = paper_dir.name
        print(f"\n→ {paper_id}")
        gt = load_ground_truth(paper_dir)
        if gt is None:
            print(f"  [skip] ground_truth.json отсутствует")
            continue
        passport = run_pipeline_one(paper_dir, paper_id)
        if passport is None:
            print(f"  [skip] pipeline не отработал")
            continue
        row = extract_row(gt, passport)
        rows.append(row)
        print(f"  verdict={row.verdict}  "
              f"correct_phase={row.correct_phase}  "
              f"correct_heb={row.correct_heb_class}")

    if not rows:
        print("\n[!] Ни одного образца не обработано")
        sys.exit(1)

    # Сводная таблица
    df = pd.DataFrame([r.__dict__ for r in rows])
    out_csv = RESULTS_DIR / "validation_summary.csv"
    out_xlsx = RESULTS_DIR / "validation_summary.xlsx"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    try:
        df.to_excel(out_xlsx, index=False)
    except Exception as exc:
        print(f"  [warn] xlsx не сохранён: {exc}")

    # Агрегаты
    print("\n" + "=" * 70)
    print("СВОДНАЯ СТАТИСТИКА")
    print("=" * 70)
    print(f"  Всего образцов:           {len(df)}")
    print(f"  PASS:                     {(df['verdict'] == 'PASS').sum()}")
    print(f"  WARN:                     {(df['verdict'] == 'WARN').sum()}")
    print(f"  FAIL:                     {(df['verdict'] == 'FAIL').sum()}")
    if df["correct_phase"].notna().any():
        acc_phase = df["correct_phase"].mean()
        print(f"  Точность фазового verdict: {acc_phase:.1%}")
    if df["correct_heb_class"].notna().any():
        acc_heb = df["correct_heb_class"].dropna().mean()
        print(f"  Точность H_eb category:    {acc_heb:.1%}")
    print(f"\n[SAVE] {out_csv}")
    print(f"[SAVE] {out_xlsx}")


if __name__ == "__main__":
    main()
