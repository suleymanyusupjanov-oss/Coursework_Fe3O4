"""
========================================================================
PARSE SYNTHESIS PARAMETERS FROM PDF — полу-авто извлечение для M0
Курсовая работа Fe3O4, ИТМО 2026.

Извлекает из PDF статьи параметры синтеза для входа в pipeline_main M0.
Полу-автомат: парсер находит candidate values по regex-паттернам типичным
для chemistry/materials статей; пользователь верифицирует и правит JSON.

ИСПОЛЬЗОВАНИЕ:
    py -3 CODE/parse_synthesis_from_pdf.py LITERATURE/core_26/Liu2023_CEJ.pdf
    py -3 CODE/parse_synthesis_from_pdf.py paper.pdf --out SAMPLE/papers/paper_01/

ВЫХОД:
    SAMPLE/papers/<paper_id>/synthesis_params.json   — для М0 inference
    SAMPLE/papers/<paper_id>/_parse_report.md        — лог парсинга

ПАТТЕРНЫ:
    pH = 11 / pH 11.5 / pH adjusted to 12
    80 °C, 200°C, 80 degrees C, room temperature → 25°C
    24 h, 12 hr, 30 min, 2 days
    0.1 M FeCl3 / 50 mM Fe(NO3)3 / 100 mL water
    precursor name: FeCl3·6H2O, Fe(NO3)3·9H2O, FeSO4·7H2O
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print("[!] pip install pymupdf")
    sys.exit(1)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------- REGEX-паттерны для синтез-параметров ----------

PRECURSOR_PATTERNS = [
    r"\bFe\s?Cl\s?3[\s·•\.x]?6\s?H\s?2\s?O\b",
    r"\bFe\s?Cl\s?2[\s·•\.x]?4\s?H\s?2\s?O\b",
    r"\bFe\s?\(NO\s?3\)\s?3[\s·•\.x]?9\s?H\s?2\s?O\b",
    r"\bFe\s?SO\s?4[\s·•\.x]?7\s?H\s?2\s?O\b",
    r"\bFeCl3\b", r"\bFeCl2\b",
    r"\bFe\(NO3\)3\b", r"\bFeSO4\b",
    r"\bFe\(acac\)3\b",
    r"\bferric chloride\b", r"\bferrous chloride\b",
    r"\biron\(III\)\s+(nitrate|chloride|sulfate)\b",
    r"\biron\(II\)\s+(chloride|sulfate)\b",
]

PH_PATTERN = re.compile(r"\bpH\s*(?:was\s+)?(?:adjusted\s+to\s+|of\s+|=\s*|~\s*)?([0-9]{1,2}(?:\.[0-9]+)?)", re.I)
TEMP_PATTERN = re.compile(r"(?:at\s+|of\s+|temperature\s+(?:of\s+)?)([0-9]{1,3}(?:\.[0-9]+)?)\s*(?:°\s*[CcKk]|degC|degrees\s+[CcKk]?)", re.I)
TIME_HOUR_PATTERN = re.compile(r"\bfor\s+([0-9]{1,3}(?:\.[0-9]+)?)\s*(?:h(?:ours?)?|hr)\b", re.I)
TIME_MIN_PATTERN = re.compile(r"\bfor\s+([0-9]{1,3})\s*min(?:utes?)?\b", re.I)
TIME_DAY_PATTERN = re.compile(r"\bfor\s+([0-9]{1,2})\s*days?\b", re.I)

CONC_MM_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:m\s?M|millim)", re.I)
CONC_M_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*M\b(?!\w)", re.I)
VOLUME_ML_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*m\s?L\b", re.I)

SOLVENT_PATTERNS = {
    "water": r"\b(?:deionized\s+water|DI\s+water|distilled\s+water|H2O|water)\b",
    "ethanol": r"\bethanol\b|\bEtOH\b",
    "methanol": r"\bmethanol\b|\bMeOH\b",
    "ethylene glycol": r"\bethylene\s+glycol\b",
    "oleylamine": r"\boleylamine\b|\bOAm\b",
    "oleic acid": r"\boleic\s+acid\b|\bOA\b",
    "1-octadecene": r"\b1-octadecene\b|\bODE\b",
}

ADD_PATTERNS = {
    "NH4OH": r"\b(?:NH4OH|ammonium\s+hydroxide|ammonia)\b",
    "NaOH": r"\bNaOH\b|\bsodium\s+hydroxide\b",
    "KOH": r"\bKOH\b|\bpotassium\s+hydroxide\b",
    "Na2CO3": r"\bNa2CO3\b|\bsodium\s+carbonate\b",
    "PEG": r"\bPEG\b|\bpolyethylene\s+glycol\b",
    "CTAB": r"\bCTAB\b",
    "PVP": r"\bPVP\b|\bpolyvinylpyrrolidone\b",
}

SIZE_NM_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*[-–±]\s*([0-9]+(?:\.[0-9]+)?)\s*nm|\b([0-9]+(?:\.[0-9]+)?)\s*nm\b", re.I)
PHASE_PATTERNS = {
    "Fe3O4": r"\bFe3O4\b|\bmagnetite\b",
    "α-Fe2O3": r"\b(?:α[-\s]?|alpha[-\s]?)?Fe2O3\b|\bhematite\b",
    "γ-Fe2O3": r"\bmaghemite\b|\bγ[-\s]?Fe2O3\b",
    "Fe3O4@SiO2": r"\bFe3O4\s*@\s*SiO2\b",
}


def extract_methods_section(pdf_path: Path) -> str:
    """Извлекает текст PDF, приоритет на Methods/Experimental section."""
    doc = fitz.open(str(pdf_path))
    full_text = []
    for page in doc:
        full_text.append(page.get_text())
    doc.close()
    text = "\n".join(full_text)
    # Попытка найти Methods/Experimental раздел
    headers = ["Experimental", "Methods", "Materials and Methods",
               "Synthesis", "Preparation", "Materials"]
    for h in headers:
        m = re.search(rf"\n\s*\d?\.?\s*{h}[\s\.:]", text, re.I)
        if m:
            # Берём от заголовка до следующего раздела
            start = m.start()
            # Эвристика: следующий заголовок результатов
            end_match = re.search(r"\n\s*\d?\.?\s*(Results|Discussion|Characterization)",
                                  text[start:], re.I)
            end = start + (end_match.start() if end_match else len(text) - start)
            section = text[start:end]
            if len(section) > 500:
                return section
    return text  # fallback: весь PDF


def find_unique(pattern: re.Pattern | str, text: str, max_results: int = 5) -> list[str]:
    if isinstance(pattern, str):
        pattern = re.compile(pattern, re.I)
    found = pattern.findall(text)
    flat = []
    for f in found:
        flat.append(" ".join(f) if isinstance(f, tuple) else f)
    seen = []
    for x in flat:
        x_norm = x.strip()
        if x_norm and x_norm not in seen:
            seen.append(x_norm)
        if len(seen) >= max_results:
            break
    return seen


def parse_pdf(pdf_path: Path) -> dict:
    """Парсит PDF и возвращает candidate-параметры синтеза."""
    text = extract_methods_section(pdf_path)
    print(f"[parse] extracted section: {len(text)} chars")

    candidates: dict = {}

    # Прекурсоры
    precursors_found = []
    for p in PRECURSOR_PATTERNS:
        if re.search(p, text, re.I):
            m = re.search(p, text, re.I)
            precursors_found.append(m.group(0).strip())
    candidates["precursor_candidates"] = list(set(precursors_found))[:5]

    # pH
    ph_vals = find_unique(PH_PATTERN, text)
    candidates["pH_candidates"] = ph_vals

    # Температура
    temp_vals = find_unique(TEMP_PATTERN, text)
    candidates["temperature_C_candidates"] = temp_vals

    # Время (часы, минуты, дни → конвертируем в часы)
    times_hours = []
    for m in TIME_HOUR_PATTERN.findall(text):
        times_hours.append(float(m))
    for m in TIME_MIN_PATTERN.findall(text):
        times_hours.append(round(float(m) / 60.0, 2))
    for m in TIME_DAY_PATTERN.findall(text):
        times_hours.append(float(m) * 24.0)
    candidates["time_hours_candidates"] = sorted(set(times_hours))[:5]

    # Концентрации
    candidates["concentration_mM_candidates"] = find_unique(CONC_MM_PATTERN, text)
    candidates["concentration_M_candidates"] = find_unique(CONC_M_PATTERN, text)
    candidates["volume_mL_candidates"] = find_unique(VOLUME_ML_PATTERN, text)

    # Растворители
    solvents = []
    for name, p in SOLVENT_PATTERNS.items():
        if re.search(p, text, re.I):
            solvents.append(name)
    candidates["solvent_candidates"] = solvents

    # Добавки
    adds = []
    for name, p in ADD_PATTERNS.items():
        if re.search(p, text, re.I):
            adds.append(name)
    candidates["additives_candidates"] = adds

    # Размер
    sizes = []
    for m in SIZE_NM_PATTERN.finditer(text):
        if m.group(1) and m.group(2):
            sizes.append(f"{m.group(1)}-{m.group(2)} nm")
        elif m.group(3):
            sizes.append(f"{m.group(3)} nm")
    candidates["size_nm_candidates"] = list(set(sizes))[:8]

    # Фазы
    phases = []
    for name, p in PHASE_PATTERNS.items():
        if re.search(p, text, re.I):
            phases.append(name)
    candidates["expected_phase_candidates"] = phases

    return candidates, text


def build_synthesis_params_template(candidates: dict, paper_id: str) -> dict:
    """Формирует шаблон synthesis_params.json с заполненными первыми кандидатами.

    ПОЛЬЗОВАТЕЛЬ ДОЛЖЕН ВРУЧНУЮ ВЕРИФИЦИРОВАТЬ И ИСПРАВИТЬ.
    """
    pick = lambda lst, default=None: (lst[0] if lst else default)

    template = {
        "_paper_id": paper_id,
        "_source": "auto-parsed from PDF, MANUALLY VERIFY before pipeline run",
        "precursor": pick(candidates.get("precursor_candidates"), "FeCl3·6H2O"),
        "[precursor]": pick(candidates.get("concentration_mM_candidates"),
                            "100 mM") + (" mM" if not str(pick(candidates.get("concentration_mM_candidates"), "")).endswith("mM") else ""),
        "Add.1": pick(candidates.get("additives_candidates"), "NaOH"),
        "[Add.1]": "1 M",
        "Add.2": None,
        "[Add.2]": None,
        "Add.3": None,
        "[Add.3]": None,
        "pH": float(pick(candidates.get("pH_candidates"), "10") or 10.0),
        "Temp.1(oC)": float(pick(candidates.get("temperature_C_candidates"), "80") or 80.0),
        "Time.1": float(pick(candidates.get("time_hours_candidates"), 1.0) or 1.0),
        "Temp.2(oC)": None,
        "Time.2": None,
        "Temp.3(oC)": None,
        "Time.3": None,
        "Solvent 1": pick(candidates.get("solvent_candidates"), "water"),
        "Solvent 2": None,
        "Solvent 3": None,
        "volume1 (mL)": float(pick(candidates.get("volume_mL_candidates"), "50") or 50.0),
        "volume2": None,
        "volume3": None,
    }
    return template


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Путь к PDF статьи")
    parser.add_argument("--out", help="Папка для записи synthesis_params.json", default=None)
    parser.add_argument("--paper-id", help="ID для шаблона (по умолчанию имя файла)",
                        default=None)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"[!] PDF не найден: {pdf_path}")
        sys.exit(1)

    paper_id = args.paper_id or pdf_path.stem

    out_dir = Path(args.out) if args.out else PROJECT_ROOT / "SAMPLE" / "papers" / paper_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[parse] PDF: {pdf_path.name}")
    candidates, raw_text = parse_pdf(pdf_path)

    # Сохраняем шаблон synthesis_params.json
    template = build_synthesis_params_template(candidates, paper_id)
    out_json = out_dir / "synthesis_params.json"
    out_json.write_text(json.dumps(template, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    # Отчёт парсинга
    report_lines = [
        f"# Parse Report — {paper_id}",
        f"Source: `{pdf_path.name}`",
        "",
        "## Найденные кандидаты (нужна ручная верификация)",
        "",
    ]
    for k, v in candidates.items():
        report_lines.append(f"### {k}")
        if v:
            for item in v:
                report_lines.append(f"  - `{item}`")
        else:
            report_lines.append("  *(не найдено)*")
        report_lines.append("")
    report_lines.append("## Что делать дальше")
    report_lines += [
        "1. Открой `synthesis_params.json` в этой папке.",
        "2. Сверь поля с PDF (особенно precursor, pH, Temp.1, Time.1, Solvent 1).",
        "3. Заполни недостающие концентрации с правильными единицами.",
        "4. Сохрани.",
        "5. Если есть XRD figure — digitize в `xrd_spectrum.xy`.",
        "6. Если есть Раман — `raman_spectrum.txt`.",
        "7. Создай `ground_truth.json` с expected_phase и size_nm из текста.",
        "8. Запусти: `py -3 CODE/bulk_passport.py`",
    ]
    (out_dir / "_parse_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(f"[save] {out_json}")
    print(f"[save] {out_dir / '_parse_report.md'}")
    print(f"\n  ⚠ Открой {out_json} и сверь с PDF. Авто-парсинг — это ТОЛЬКО первый прогон.")


if __name__ == "__main__":
    main()
