# TODO Сулейману — digitization 3 XRD-графиков

## Что готово автоматически (моя часть)

| # | Папка | synthesis_params | ground_truth | XRD | Raman | VSM | СТАТУС |
|---|---|---|---|---|---|---|---|
| 1 | `paper_01_Bhakar2025_pH11` | ✅ | ✅ | ⚠ **ТЫ** | — | — | half-ready |
| 2 | `paper_02_Bhakar2025_pH8` | ✅ | ✅ | ⚠ **ТЫ** | — | — | half-ready |
| 3 | `paper_03_Bhakar2025_pH9` | ✅ | ✅ | ⚠ **ТЫ** | — | — | half-ready |
| 4 | `paper_04_Jackson2025_hematite` | ✅ | ✅ | ⚠ **ТЫ** | — | — | half-ready |
| 5 | `paper_05_RRUFF_magnetite_R060191` | — | ✅ | ✅ | ✅ | — | **READY** ✅ |
| 6 | `paper_06_RRUFF_hematite_R040024` | — | ✅ | ✅ | ✅ | — | **READY** ✅ |
| 7 | `paper_07_RRUFF_magnetite_R060656` | — | ✅ | ✅ | ✅ | — | **READY** ✅ |

3 из 7 образцов УЖЕ ГОТОВЫ к bulk-валидации (RRUFF, файлы скопированы).

## Что нужно сделать тебе — digitization 4 XRD-графиков

### Инструкция (1 раз прочитай)

1. Открой https://automeris.io/WebPlotDigitizer/
2. **File → Load Image** → перетащи PNG-скрин XRD-графика
3. **2D (X-Y) Plot** → Align Axes
4. Калибровка осей (клик 4 точки):
   - X1 = начало X-оси (обычно `2θ = 10°` или `20°`)
   - X2 = конец X-оси (обычно `80°` или `90°`)
   - Y1 = `0` (низ Y-оси)
   - Y2 = верх Y-оси (обычно `100` или `1000` зависит от шкалы)
5. **Automatic Extraction** (зелёная кнопка):
   - Box mode → нарисуй прямоугольник вокруг кривой
   - Color → клик на цвет линии (чёрный)
   - **Run** → точки появятся
6. **View Data → Download CSV** → переименуй в `xrd_spectrum.xy` и положи в нужную папку

### Конкретные задания

#### Задание 1: `paper_01_Bhakar2025_pH11`

- **PDF:** `рисунки вставки и другие нужные доки/s12668-025-02130-y.pdf`
- **Figure:** XRD-дифрактограмма pH=11 образца (поищи Fig. 2, 3 или 4 — где Rietveld refinement)
- **Что искать:** одна линия на графике 2θ vs Intensity для pH=11 / Sample-D (или как обозначено)
- **Куда сохранить:** `SAMPLE/papers/paper_01_Bhakar2025_pH11/xrd_spectrum.xy`

#### Задание 2: `paper_02_Bhakar2025_pH8`

- **PDF тот же:** `s12668-025-02130-y.pdf`
- **Figure:** XRD-дифрактограмма pH=8 образца (на той же фигуре что и pH=11, нижняя/верхняя линия)
- **Куда:** `SAMPLE/papers/paper_02_Bhakar2025_pH8/xrd_spectrum.xy`

#### Задание 3: `paper_03_Bhakar2025_pH9`

- **PDF тот же**
- **Figure:** XRD pH=9 (средняя линия в серии pH-оптимизации)
- **Куда:** `SAMPLE/papers/paper_03_Bhakar2025_pH9/xrd_spectrum.xy`

#### Задание 4: `paper_04_Jackson2025_hematite`

- **PDF:** `LITERATURE/core_26/RSC_2025.pdf`
- **Figure:** XRD α-Fe₂O₃ (главная фигура, обычно Figure 2 или 3)
- **Куда:** `SAMPLE/papers/paper_04_Jackson2025_hematite/xrd_spectrum.xy`
- **Зачем:** stress-test, модель должна выдать FAIL

### Время

≈ **40 минут** на 4 графика (5-10 мин/график после освоения).

## Когда закончишь

Скажи мне "готово" → я запущу:
```
py -3 CODE/bulk_passport.py
```
→ 7 паспортов + сводная таблица `RESULTS/validation_summary.xlsx` с колонками «correct_phase» / «correct_heb_class». Это **основа Главы 3**.

## Если что-то непонятно

- Не нашёл XRD figure в Bhakar PDF → скажи, дам конкретные номера страниц/figure
- WebPlotDigitizer не работает → есть резерв (PlotDigitizer, GraphClick)
- Хочешь чтобы я открыл PDF и сам сказал точно какие figures → скажи, открою через PyMuPDF и опишу
