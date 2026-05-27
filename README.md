# Coursework Fe₃O₄ — многомодульная система ИИ-верификации фазы наночастиц магнетита

Репозиторий содержит **исходный код, обученные модели и валидационные данные** многомодульной системы проверки фазового состава наночастиц магнетита Fe₃O₄ на базе четырёх независимых ML-классификаторов и агрегатора по правилу большинства.

**Автор:** Юсупжанов Сулейман (ИТМО, НОЦ инфохимии, 2026).

---

## Архитектура

| Модуль | Метод | Источник данных | Назначение |
|---|---|---|---|
| **М0** | Random Forest / Logistic Regression | PNNL DataHub 33553 (Liu et al. 2023) | Классификация фазы по параметрам синтеза |
| **М1** | Gradient Boosting Regressor | Синтетика на CIF COD 1010369 / 9002311 + RRUFF / opXRD | Количественный фазовый анализ XRD |
| **М2** | XGBoost + Optuna + Stacking | ai-chem/MagnetExchangeBias | Классификация поля обменного смещения H_EB |
| **М3** | 1D CNN + rule-based детектор ожога + автоэнкодер | RRUFF Raman + Voigt-генератор | Раман-классификатор с защитой от лазерного ожога |

Агрегатор по правилу большинства выдаёт PASS / WARN / FAIL и формирует цифровой паспорт с SHA-256 audit trail.

---

## Структура репозитория

```
.
├── CODE/                                # исходный код моделей
│   ├── pipeline_main.py                 # сквозной конвейер инференса
│   ├── module_0_synthesis_RF.py         # Модуль 0 (синтез → фаза)
│   ├── module_1_xrd_GBR.py              # Модуль 1 (XRD → α-Fe₂O₃ %)
│   ├── module_2_vsm_xgboost.py          # Модуль 2 (XGBoost базовый)
│   ├── module_2_boost_stacking.py       # Модуль 2 (стэкинг-ансамбль)
│   ├── module_2_vsm_classifier.py       # Модуль 2 (классификатор H_EB)
│   ├── module_3_raman_1DCNN.py          # Модуль 3 (Раман CNN)
│   ├── auto_digitize_xrd.py
│   ├── build_bulk_samples.py
│   ├── bulk_passport.py
│   ├── parse_synthesis_from_pdf.py
│   └── replot_glava2_fig.py
│
├── RESULTS/                             # обученные модели + метрики
│   ├── module_0_rf_model.pkl
│   ├── module_0_metrics.json
│   ├── module_1_gbr_model.pkl
│   ├── module_1_metrics.json
│   ├── module_2_xgb_model_FULL_optuna.pkl
│   ├── module_2_stacking_v3.pkl
│   ├── module_2_classifier_metrics.json
│   ├── module_3_cnn_model.pt
│   ├── module_3_metrics.json
│   ├── passport_DEMO_Fe3O4_R060191.json
│   └── validation_summary.csv
│
├── SAMPLE/                              # демо-образцы для запуска
│   ├── demo/
│   ├── papers/
│   └── stress_*/
│
├── Bias_data.csv                        # сырые данные M2
├── final_data_exchange_bias.csv         # обучающая выборка M2 (979 строк)
├── second_bias.csv
├── validation_dataset.csv               # независимая валидация M2 (51 образец)
│
├── run_m3.py
└── README.md
```

---

## Ключевые метрики

| Модуль | Метрика | Значение |
|---|---|---|
| **М0** | macro-F1 (GroupKFold по статье-источнику) | **0,768 ± 0,158** (Logistic Regression) |
| **М1** | R² синтетика / ROC-AUC RRUFF | **0,983 / 1,000** |
| **М2** | macro-F1 (group-CV по составу) | **0,569 ± 0,063** (XGBoost + Optuna) |
| **М3** | macro-F1 (отложенная выборка) | **0,954** (1D CNN) |
| **Агрегатор** | Точность фазы на 13 образцах | **10/13 = 76,9 %** (CI Уилсона [49,2; 91,9]) |

`random_state = 42` зафиксирован. Суммарный объём всех обученных моделей — ~9 МБ.

---

## Запуск

### Зависимости

```bash
pip install numpy scikit-learn xgboost lightgbm catboost optuna torch pymatgen joblib pandas matplotlib seaborn
```

### Инференс на одном образце

```bash
py -3 CODE/pipeline_main.py --sample SAMPLE/demo/RRUFF_magnetite_R060191/
```

На выходе: `<id>_passport.json`, `.txt`, `.png`.

### Только Модуль 3 (Раман)

```bash
py -3 run_m3.py --spectrum path/to/raman_spectrum.txt
```

### Пакетная верификация

```bash
py -3 CODE/bulk_passport.py --input SAMPLE/demo/ --output RESULTS/passports/
```

---

## Источники открытых данных

Сырые данные (`DATA/`) в репо НЕ загружены из-за объёма. Скачать:

- **[PNNL DataHub ID 33553](https://datahub.pnnl.gov/)** — 700 синтезов (Liu et al. 2023)
- **[opXRD](https://www.opxrd.io/)** — 92 552 дифрактограммы (Hollarek et al. 2025)
- **[ai-chem/MagnetExchangeBias](https://github.com/ai-chem/MagnetExchangeBias)** — 1299 H_EB записей (Kapranova et al. 2025)
- **[RRUFF](https://rruff.info/)** — Раман-спектры минералов
- **[Crystallography Open Database](http://www.crystallography.net/cod/)** — CIF магнетита (COD 1010369), гематита (COD 9002311)

---

## Лицензия

Курсовая работа выполнена в рамках программы НОЦ инфохимии Университета ИТМО. Свободное использование исходного кода в академических целях с сохранением ссылки на автора.
