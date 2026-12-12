# Одинаковая точность — разная надёжность: оценка неопределённости при испытаниях систем искусственного интеллекта для клинической диагностики

Программный код, спецификации, планы проверки и результаты к рукописи для журнала *Machine Learning and Knowledge Extraction* (MDPI).

Правило проверяет, можно ли полагаться на вероятность и показатель неопределённости, которые система ИИ с зафиксированными параметрами выдаёт вместе с диагностическим результатом. До анализа тестовой выборки задаётся перечень критериев с допустимыми областями. Итог проверки — один из трёх:

- **соответствует** — 95% доверительный интервал каждого обязательного критерия целиком лежит в допустимой области;
- **не соответствует** — нарушение хотя бы одного критерия статистически доказано, в том числе в отдельном клиническом центре;
- **данных недостаточно** — нарушений нет, но статус хотя бы одного критерия не установлен.

Правило не заменяет показатели диагностической точности. Итог «соответствует» относится только к требованиям спецификации и сам по себе не доказывает клинической пользы системы.

## Состав репозитория

| Путь | Содержание |
|---|---|
| `soft/uncertainty_method/` | код правила, доверительных интервалов, механизмов порождения данных |
| `soft/uncertainty_article_protocol.json`, `soft/screening_protocol_v2.json` | спецификации требований |
| `soft/real_model_protocol_v1.json`, `soft/real_model_protocol_v2.json`, `soft/docs/` | планы проверки на реальных моделях |
| `soft/experiment_*.py`, `soft/figure_real_model_2_projection.py` | сценарии расчётов и рисунка 8 |
| `soft/tests/` | тесты |
| `soft/article_uncertainty_results/` | результаты: таблицы, выходы моделей, отчёты |

## Имитационное исследование

Нужны Python 3.10 или новее, NumPy и Matplotlib.

```bash
python3 -m pip install "numpy>=1.26" "matplotlib>=3.8"
PYTHONPATH=soft python3 -m unittest discover -s soft/tests
```

Сбалансированная бинарная классификация, 1000 повторений, начальное значение 20260925:

```bash
PYTHONPATH=soft python3 soft/experiment_uncertainty_article.py --mode smoke   # короткая проверка запуска
PYTHONPATH=soft python3 soft/experiment_uncertainty_article.py --mode full    # числа рукописи
```

Скрининг, пересмотренная спецификация, результаты в `soft/article_uncertainty_results/screening_v2/`:

```bash
PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode illustration      # демонстрационный расчёт, 20260930
PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode full --workers 2  # 500 повторений, 20261110
PYTHONPATH=soft python3 soft/experiment_screening_v2_power.py                    # объём выборки, 20261111
```

## Проверка на реальных моделях

Правило проведено через открытые обученные модели с зафиксированными параметрами (библиотека TorchXRayVision 1.5.7, DenseNet-121) на снимках NIH ChestX-ray14. Для каждой модели проверялись исходная система с перекалибровкой и намеренно испорченные версии.

| | Эксперимент 1 | Эксперимент 2 |
|---|---|---|
| План проверки | [`real_model_protocol_v1.json`](soft/real_model_protocol_v1.json), [описание](soft/docs/real_model_plan.md) | [`real_model_protocol_v2.json`](soft/real_model_protocol_v2.json), [описание](soft/docs/real_model_plan_v2.md) |
| Коммит плана | `d7a7f99`, до загрузки данных | `a36af38`, до расчёта выходов моделей |
| Спецификация | скрининг | сбалансированная бинарная классификация |
| Задача и метки | плевральный выпот; метки NIH из текстов заключений | затемнение лёгких; метки, согласованные рентгенологами (Majkowska et al., 2020) |
| Модели | одна (веса `chex`) | три (веса `chex`, `mimic_ch`, `mimic_nb`) |
| Тестовая выборка | 14 956 снимков, 3951 пациент | 1017 снимков, по одному от пациента |
| Результаты | [`real_model/`](soft/article_uncertainty_results/real_model/), [отчёт](soft/article_uncertainty_results/real_model/real_model_report.md) | [`real_model_2/`](soft/article_uncertainty_results/real_model_2/), [отчёт](soft/article_uncertainty_results/real_model_2/real_model2_report.md) |

Итоги. В эксперименте 1 все пять систем, включая исходную, получили «не соответствует»; ожидание, записанное в плане для исходной системы, не подтвердилось. В эксперименте 2 исходные системы всех трёх моделей получили «данных недостаточно», все испорченные версии — «не соответствует»; итог «соответствует» в основном анализе не получила ни одна система. Поправок к планам проверки нет.

После основного анализа, вне планов проверки, рассчитан объём тестовой выборки, при котором исходные системы эксперимента 2 могли бы получить «соответствует»: `real_model2_required_n.csv`, `real_model2_projection.csv` и `figure_real_model2_projection.png` в папке `real_model_2/`.

Расчёты выполнены в Python 3.13 с torch 2.15.0 и torchxrayvision 1.5.7.

```bash
python3 -m pip install "torch==2.15.0" "torchxrayvision==1.5.7"

# эксперимент 1: метаданные и архивы images_001–003.zip набора NIH ChestX-ray14 нужно скачать заранее
PYTHONPATH=soft python3 soft/experiment_real_model.py split --metadata Data_Entry_2017_v2020.csv --archives images_001.zip images_002.zip images_003.zip
PYTHONPATH=soft python3 soft/experiment_real_model.py scores --archives images_001.zip images_002.zip images_003.zip
PYTHONPATH=soft python3 soft/experiment_real_model.py evaluate

# эксперимент 2: файл меток поставляется с torchxrayvision; fetch скачивает архивы по одному
PYTHONPATH=soft python3 soft/experiment_real_model_2.py split --labels google2019_nih-chest-xray-labels.csv.gz
PYTHONPATH=soft python3 soft/experiment_real_model_2.py fetch --images DIR --scratch DIR
PYTHONPATH=soft python3 soft/experiment_real_model_2.py scores --images DIR
PYTHONPATH=soft python3 soft/experiment_real_model_2.py evaluate

PYTHONPATH=soft python3 soft/experiment_real_model_2_power.py    # требуемый объём, начальное значение 20261214
python3 soft/figure_real_model_2_projection.py                    # рисунок 8
```

Шаг `evaluate` использует только сохранённые выходы моделей (`real_model_scores.csv`, `real_model2_scores.csv`) и NumPy, поэтому итоги можно пересчитать без снимков и без моделей. Он отказывается работать, если файл плана проверки изменён или не закоммичен, и записывает в результаты хеш и время коммита плана.

История коммитов перенесена из рабочего репозитория авторов 12.12.2026. У коммитов планов проверки и результатов сохранены исходные дата и время.

## Данные

Снимков в репозитории нет. Использованы общедоступные обезличенные данные: набор NIH ChestX-ray14 и метки, согласованные рентгенологами, которые поставляются с библиотекой TorchXRayVision. В репозитории лежат списки снимков, разбиения по пациентам, выходы моделей для каждого снимка и контрольные суммы исходных файлов.

## Ограничения

В имитационном исследовании системы заданы формулами, а не получены обучением. Проверка на реальных моделях использует снимки одного учреждения и модели одной архитектуры; в её основном анализе нет системы с итогом «соответствует», а в эксперименте 1 метки получены автоматически из текстов заключений. Допустимые области в спецификациях выбраны для демонстрации метода и не являются нормативами.
