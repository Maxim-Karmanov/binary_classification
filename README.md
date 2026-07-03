# Binary Classification

Репозиторий решает задачу бинарной классификации для соревнования Kaggle
[Playground Series - Season 5, Episode 8](https://www.kaggle.com/competitions/playground-series-s5e8/overview).
Нужно предсказать значение `y` для клиентов банковской маркетинговой кампании.

## Данные

Входные файлы:

- `data/train.csv` - обучающая выборка с `id`, признаками и таргетом `y`.
- `data/test.csv` - тестовая выборка без `y`; в проекте она также используется как inference dataset и как источник нагрузки для API.

Таргет:

- `y` - бинарный класс: `1`, если клиент совершил целевое действие, и `0` иначе.

Признаки:

| Признак | Тип | Смысл |
|---|---|---|
| `id` | служебный | идентификатор строки, не используется как ML-признак |
| `age` | числовой | возраст клиента |
| `job` | категориальный | тип занятости |
| `marital` | категориальный | семейное положение |
| `education` | категориальный | уровень образования |
| `default` | бинарный категориальный | наличие дефолта по кредиту |
| `balance` | числовой | баланс клиента |
| `housing` | бинарный категориальный | наличие жилищного кредита |
| `loan` | бинарный категориальный | наличие личного кредита |
| `contact` | категориальный | тип контакта |
| `day` | числовой | день контакта |
| `month` | категориальный | месяц контакта |
| `duration` | числовой | длительность контакта |
| `campaign` | числовой | число контактов в текущей кампании |
| `pdays` | числовой | дней после предыдущего контакта, `-1` значит контакта не было |
| `previous` | числовой | число предыдущих контактов |
| `poutcome` | категориальный | результат предыдущей кампании |

## Схема репозитория

```text
.
├── data/                         # train/test и DVC-промежуточные датасеты
│   ├── raw/
│   ├── features/
│   └── split/
├── src/
│   ├── data/                     # чтение CSV, data_load, train/test split
│   ├── features/                 # feature engineering
│   ├── train/                    # ColumnTransformer/native preprocessing, обучение
│   ├── evaluate/                 # метрики и batch inference
│   ├── report/                   # отчеты по GridSearchCV/RandomizedSearchCV
│   └── pipeline.py               # CLI-точка для DVC stages
├── notebooks/
│   ├── eda.ipynb                 # EDA через ydata_profiling
│   └── data_report.html          # HTML-отчет EDA
├── observability/
│   ├── prometheus.yml            # scrape /metrics у API
│   ├── promtail.yml              # сбор Docker-логов api в Loki
│   └── grafana/                  # datasource и dashboard provisioning
├── scripts/
│   ├── dvc.ps1                   # wrapper для DVC на Windows/OneDrive
│   ├── setup_dvc_remote.ps1      # настройка MinIO remote
│   └── predict_async.py          # имитация нагрузки на /predict
├── artifacts/                    # best_model.joblib, metadata
├── reports/                      # metrics.json, leaderboard.csv, search reports
├── predictions/                  # offline/API predictions
├── main.py                       # FastAPI inference service
├── dvc.yaml                      # ML-пайплайн
├── params.yaml                   # параметры данных, моделей и поиска
├── docker-compose.yml            # API, MinIO, Loki, Promtail, Prometheus, Grafana
└── Dockerfile
```

## Пайплайн

1. `notebooks/eda.ipynb` читает `data/train.csv`, удаляет `id` и строит HTML-отчет через `ydata_profiling.ProfileReport`.
   Готовый отчет лежит в `notebooks/data_report.html`: 750000 строк, 17 колонок, без пропусков, с предупреждениями о корреляциях и дисбалансах.
   Для пересборки EDA-ноутбука отдельно установите `ydata-profiling`, потому что runtime `requirements.txt` нужен для pipeline/API.

2. DVC stage `data_load` копирует исходные `data/train.csv` и `data/test.csv` в `data/raw/`.

3. DVC stage `featurize` применяет `src/features/stage.py`:
   `poutcome` приводится к `unknown`, если `previous == 0`; добавляются `balance_negative`,
   `was_previously_contacted`, `pdays_value`, `education_unknown`; исходный `pdays` удаляется.

4. DVC stage `data_split` делает стратифицированный split по `y` с `test_size: 0.2` и `random_state: 42`.

5. DVC stage `train` обучает включенные модели из `params.yaml`.
   Сейчас включен `lightgbm`; остальные модели оставлены в конфиге, но выключены.
   Для sklearn-моделей есть обработка признаков через `ColumnTransformer`: числовые признаки проходят `SimpleImputer`
   и опциональный `StandardScaler`, категориальные - `SimpleImputer` и `OneHotEncoder`/`OrdinalEncoder`.
   Для LightGBM/XGBoost/CatBoost используется native-подготовка категориальных признаков.
   Подбор гиперпараметров идет через `GridSearchCV` или `RandomizedSearchCV` с `StratifiedKFold` и метрикой `roc_auc`.

6. DVC stage `evaluate` сохраняет:
   `artifacts/best_model.joblib`, `artifacts/best_model.json`, `reports/metrics.json`,
   `reports/leaderboard.csv`, `reports/search/*.csv`, `predictions/predictions.csv`.

7. `main.py` поднимает FastAPI inference service.
   Endpoint `POST /predict` принимает батчи сырых строк из `data/test.csv`, повторяет feature engineering,
   возвращает `id`, `y_pred`, `y_score` и обновляет Prometheus-метрики.

8. `scripts/predict_async.py` имитирует нагрузку: читает inference dataset, режет его на батчи,
   асинхронно отправляет их в `/predict`, распределяет запросы по времени через `--duration`
   и сохраняет ответы в `predictions/api_predictions.csv`.

## Автоматизации

| Этап | Инструмент | Что автоматизировано |
|---|---|---|
| EDA | `ydata_profiling` | HTML-профиль датасета: типы колонок, пропуски, дубликаты, корреляции, предупреждения |
| Feature processing | `ColumnTransformer`, native preprocessors | Раздельная обработка числовых и категориальных колонок; отдельный путь для бустингов с native categories |
| Библиотеки обучения | `scikit-learn`, `CatBoost`, `LightGBM`, `XGBoost` | Обучение baseline- и production-кандидатов: `LogisticRegression`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `CatBoostClassifier`, native LightGBM/XGBoost |
| Подбор гиперпараметров | `GridSearchCV`, `RandomizedSearchCV`, `StratifiedKFold` | Автоматический перебор параметров из `params.yaml` по `roc_auc`; для быстрых экспериментов используется `RandomizedSearchCV` |
| Обучение | DVC | Воспроизводимые stages, параметры из `params.yaml`, метрики и артефакты в `dvc.yaml` |
| Хранение артефактов | DVC + MinIO | Локальный S3-compatible remote для DVC outputs |
| Инференс | FastAPI + Uvicorn | Batch endpoint `/predict`, загрузка `joblib`-модели и metadata при старте |
| Нагрузка | `scripts/predict_async.py` + `httpx` | Асинхронная отправка test/inference данных в API |
| Метрики | Prometheus | Scrape `api:8000/metrics` каждые 5 секунд |
| Логи | Promtail + Loki | Promtail читает Docker-логи сервиса `api` и отправляет их в Loki |
| Дашборд | Grafana | Автоматически подключает Prometheus и Loki, показывает RPS, latency, классы ответов и логи |
| Анализ inference/test данных | Evidently | Зависимость установлена для офлайн-анализа `data/test.csv` и `predictions/api_predictions.csv` после имитации нагрузки; отдельный Evidently-скрипт в репозитории сейчас не вынесен |

## Observability

![](assets\monitoring.gif)

API отдает метрики в Prometheus exposition format на `/metrics`:

- `http_requests_total{method,path,status}` - число HTTP-запросов по endpoint и статусу.
- `http_request_duration_seconds_bucket/sum/count{method,path,status}` - histogram latency.
- `prediction_responses_total{y_pred}` - число объектов ответа по предсказанному классу.

`observability/prometheus.yml` собирает эти метрики с `api:8000/metrics`.
`observability/promtail.yml` через Docker service discovery оставляет только контейнер `api`
и отправляет его stdout/stderr в Loki.
Grafana поднимается с готовыми datasource `Prometheus` и `Loki` и dashboard `Prediction API`:
RPS `/predict`, p50/p95 latency, распределение `y_pred`, логи API.

## Evidently

Evidently установлен как зависимость (`evidently>=0.7.21`) для проверки данных после inference-нагрузки.
Текущий поток такой:

1. `data/test.csv` используется как имитация входящего production/inference потока.
2. `scripts/predict_async.py` отправляет эти строки в API и сохраняет `predictions/api_predictions.csv`.
3. Evidently можно запускать офлайн над reference-данными из `data/split/test.csv` или `data/features/train.csv`
   и current-данными из `data/test.csv`/`predictions/api_predictions.csv`, чтобы смотреть качество данных,
   сдвиг распределений, пропуски, дубликаты и распределение модельных ответов.

Важное ограничение: в текущем репозитории нет отдельного DVC stage или скрипта `evidently`.
Для полной воспроизводимости этот шаг стоит вынести в маленький `scripts/evidently_report.py`
и добавить output в `reports/`.

## Запуск проекта с имитацией нагрузки

```bash
cp .env.example .env
set -a
source .env
set +a

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

docker compose up -d minio minio-init

dvc remote add -f minio "s3://${DVC_BUCKET}"
dvc remote default minio
dvc remote modify minio endpointurl "${DVC_ENDPOINT_URL}"
dvc remote modify --local minio access_key_id "${MINIO_ROOT_USER}"
dvc remote modify --local minio secret_access_key "${MINIO_ROOT_PASSWORD}"
dvc repro
dvc push

docker compose up -d --build api prometheus loki promtail grafana

python scripts/predict_async.py \
  --url http://127.0.0.1:18000/predict \
  --input data/test.csv \
  --output predictions/api_predictions.csv \
  --batch-size 256 \
  --concurrency 4 \
  --duration 60 \
  --seed 42
```

После запуска:

- API: http://127.0.0.1:18000/docs
- Metrics: http://127.0.0.1:18000/metrics
- Prometheus: http://127.0.0.1:9090
- Grafana: http://127.0.0.1:3000
- MinIO console: http://127.0.0.1:9001
