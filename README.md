# Fraud Ensemble Inference Service (OIP v2)

Веб-сервис для детекции мошенничества, реализующий
[Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol)
(HTTP/REST). Инференс - ансамбль из 4 ONNX-моделей, предобработка на `numpy`
без `scikit-learn` в продакшене.

## Модель

Источник: [`darkknight25/fraud_ensemble_onnx`](https://huggingface.co/darkknight25/fraud_ensemble_onnx).

| Компонент | Файл | Роль |
|---|---|---|
| XGBoost | `models/xgb_model.onnx` | базовая модель ансамбля |
| LightGBM | `models/lgb_model.onnx` | базовая модель ансамбля |
| CatBoost | `models/cat_model.onnx` | базовая модель ансамбля |
| RandomForest | `models/rf_model.onnx` | базовая модель ансамбля |
| IsolationForest | `models/isolation.onnx` | `isolation_score` в предобработке |

`meta_model.onnx` **не используется**: его вероятности битые (`{0: 1.0, 1: 1.0}`),
скорее всего, он обучен на других входах.

### Пайплайн предобработки

```text
21 сырой признак (feature_names.json)
   ↓ PCA, KMeans, IsolationForest
+8 производных: pca_0, cluster, cluster_dist_0..4, isolation_score
   ↓ concat
29 признаков в порядке standard.feature_names_in_
   ↓ StandardScaler (mean_/scale_ из scalers_dump.json)
29 нормализованных
   ↓ 4 ONNX-модели → усреднение вероятностей
label, probabilities
```

- `pca_0`, `cluster`, `cluster_dist_0..4` считаются на `numpy` по числам из
  `models/scalers_dump.json`.
- `isolation_score` — выход `isolation.onnx` (`scores` = `decision_function`,
  совпадает со `sklearn` с точностью `4.6e-8`).
- `StandardScaler` применяется на `numpy`: `(x - mean_) / scale_`.

## OIP v2 эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/v2` | Server Metadata (расширение OIP, опционально) |
| `GET` | `/v2/health/live` | liveness |
| `GET` | `/v2/health/ready` | readiness (503, пока модель не загружена) |
| `GET` | `/v2/models/{name}` | метаданные модели |
| `GET` | `/v2/models/{name}/ready` | готовность конкретной модели |
| `POST` | `/v2/models/{name}/infer` | инференс |

`{name}` = `fraud-ensemble` (или значение `MODEL_NAME`).

### Пример запроса

```bash
curl -s -X POST http://localhost:8080/v2/models/fraud-ensemble/infer \
  -H "Content-Type: application/json" \
  -d @examples/infer_request.json | python -m json.tool
```

`examples/infer_request.json` - 21 признак, `shape: [1, 21]`, `datatype: FP32`.

### Пример ответа

```json
{
  "model_name": "fraud-ensemble",
  "model_version": "1.0.0",
  "id": "req-1",
  "outputs": [
    {"name": "label", "shape": [1], "datatype": "INT64", "data": [0]},
    {"name": "probabilities", "shape": [1, 2], "datatype": "FP32",
     "data": [0.9183, 0.0817]}
  ]
}
```

### Защита от некорректных входов (fuzzing)

- Pydantic-валидация: `extra="forbid"`, обязательные `name`/`shape`/`datatype`/`data`,
  проверка длины `data`, числовых типов, `NaN`/`Infinity`.
- `shape` - строго 2D `[1, 21], любой другой batch → 400`
- `RequestValidationError` handler — 422 без 500 при `NaN`/`Inf`.
- Проверка имени входа `name == "input"` → 400.
- Неизвестная модель → 404.

**Результат fuzz-контракта:** 70/70 passed, 0 failed, 0 got 500s
(`tests/fuzz_contract.py`, отчёт - `docs/fuzz_report.json`).

## Запуск

### Локально

```bash
python -m venv .venv-convert
source .venv-convert/bin/activate
pip install -r requirements-convert.txt

MODEL_NAME=fraud-ensemble MODEL_PATH=models MODEL_VERSION=1.0.0 \
  uvicorn app.main:app --host 0.0.0.0 --port 8080
```

### Docker

```bash
docker build --platform linux/amd64 -t fraud-ensemble:v1.0.0 .
docker run --rm -p 8080:8080 --name fraud-inference fraud-ensemble:v1.0.0
```


## Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_NAME` | `fraud-ensemble` | имя модели в метаданных и URL |
| `MODEL_PATH` | `models` | путь к каталогу с `.onnx` и JSON |
| `MODEL_VERSION` | `1.0.0` | версия в метаданных |

## Тесты

```bash
source .venv-convert/bin/activate
python -m unittest discover -s tests -v
```

| Файл | Что проверяет |
|---|---|
| `tests/smoke_preprocess.py` | numpy-предобработка vs `sklearn` (`max|diff| ≈ 1.1e-5`) |
| `tests/test_model_quality.py` | чувствительность (`0.08 → 0.43`), согласованность ансамбля, инварианты, batch, golden |
| `tests/compare_with_pkl.py` | `rf_model.onnx` vs `rf_model.pkl` (`max|diff| ≈ 1.8e-8`) |
| `tests/fuzz_contract.py` | fuzzing по метаданным: 70 кейсов (valid/invalid/mutation), 0×500 |
| `tests/golden.json` | эталонные входы/выходы |

## Нагрузочное тестирование

Отчёт: [`docs/load_test_report.md`](docs/load_test_report.md).
Сырые результаты: `docs/load_c*.json`, `docs/fuzz_report.json`.
Стенд: WSL 2, 4 CPU, 8 GB RAM, Docker Desktop (WSL 2 backend).
Инструмент: `tests/load_test.py` (`asyncio + aiohttp`), batch=1, 21 признак.
Эндпоинт: `POST /v2/models/fraud-ensemble/infer`.

### Результаты

| c | dur (s) | RPS | p50 (ms) | p95 (ms) | p99 (ms) | errors | CPU max % | RAM max MiB | restarts |
|---|---------|-----|----------|----------|----------|--------|-----------|-------------|----------|
| 10 | 15 | 275.52 | 35.04 | 56.82 | 72.56 | 0 | 337.19 | 85.07 | 0→0 |
| 30 | 30 | 288.53 | 102.58 | 142.11 | 164.13 | 0 | 336.53 | 89.82 | 0→0 |
| 30 (soak) | 300 | 285.46 | 102.64 | 147.04 | 175.92 | 0 | 341.98 | 94.90 | 0→0 |
| 50 | 30 | 287.18 | 171.98 | 219.86 | 242.48 | 0 | 332.85 | 92.18 | 0→0 |
| 75 | 30 | 287.11 | 260.46 | 311.90 | 335.43 | 0 | 326.73 | 93.42 | 0→0 |
| 100 | 30 | 284.75 | 349.44 | 409.13 | 439.34 | 0 | 329.59 | 95.09 | 0→0 |

### Наблюдения

- **Плато RPS ~285–289** от `c=30` до `c=100`: пропускная способность
  не растёт, а p95 линейно увеличивается (142 → 409 ms) — классическое
  насыщение CPU.
- **5-минутный soak** (`c=30`, 300 с): RPS 285.46 vs 288.53 (30 с),
  p95 147.04 vs 142.11 ms — разница в пределах шума, деградации нет.
- **`c=75` и `c=100`**: RPS остаётся на плато (287.11 / 284.75), p95 растёт
  (311.9 → 409.13 ms) — сервис не падает, растёт только очередь.
- **CPU**: активная фаза 284–342% из 400% доступных (4 ядра WSL 2);
  остаток (~58%) уходит на клиент нагрузочного теста и Docker-инфраструктуру.
- **RAM**: 85–95 MiB, при `c≥50` и на soak плато ~92–95 MiB — утечек нет.
- **Ошибок 0, restarts 0→0** на всех уровнях — сервис стабилен даже при `c=100`.

### Вывод

Стабильно до **~285–289 RPS на 4 CPU**; при дальнейшем росте нагрузки
растёт только latency, пропускная способность не увеличивается. Узкое место —
CPU-инференс 4 ONNX-моделей ансамбля без GPU.

### Воспроизведение

```bash
docker run --rm -d -p 8080:8080 --name fraud-inference fraud-ensemble:v1.0.0
until curl -sf http://localhost:8080/v2/health/ready >/dev/null; do sleep 0.5; done

source .venv-convert/bin/activate
python tests/load_test.py --monitor-container fraud-inference \
  --report docs/load_c30.json -c 30 -z 30 --interval 0.5
python tests/make_load_report.py
```

### Сводка по количеству проверок

| Категория | Количество | Результат |
|---|---|---|
| Unit-тесты (`tests/test_model_quality.py`) | 5 | 5/5 passed |
| Fuzzing-контракт (`tests/fuzz_contract.py`) | 70 | 70/70 passed, 0×500 |
| Smoke-сверки (`smoke_preprocess.py`, `compare_with_pkl.py`) | 2 | OK (`1.1e-5`, `1.8e-8`) |
| **Автоматических проверок всего** | **77** | **77/77** |
| Нагрузочные прогоны (`tests/load_test.py`) | 6 | 0 errors, restarts 0→0 |

Fuzzing-контракт сгенерирован из метаданных модели
(`shape: [1, 21]`, `datatype: FP32`, `name: input`): 27 valid-паттернов
(включая граничные `float32`), 37 некорректных кейсов и 6 мутаций —
**0 ответов 500**, все некорректные запросы возвращают 4xx.

Нагрузочные прогоны: `c=10/30/30(soak)/50/75/100`, batch=1.
Плато **~285–289 RPS** на 4 CPU, 0 ошибок, 5-минутный soak без деградации.

## CI/CD

`.github/workflows/ci.yml`: `checkout` → `setup-buildx` → `login (ghcr.io)` →
`build-push` с `platforms: linux/amd64`. При пуше в `main` образ публикуется
в GHCR с тегами `:<sha>`, `:v1.0.0`, `:latest`.

## Зависимости (SBOM)

Прямые: `fastapi`, `uvicorn`, `onnxruntime`, `numpy`, `pydantic`.
Транзитивные: `starlette`, `anyio`, `h11`, `click`, `protobuf`, `sympy` и др.
`torch`, `scikit-learn`, `skl2onnx`, `transformers` в образе **отсутствуют**.

## Структура репозитория

```text
app/            FastAPI-сервис (main.py, model.py, schemas.py)
models/         ONNX-модели, feature_names.json, scalers_dump.json
examples/       пример OIP-запроса
tests/          unittest + golden + compare_with_pkl + fuzz_contract + load_test
docs/           load_test.md, load_c*.json, fuzz_report.json
k8s/            манифесты для задания 2
.github/        CI/CD workflow
Dockerfile, requirements.txt, requirements-convert.txt
```
