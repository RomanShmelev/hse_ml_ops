# HSE MLOps Project

Предсказание стоимости аренды жилья с помощью Random Forest Regressor.

Данные: `s3://mlops26-course-bucket/prepared/listings.csv`

Метрики: MAE = 84.53, R² = 0.7014.

## Структура проекта

- `01_training.ipynb` — обучение модели.
- `02_pipeline.ipynb` — создание и сохранение Pipeline.
- `03_mlflow.ipynb` — регистрация и сравнение экспериментов.
- `train.py` — скрипт обучения.
- `api.py` — FastAPI для предсказаний.
- `Dockerfile.train`, `Dockerfile.api` — Docker-образы.
- `compose.yaml` — запуск контейнеров.
- `requirements.txt` — основные зависимости.
- `requirements-dev.txt` — дополнительные зависимости.
- `tests/` — тесты проекта.
- `.github/workflows/tests.yml` — конфигурация CI.

## Настройка

Создать файл `.env` с переменными:

```
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_DEFAULT_REGION=ru-central1
```

## Запуск

Для ноутбуков (Python 3.14):

```bash
pip install -r requirements.txt -r requirements-dev.txt ipykernel
```

Для Docker:

```bash
docker compose up --build
```

Модель обучается и сохраняется в общий volume, после чего запускается API.

## API

Swagger: http://localhost:8000/docs

POST /predict — пример запроса:

```json
{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 4,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
}
```

Ответ содержит предсказанную цену в поле `price`.

## MLflow

В ноутбуке `03_mlflow.ipynb` проведены два эксперимента с разным количеством деревьев Random Forest.

В MLflow сохраняются гиперпараметры, метрики и обученные модели. Для хранения результатов используется локальная база SQLite.

| Модель | MAE | R² |
|---|---:|---:|
| Random Forest (50 деревьев) | 84.53 | 0.7014 |
| Random Forest (100 деревьев) | 84.74 | 0.6901 |

Модель с 50 деревьями показала лучшее качество.

## Тестирование

Реализованы четыре теста с помощью pytest:

- Загрузка и подготовка данных.
- Работа Pipeline.
- Сохранение и загрузка модели.
- Проверка API.

Тесты выполняются на искусственных данных без подключения к S3 и запуска Docker.

Запуск:

```bash
python -m pytest -v
```

## CI

GitHub Actions автоматически запускает тесты при push и pull request.

Результаты доступны во вкладке Actions репозитория.