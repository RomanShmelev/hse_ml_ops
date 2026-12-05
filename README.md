# HSE MLOps Project

Предсказание стоимости аренды жилья с помощью Random Forest Regressor.

Данные: `s3://mlops26-course-bucket/prepared/listings.csv`

Метрики: MAE = 84.53, R² = 0.7014.

## Структура проекта

- `01_training.ipynb` — обучение модели.
- `02_pipeline.ipynb` — создание и сохранение Pipeline.
- `train.py` — скрипт обучения.
- `api.py` — FastAPI для предсказаний.
- `Dockerfile.train`, `Dockerfile.api` — Docker-образы.
- `compose.yaml` — запуск контейнеров.
- `requirements.txt` — зависимости.

## Настройка

Создать файл `.env` с переменными:

```
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_DEFAULT_REGION=ru-central1
```

## Запуск

Для ноутбуков (Python 3.14):

```
pip install -r requirements.txt ipykernel
```

Для Docker:

```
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
