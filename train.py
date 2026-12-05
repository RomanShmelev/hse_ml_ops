import os
import pickle
import boto3
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score


def train():
    # Загрузка данных
    load_dotenv()

    s3 = boto3.client(
        's3',
        endpoint_url='https://storage.yandexcloud.net'
    )

    response = s3.get_object(
        Bucket='mlops26-course-bucket',
        Key='prepared/listings.csv'
    )

    df = pd.read_csv(response['Body'])

    # Подготовка данных
    df = df.dropna(subset=['price'])

    X = df.drop(columns=['listing_id', 'snapshot_date', 'price'])
    y = df['price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Предобработка
    num_cols = X.select_dtypes(include='number').columns.tolist()
    cat_cols = X.select_dtypes(exclude='number').columns.tolist()

    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    # Обучение
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_train, y_train)

    # Метрики
    y_pred = pipeline.predict(X_test)

    print('MAE:', mean_absolute_error(y_test, y_pred))
    print('R2:', r2_score(y_test, y_pred))

    # Сохранение модели
    path = Path(os.getenv('MODEL_PATH', 'model.pkl'))
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'wb') as file:
        pickle.dump(pipeline, file)

    print('Model saved:', path)


if __name__ == '__main__':
    train()