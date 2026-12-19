import pickle
import pytest
import numpy as np
import pandas as pd

from io import BytesIO
from unittest.mock import patch
from fastapi.testclient import TestClient

from train import load_data, prepare_data, build_pipeline, save_model

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        'listing_id': [1, 2, 3, 4],
        'snapshot_date': ['2026-09-17'] * 4,
        'latitude': [51.5, 51.6, 51.4, 51.5],
        'longitude': [-0.1, -0.2, -0.1, -0.2],
        'accommodates': [2, 4, 2, 3],
        'bathrooms': [1.0, 2.0, 1.0, 1.0],
        'bedrooms': [1.0, 2.0, None, 1.0],
        'beds': [1.0, 2.0, 1.0, 2.0],
        'minimum_nights': [1, 2, 3, 1],
        'neighbourhood_cleansed': ['Camden'] * 4,
        'property_type': ['Entire rental unit'] * 4,
        'room_type': ['Entire home/apt'] * 4,
        'price': [100.0, 200.0, 150.0, None]
    })

@pytest.fixture
def fitted_pipeline(sample_data):
    X, y = prepare_data(sample_data)
    pipeline = build_pipeline(X, n_estimators=5)
    pipeline.fit(X, y)

    return pipeline, X

def test_load_and_prepare(sample_data):
    with patch('train.boto3.client') as mock_s3:
        mock_s3.return_value.get_object.return_value = {
            'Body': BytesIO(sample_data.to_csv(index=False).encode())
        }

        df = load_data()

    X, y = prepare_data(df)

    assert len(X) == 3
    assert y.notna().all()
    assert 'price' not in X.columns
    assert 'listing_id' not in X.columns

def test_pipeline(fitted_pipeline):
    pipeline, X = fitted_pipeline

    transformed = pipeline.named_steps['preprocessor'].transform(X)
    predictions = pipeline.predict(X)

    assert transformed.shape[0] == len(X)
    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()

def test_save_and_load(fitted_pipeline, tmp_path):
    pipeline, X = fitted_pipeline
    path = tmp_path / 'model.pkl'

    save_model(pipeline, path)

    with open(path, 'rb') as file:
        loaded_model = pickle.load(file)

    np.testing.assert_allclose(
        pipeline.predict(X),
        loaded_model.predict(X)
    )

def test_api(fitted_pipeline, tmp_path, monkeypatch):
    pipeline, X = fitted_pipeline
    path = tmp_path / 'model.pkl'

    save_model(pipeline, path)
    monkeypatch.setenv('MODEL_PATH', str(path))

    from api import app

    client = TestClient(app)
    response = client.post('/predict', json=X.iloc[0].to_dict())

    assert response.status_code == 200
    assert 'price' in response.json()
