import os
import pickle
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

path = os.getenv('MODEL_PATH', 'model.pkl')

with open(path, 'rb') as file:
    model = pickle.load(file)


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post('/predict')
def predict(data: Listing):
    df = pd.DataFrame([data.model_dump()])
    prediction = model.predict(df)[0]

    return {'price': round(float(prediction), 2)}