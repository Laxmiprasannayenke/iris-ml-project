from fastapi import FastAPI
from pydantic import BaseModel,Field
import numpy as np
# fastapi is a class so we r creating app instance
import joblib

app=FastAPI( 
    title='iris flower prediction'
)

model_bundle=joblib.load('iris_model.joblib')

model=model_bundle['model']

target_names=model_bundle['target_names']


class IrisInput(BaseModel):
    sepal_length:float=Field(gt=0)
    sepal_width:float=Field(gt=0)
    petal_length:float=Field(gt=0)
    petal_width:float=Field(gt=0)


@app.get('/')

def home():
    return("welcome to iris prediction api")

@app.post('/predict')

@app.post('/predict')

def predict_iris(data:IrisInput):

    input_data = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])

    prediction = model.predict(input_data)

    predict_species = target_names[int(prediction[0])]

    return {
        'prediction': predict_species
    }