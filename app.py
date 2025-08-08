from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load the trained pipeline
model = joblib.load("./model.joblib")

# Define FastAPI app
app = FastAPI(title="Diabetes Prediction API")

# Define expected input format


class PatientData(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    smoking_history: str
    bmi: float
    HbA1c_level: float
    blood_glucose_level: float


@app.get("/")
def read_root():
    return {"message": "Welcome to the Diabetes Prediction API"}


@app.post("/predict")
def predict_diabetes(data: PatientData):
    # Convert input to DataFrame
    # input_df = pd.DataFrame([data.dict()])
    input_df = pd.DataFrame([data.dict()])
    input_df['hypertension'] = input_df['hypertension'].astype(str)
    input_df['heart_disease'] = input_df['heart_disease'].astype(str)

    # Predict using the pipeline
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    return {
        "diabetes_prediction": int(prediction),
        "probability": round(probability, 4)
    }
