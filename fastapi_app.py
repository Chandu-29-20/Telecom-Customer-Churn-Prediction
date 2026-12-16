

from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import pickle

# Initialize FastAPI
app = FastAPI()

# HTML templates
templates = Jinja2Templates(directory="templates")


# Load trained model
with open("best_model.pkl", "rb") as model_file:
    loaded_model = pickle.load(model_file)

# Load encoders
with open("encoder.pkl", "rb") as encoders_file:
    encoders = pickle.load(encoders_file)

# Load scaler
with open("scaler.pkl", "rb") as scaler_file:
    scaler_data = pickle.load(scaler_file)


# Prediction function
def make_prediction(input_data):

    input_df = pd.DataFrame([input_data])

    # Encode categorical columns
    for col, encoder in encoders.items():

        # Skip target column
        if col == "Churn":
            continue

        if col in input_df.columns:

            value = input_df[col].iloc[0]

            if value not in encoder.classes_:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": f"Invalid value for {col}",
                        "allowed_values": encoder.classes_.tolist()
                    }
                )

            input_df[col] = encoder.transform(input_df[col])

    # Scale numerical columns
    numerical_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    input_df[numerical_cols] = scaler_data.transform(
        input_df[numerical_cols]
    )

    # Maintain feature order
    if hasattr(loaded_model, "feature_names_in_"):
        input_df = input_df[
            list(loaded_model.feature_names_in_)
        ]

    # Make prediction
    prediction = loaded_model.predict(input_df)[0]

    probability = loaded_model.predict_proba(input_df)[0, 1]

    return (
        "Churn" if prediction == 1 else "No Churn",
        float(probability)
    )


# Input schema for JSON API
class PredictionRequest(BaseModel):

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# Home page
@app.get("/")
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# HTML form prediction
@app.post("/predict")
async def predict_form(
    request: Request,
    gender: str = Form(...),
    SeniorCitizen: int = Form(...),
    Partner: str = Form(...),
    Dependents: str = Form(...),
    tenure: int = Form(...),
    PhoneService: str = Form(...),
    MultipleLines: str = Form(...),
    InternetService: str = Form(...),
    OnlineSecurity: str = Form(...),
    OnlineBackup: str = Form(...),
    DeviceProtection: str = Form(...),
    TechSupport: str = Form(...),
    StreamingTV: str = Form(...),
    StreamingMovies: str = Form(...),
    Contract: str = Form(...),
    PaperlessBilling: str = Form(...),
    PaymentMethod: str = Form(...),
    MonthlyCharges: float = Form(...),
    TotalCharges: float = Form(...)
):

    input_data = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    try:
        prediction, probability = make_prediction(input_data)

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": prediction,
                "probability": probability
            }
            )
            
    except HTTPException as error:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "error": str(error)
            },
            status_code=422
            )


# JSON prediction API for Postman
@app.post("/api/predict")
async def predict_api(data: PredictionRequest):

    input_data = data.model_dump()

    prediction, probability = make_prediction(input_data)

    return {
        "prediction": prediction,
        "probability": probability
    }
