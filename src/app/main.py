import pandas as pd
from fastapi import FastAPI, HTTPException
import joblib
import pydantic
import os
from datetime import datetime
from features import features_for_time

#new lines from latest update
from dotenv import load_dotenv
from features import features_for_time, to_utc_hour
from lag_prices import LagUnavailable, get_engine, lag_features

# new lines from latest update
load_dotenv()  # load environment variables from .env file
engine = get_engine()  # create database engine for lag feature retrieval

app = FastAPI()
MODEL_FILE = '../../models/electricity_price_model.joblib'

# load model at startup if the file exists
if os.path.exists(MODEL_FILE):
    # load the trained model
    model_data = joblib.load(MODEL_FILE)
    model = model_data['model']
    feature_names = model_data['feature_names']
    mae = model_data.get('mae')
    r2 = model_data.get('r2')
    print(f"Model loaded successfully. Features: {feature_names}")
else:
    print("WARNING: Model file not found! Run train.py first.")
    model = None

class PredictionInput(pydantic.BaseModel):
    time: datetime
    temp: float
    wind: float

@app.get("/")
def read_root():
    """Health check endpoint. Returns API status."""
    return {"status": "Electricity Price Prediction API is running. Go to /docs for Swagger UI."}

@app.post("/predict")
def predict_price(input_data: PredictionInput):
    """
    Predicts electricity price based on time and weather inputs.
    Returns estimated price in s/kWh with a confidence range based on model MAE.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded on server.")

    #new lines from latest update
    try:
        lags = lag_features(to_utc_hour(input_data.time), engine)
    except LagUnavailable as e:
        raise HTTPException(status_code=422, detail=f"viivepiirteitä ei saatu: {e}")
    
    try:
        # prepare input data for prediction as DataFrame
        input_dict = input_data.model_dump(mode="json")
        input_df = features_for_time(input_data.time, input_data.temp, input_data.wind, lags)
        input_df = input_df[feature_names]

        # make prediction
        prediction = float(model.predict(input_df)[0])

        # calculate price range using model MAE as margin of error
        lower_bound = round(prediction - mae, 2)
        upper_bound = round(prediction + mae, 2)

        return {
                "prediction": {
                    "estimated_price": round(prediction, 2),
                    "unit": "s/kWh",
                    "range": {
                        "min": max(0, lower_bound),
                        "max": upper_bound
                    }
                },
                "meta": {
                    "model_mae": round(mae, 2),
                    "model_r2": round(r2, 2),
                    "input_received": input_dict,
                    "features": {k: float(v) for k, v in input_df.iloc[0].items()},

                }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)