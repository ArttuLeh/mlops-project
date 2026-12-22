"""
Trains a model on data in the database and saves it to a file.
Does not fetch data from APIs or write to the database.
"""
import os

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sqlalchemy import create_engine

from features import MODEL_FEATURES, TRAIN_START, prepare

TABLE = "electricity_data"
MODEL_PATH = "../../models/electricity_price_model.joblib"
TEST_FRACTION = 0.2
RANDOM_STATE = 42


def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )


def load_data(engine) -> pd.DataFrame:
    raw = pd.read_sql(f"SELECT price, time, temp, wind FROM {TABLE}", engine)
    data = prepare(raw)
    data = data[data.index >= pd.Timestamp(TRAIN_START, tz="UTC")]
    if len(data) < 24 * 365:
        raise RuntimeError(f"Not enough training data ({len(data)} h) starting from {TRAIN_START}")
    return data


def make_model() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)


def train_model():
    load_dotenv()
    data = load_data(get_engine())

    # time based test split: the most recent part of the data is held out for testing
    split = int(len(data) * (1 - TEST_FRACTION))
    train, test = data.iloc[:split], data.iloc[split:]
    model = make_model().fit(train[MODEL_FEATURES], train["price"])
    pred = model.predict(test[MODEL_FEATURES])
    mae = mean_absolute_error(test["price"], pred)
    rmse = float(np.sqrt(mean_squared_error(test["price"], pred)))
    r2 = r2_score(test["price"], pred)

    print("\n--- Model Performance (time based test split) ---")
    print(f"Training: {train.index.min():%Y-%m-%d} – {train.index.max():%Y-%m-%d} ({len(train)} h)")
    print(f"Test:     {test.index.min():%Y-%m-%d} – {test.index.max():%Y-%m-%d} ({len(test)} h)")
    print(f"MAE:  {mae:.2f} c/kWh")
    print(f"RMSE: {rmse:.2f} c/kWh")
    print(f"R2:   {r2:.2f}\n")

    # the final model is trained on all the data, including the test period
    final_model = make_model().fit(data[MODEL_FEATURES], data["price"])
    joblib.dump(
        {
            "model": final_model,
            "feature_names": MODEL_FEATURES,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "train_start": TRAIN_START,
            "trained_until": str(data.index.max()),
        },
        MODEL_PATH,
    )
    print(f"Model trained and saved as '{MODEL_PATH}'")


if __name__ == "__main__":
    train_model()
