# Electricity Price Prediction (MLOps Project)

Predicts the hourly Finnish spot electricity price (c/kWh) from the time of day, weather and recent prices. Historical prices and weather are stored in PostgreSQL. The model is a scikit-learn `RandomForestRegressor`, it is served by a FastAPI REST API, and a Streamlit UI calls the API.

## Screenshot from UI

<img width="1470" height="815" alt="Screenshot" src="Screenshot.png" />

## How It Works

1. **Backfill** ([backfill.py](src/app/backfill.py)): reads historical hourly prices from a CSV file and fetches the matching hourly weather (temperature, wind speed) from the [Open-Meteo archive API](https://open-meteo.com/). It then appends the new hours to the `electricity_data` table in PostgreSQL.
2. **Train** ([train.py](src/app/train.py)): reads the table, builds features and evaluates the model on a chronological test split (the latest 20 %). It then retrains on all the data and saves the model to `models/electricity_price_model.joblib`.
3. **Serve** ([main.py](src/app/main.py)): for each request, the API looks up the lag prices (24 h and 7 days earlier) in the database. If those hours are not in the database yet, it fetches them from the [porssisahko.net](https://porssisahko.net/) API.
4. **UI** ([ui.py](src/app/ui.py)): the user picks a date, hour, temperature and wind speed, and the UI shows the predicted price and range.
5. **Evaluate** ([evaluate.py](src/app/evaluate.py)): compares the models against a naive baseline in a separate, more thorough evaluation, described below.

### Features

All features are computed in [features.py](src/app/features.py), so training, evaluation and the API use exactly the same code.

| Feature                         | Description                                                                      |
| ------------------------------- | -------------------------------------------------------------------------------- |
| `hour`, `dayofweek`, `month`    | Calendar features in Finnish local time (`Europe/Helsinki`, DST handled)         |
| `temp`, `wind`                  | Temperature (°C) and wind speed (m/s)                                            |
| `price_lag_24`, `price_lag_168` | Price 24 hours and 7 days earlier (time-based shift; gaps become missing values) |

Training uses data from `TRAIN_START` (2023-01-01) onwards. This start date was chosen with the training-window analysis in `evaluate.py`.

## Project Structure

```
MLOps-project/
├── .github/workflows/mlops.yml   # CI pipeline
├── src/app/
│   ├── features.py               # Shared feature engineering
│   ├── lag_prices.py             # Lag prices for prediction (database, then porssisahko.net)
│   ├── backfill.py               # Load historical prices + weather into PostgreSQL
│   ├── train.py                  # Train and save the model
│   ├── evaluate.py               # Model evaluation
│   ├── main.py                   # FastAPI app
│   └── ui.py                     # Streamlit UI
├── models/                       # Trained model (not in git)
├── reports/evaluation/           # Evaluation results (CSV)
├── data/                         # Raw and processed CSV data (not in git)
├── notebooks/                    # Exploration and data preparation notebooks (not in git)
├── Dockerfile
├── docker-compose.yml            # App + PostgreSQL
└── requirements.txt
```

## Evaluation

`evaluate.py` compares these models on the same rows, in chronological order:

- **Baseline:** the price 24 hours earlier
- **RF:** calendar + lags
- **RF:** calendar + weather + lags (the final model)

The evaluation has four parts:

1. Holdout test on the latest 20 % of the data
2. Leakage check: a random split compared with a chronological split
3. Training window: how far back the training data should go (chosen on a validation period, reported on the test period)
4. Rolling evaluation with an expanding window and 6-month blocks, including improvement over the baseline, the added value of weather and bootstrap confidence intervals

```bash
cd src/app
python evaluate.py
```

The script writes its results to `evaluation_*.csv` files in the current directory. Saved results are in [reports/evaluation/](reports/evaluation).

## Docker

`docker-compose.yml` starts the app (API and UI in one container) and a PostgreSQL 17 database. The database is exposed on host port 5433, and the app connects to it at `db:5432`.

```bash
docker compose up --build
```

- API docs: http://localhost:8000/docs
- UI: http://localhost:8501

The image copies the project, including `models/`, so train the model before you build the image. A new database container is empty: load data into it with `backfill.py` (connect to `localhost:5433`).

## CI

A GitHub Actions workflow ([.github/workflows/mlops.yml](.github/workflows/mlops.yml)) runs on every push and pull request to `main`. It starts a PostgreSQL service, installs the dependencies, trains the model and checks that the model file was created. The database credentials come from repository secrets (`DB_USER`, `DB_PASSWORD`, `DB_NAME`).

## Tech Stack

- Python 3.10, pandas, scikit-learn, joblib
- FastAPI, Uvicorn, Streamlit
- PostgreSQL, SQLAlchemy, psycopg2
- Docker, Docker Compose, GitHub Actions
- Data sources: porssisahko.net (prices), Open-Meteo (weather)
