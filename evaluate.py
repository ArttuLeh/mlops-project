"""
Evaluation of the spot electricity price forecasting model (engineering thesis). Simplified version.

Models compared (all in chronological order, on the same rows):
  - Baseline: the price 24 h ago
  - RF: calendar + lags
  - RF: calendar + weather + lags   (final model)
  - HGB: calendar + weather + lags  (alternative model: gradient boosting)

Sections:
  1. Models vs. baseline (test period = latest 20 %, training from TRAIN_START)
  2. Leakage test with the final model: random vs. chronological split
  3. Training window: how far back the data is worth using (chosen on validation, reported on test)
  4. Rolling evaluation (expanding window, 6-month blocks): improvement over the baseline,
     added value of weather, bootstrap confidence intervals

Run: python evaluate.py        (requires features.py in the same folder)
Results are saved to evaluation_*.csv files.
"""
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine

from features import CALENDAR, LAGS, TRAIN_START, WEATHER, prepare

RANDOM_STATE = 42
TEST_FRACTION = 0.2
SPIKE_QUANTILE = 0.95  # "price spike" = a price above the 95th percentile of the training data
VAL_MONTHS = 12  # validation period = the months just before the test period
WINDOW_STARTS = ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"]
MIN_TRAIN_HOURS = 24 * 90
ROLL_MIN_TRAIN_MONTHS = 12  # the first rolling test block starts this many months after the start of the data
ROLL_BLOCK_MONTHS = 6
ROLL_MIN_BLOCK_DAYS = 60  # a last block shorter than this is left out
N_BOOT = 2000

BASELINE = "Perusmalli: hinta 24 h sitten"
BASELINE_COL = "price_lag_24"
LAGS_ONLY = "RF: kalenteri + viiveet"
FINAL = "RF: kalenteri + sää + viiveet (lopullinen)"
ALL_FEATURES = CALENDAR + WEATHER + LAGS
# model name -> (features, model type)
MODELS = {
    LAGS_ONLY: (CALENDAR + LAGS, "rf"),
    FINAL: (ALL_FEATURES, "rf"),
}


# Load data
def load_data() -> pd.DataFrame:
    load_dotenv()
    engine = create_engine(
        f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )
    return pd.read_sql("SELECT price, time, temp, wind FROM electricity_data", engine)

# Make model
def make_model(kind: str = "rf"):
    return RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

# Metrics
def metrics(y_true, y_pred, spike_threshold=np.inf) -> dict:
    # Convert to numpy arrays for consistency
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    # Identify spikes based on the threshold
    spikes = y_true >= spike_threshold

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "MAE_piikit": mean_absolute_error(y_true[spikes], y_pred[spikes]) if spikes.any() else np.nan,
    }

# Fit and predict
def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    feats, kind = MODELS[name]
    # Fit the model on the training data and predict on the test data
    # train[feats] = x, train["price"] = y
    return make_model(kind).fit(train[feats], train["price"]).predict(test[feats])

# Split the data into training and testing sets based on the specified fraction
def final_split(data: pd.DataFrame):
    # Determine the starting index for the test set based on the specified fraction
    test_start = data.index[int(len(data) * (1 - TEST_FRACTION))]
    # Create a pool of data starting from TRAIN_START
    pool = data[data.index >= pd.Timestamp(TRAIN_START, tz="UTC")]
    # Split the pool into training and testing sets based on the calculated test_start index
    return pool[pool.index < test_start], pool[pool.index >= test_start]


# 
def run_holdout(data: pd.DataFrame) -> pd.DataFrame:
    # split the data into training and testing sets using the final_split function
    train, test = final_split(data)
    # determine the spike threshold based on the specified quantile of the training set prices
    thr = train["price"].quantile(SPIKE_QUANTILE)
    # count the number of spikes in the test set based on the calculated threshold
    # calculate true values and int() transform to integer
    n_spikes = int((test["price"] >= thr).sum())
    # dictionary rows are initialized with the baseline model metrics. 
    # The baseline model's prediction is already available in the test data column BASELINE_COL.
    rows = {BASELINE: metrics(test["price"], test[BASELINE_COL], thr)}
    # every model in the MODELS will train on the training set and predict on the test set,
    # metrics are stored by the models name 
    for name in MODELS:
        rows[name] = metrics(test["price"], fit_predict(name, train, test), thr)
    # print the training and testing periods, along with the number of hours in each set
    print(f"Koulutus: {train.index.min():%Y-%m-%d} – {train.index.max():%Y-%m-%d} ({len(train)} h)")
    print(f"Testi:    {test.index.min():%Y-%m-%d} – {test.index.max():%Y-%m-%d} ({len(test)} h)")
    # print the spike threshold and the number of spikes in the test set, along with the percentage of spikes
    print(f"Piikkiraja {thr:.2f} c/kWh, piikkitunteja testissä {n_spikes} ({n_spikes / len(test):.1%})\n")
    # return a transposed DataFrame of the rows dictionary, where each model's metrics are represented as rows and the metric names as columns
    return pd.DataFrame(rows).T


# fuction to run leakage test, show how data leakage can affect model performance 
def run_leakage(data: pd.DataFrame) -> pd.DataFrame:
    # filter the data to start from TRAIN_START
    pool = data[data.index >= pd.Timestamp(TRAIN_START, tz="UTC")]
    # split the pool into training and testing sets using a random split with a specified test size and random state
    train, test = train_test_split(pool, test_size=TEST_FRACTION, random_state=RANDOM_STATE)
    # calculate the metrics for the random split and train the FINAL model and validate randomly split test set. 
    # no spike threshold is applied here, so the default value of np.inf is used 
    random_split = metrics(test["price"], fit_predict(FINAL, train, test))
    # same model is trained and validated on the final split fucntion, which is based on chronological order.
    train, test = final_split(data)
    chrono = metrics(test["price"], fit_predict(FINAL, train, test))
    # return a transposed DataFrame containing the metrics for both the random split and chronological split, 
    # dropping the "MAE_piikit" column from the DataFrame
    return pd.DataFrame(
        {"Satunnainen jako": random_split, "Aikajärjestyksen mukainen": chrono}
    ).T.drop(columns="MAE_piikit")


# fuction wihch evaluates how the choice of training window affects model performance 
def run_windows(data: pd.DataFrame) -> pd.DataFrame:
    # determine the starting index for the test set based on the specified fraction of the data
    test_start = data.index[int(len(data) * (1 - TEST_FRACTION))]
    # determine the starting index for the validation set by subtracting VAL_MONTHS from the test_start index
    val_start = test_start - pd.DateOffset(months=VAL_MONTHS)
    # determine the ending index for the evaluation by adding one hour to the maximum index of the data
    end = data.index.max() + pd.Timedelta(hours=1)
    # define the blocks for validate and for report
    blocks = {"validointi": (val_start, test_start), "testi": (test_start, end)}
    
    rows = []
    # iterate over the defined blocks
    for label, (b_start, b_end) in blocks.items():
        # filter the data
        test = data[(data.index >= b_start) & (data.index < b_end)]
        # append the baseline model metrics to the rows list, with the label, model name, and training start information
        rows.append({"jakso": label, "malli": BASELINE, "koulutus_alkaa": "–", "koulutus_h": 0,
                     **metrics(test["price"], test[BASELINE_COL])})
        # iterate over the defined window start dates
        for ws in WINDOW_STARTS:
            # training data time period is defined from the window start date to the beginning of the block, test data is not included in the training data
            train = data[(data.index >= pd.Timestamp(ws, tz="UTC")) & (data.index < b_start)]
            # too short training data is skipped
            if len(train) < MIN_TRAIN_HOURS:
                continue
            # append the FINAL model metrics to the rows list, with the label, model name, training start information, and training hours
            rows.append({"jakso": label, "malli": FINAL, "koulutus_alkaa": ws, "koulutus_h": len(train),
                         **metrics(test["price"], fit_predict(FINAL, train, test))})
    # print the validation and test periods based on the calculated start indices
    print(f"Validointi: {val_start:%Y-%m-%d} – {test_start:%Y-%m-%d}")
    print(f"Testi:      {test_start:%Y-%m-%d} – {data.index.max():%Y-%m-%d}\n")
    # return a DataFrame and drop the "MAE_piikit" column
    return pd.DataFrame(rows).drop(columns="MAE_piikit")


# calculate the improvement of the model compared to the baseline model and the 95% confidence interval
def bootstrap_improvement(err_ref: pd.Series, err_model: pd.Series) -> dict:
    """Parannus perusmalliin (1 - virhe_malli / virhe_perusmalli) ja 95 % luottamusväli, viikoittainen bootstrap."""
    # create a DataFrame with the reference and model errors
    # to_nympy() takes only the values, so that index not causes alignment problems 
    # tz_localize(None) removes timezone, because converting into weekly periods runs smoothly without it
    frame = pd.DataFrame(
        {"ref": err_ref.to_numpy(), "model": err_model.to_numpy()}, index=err_ref.index.tz_localize(None)
    )
    # errors are grouped by week and summed, then converted to a numpy array. weeks are rows and two columns (basemodel and model) 
    weekly = frame.groupby(frame.index.to_period("W")).sum().to_numpy()
    # calculate the point estimate of improvement as 1 - (sum of model errors / sum of reference errors)
    # positive value means that the model outperforms the baseline model
    point = 1 - weekly[:, 1].sum() / weekly[:, 0].sum()
    # create a random number generator with the specified random state, for repeatability
    rng = np.random.default_rng(RANDOM_STATE)
    # the week indices are sampled with replacement N_BOOT times (the number of weeks is equal to the original dataset)
    draws = rng.integers(0, len(weekly), size=(N_BOOT, len(weekly)))
    # weekly[draws] extracts the sampled weeks and sum(axis=1) calculates their sums for each bootstrap sample
    sums = weekly[draws].sum(axis=1)
    # the improvement is calculated for each sample
    boot = 1 - sums[:, 1] / sums[:, 0]
    # returns the point estimate, the confidence interval bounds (2.5 and 97.5 percentiles), and the number of weeks
    return {"parannus": point, "ci_alaraja": float(np.percentile(boot, 2.5)),
            "ci_ylaraja": float(np.percentile(boot, 97.5)), "viikkoja": len(weekly)}

# the function performs a rolling evaluation with an expanding training window
def run_rolling(data: pd.DataFrame):
    """Rullaava arviointi: koulutus alkaen TRAIN_START, 6 kk lohkot, parannus perusmalliin, sään lisäarvo,"""
    # filter the data to start from TRAIN_START
    d = data[data.index >= pd.Timestamp(TRAIN_START, tz="UTC")]
    # determine the end of the evaluation period as one hour after the maximum index of the filtered data
    end = d.index.max() + pd.Timedelta(hours=1)
    # determine the starting point for the rolling evaluation as the minimum index of the filtered data plus ROLL_MIN_TRAIN_MONTHS
    # first test block starts after ROLL_MIN_TRAIN_MONTHS months to ensure that the first block has enough training data
    start = d.index.min() + pd.DateOffset(months=ROLL_MIN_TRAIN_MONTHS)
    # loop creates blocks of ROLL_BLOCK_MONTHS months. The last block is truncated to the end of the data. 
    # Blocks that are too short (fewer than ROLL_MIN_BLOCK_DAYS days) are omitted. 
    # The start position shifts forward continuously
    blocks = []
    while start < end:
        stop = min(start + pd.DateOffset(months=ROLL_BLOCK_MONTHS), end)
        if stop - start >= pd.Timedelta(days=ROLL_MIN_BLOCK_DAYS):
            blocks.append((start, stop))
        start = start + pd.DateOffset(months=ROLL_BLOCK_MONTHS)

    names = [BASELINE] + list(MODELS)
    mae = {n: [] for n in names}
    rmse = {n: [] for n in names}
    errors = {n: [] for n in names}
    info = []

    for i, (b_start, b_stop) in enumerate(blocks, start=1):
        # train data is all data before the start of the block
        train = d[d.index < b_start]
        # test data is all data within the block (from b_start to b_stop)
        test = d[(d.index >= b_start) & (d.index < b_stop)]
        # the spike threshold is calculated from the training data. Here it is only used for the spike count in the data table, not for the metrics
        thr = train["price"].quantile(SPIKE_QUANTILE)
        # save the information about the block, training hours, test period and spike count
        info.append({"lohko": f"B{i}", "koulutus_h": len(train), "testi_alkaa": f"{b_start:%Y-%m-%d}",
                     "testi_loppuu": f"{test.index.max():%Y-%m-%d}",
                     "piikkitunteja": int((test["price"] >= thr).sum())})
        # collect the predictions for the baseline model and all other models
        y = test["price"].to_numpy()
        preds = {BASELINE: test[BASELINE_COL].to_numpy()}
        for name in MODELS:
            preds[name] = fit_predict(name, train, test)
        # calculate the metrics for each model and store them in the mae, rmse, and errors dictionaries, they are needed for the bootstrap
        for name in names:
            mae[name].append(mean_absolute_error(y, preds[name]))
            rmse[name].append(float(np.sqrt(mean_squared_error(y, preds[name]))))
            errors[name].append(pd.Series(np.abs(y - preds[name]), index=test.index))

    # block names (B1, B2, ...) and MAE and RMSE dfs are created, so that models are rows and blocks are columns
    labels = [f"B{i}" for i in range(1, len(blocks) + 1)]
    mae_df = pd.DataFrame(mae, index=labels).T
    rmse_df = pd.DataFrame(rmse, index=labels).T
    # the helper function improvement calculates 1 − (model error / baseline model error) block by block (df.div(df.loc[BASELINE])). 
    # the baseline row is removed, and the block average as well as the number of wins (how many blocks the model outperformed the baseline) are added
    def improvement(df: pd.DataFrame) -> pd.DataFrame:
        out = (1 - df.div(df.loc[BASELINE])).drop(index=BASELINE)
        out["keskiarvo"] = out[labels].mean(axis=1)
        out["voittoja"] = (out[labels] > 0).sum(axis=1)
        return out

    # The mean and standard deviation are added to the MAE table (ddof=0 represents the population standard deviation).
    mae_out = mae_df.copy()
    mae_out["keskiarvo"] = mae_df.mean(axis=1)
    mae_out["hajonta"] = mae_df.std(axis=1, ddof=0)
    # weather values added: 1 − MAE_final / MAE_lags_only. It indicates how much the weather data improves performance compared to price lags alone
    weather_gain = 1 - mae_df.loc[FINAL] / mae_df.loc[LAGS_ONLY]
    # the errors from all blocks are combined (pd.concat), and bootstrap confidence intervals are calculated for each model
    ref = pd.concat(errors[BASELINE])
    ci = pd.DataFrame({n: bootstrap_improvement(ref, pd.concat(errors[n])) for n in MODELS}).T
    return pd.DataFrame(info).set_index("lohko"), mae_out, improvement(mae_df), improvement(rmse_df), weather_gain, ci


# ----------------------------------------------------------------- main
def main(raw: pd.DataFrame | None = None) -> None:
    # load the data using the load_data function
    raw = load_data() if raw is None else raw
    # prepare the data using the prepare function
    data = prepare(raw)
    print(f"Käytettävissä {len(data)} tuntia viivepiirteiden jälkeen\n")
    # set pandas display options for better readability of the output
    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 30)

    # run the holdout evaluation, print the results, and save them to a CSV file
    print("=== 1. Mallit vs. perusmalli, aikajärjestyksen mukainen testi (c/kWh) ===")
    holdout = run_holdout(data)
    print(holdout.round(2).to_string(), "\n")
    holdout.to_csv("evaluation_holdout.csv", float_format="%.4f")

    # run the leakage test, print the results, and save them to a CSV file
    print("=== 2. Vuototesti, lopullinen malli: satunnainen vs. aikajärjestyksen mukainen jako ===")
    leakage = run_leakage(data)
    print(leakage.round(2).to_string(), "\n")
    leakage.to_csv("evaluation_leakage.csv", float_format="%.4f")

    # the results are printed by period (lines 313-316). Lines 317–321 select the start date from the validation period that minimizes the MAE (idxmin). 
    # the baseline model rows are filtered out with the condition != "–". The result is saved as a CSV file
    print("=== 3. Koulutusikkuna (lopullinen malli) ===")
    windows = run_windows(data)
    for label in ["validointi", "testi"]:
        part = windows[windows["jakso"] == label].drop(columns=["jakso", "malli"])
        print(f"[{label}]")
        print(part.set_index("koulutus_alkaa").round(2).to_string(), "\n")
    val = windows[(windows["jakso"] == "validointi") & (windows["koulutus_alkaa"] != "–")]
    if not val.empty:
        best_start = val.loc[val["MAE"].idxmin(), "koulutus_alkaa"]
        print(f"Validoinnin perusteella paras koulutuksen alku: {best_start}")
        print("Raportoi lopullinen tulos testijaksolta tällä aloituspäivällä.\n")
    windows.to_csv("evaluation_windows.csv", index=False, float_format="%.4f")

    # run the rolling evaluation, print all six tables with their captions, and save the four CSV files
    print(f"=== 4. Rullaava arviointi, koulutus alkaen {TRAIN_START} ===")
    info, mae_out, imp_mae, imp_rmse, weather_gain, ci = run_rolling(data)
    print(info.to_string(), "\n")
    print("MAE lohkoittain (c/kWh):")
    print(mae_out.round(2).to_string(), "\n")
    print("MAE-parannus verrattuna perusmalliin (positiivinen = malli voittaa):")
    print(imp_mae.round(3).to_string(), "\n")
    print("RMSE-parannus verrattuna perusmalliin:")
    print(imp_rmse.round(3).to_string(), "\n")
    print("Sään lisäarvo (1 - MAE_lopullinen / MAE_vain_viiveet):")
    print(weather_gain.round(3).to_frame("sään lisäarvo").T.to_string(), "\n")
    print("Parannus perusmalliin, kaikki lohkot yhdessä (MAE), 95 % luottamusväli (viikoittainen bootstrap):")
    print(ci.round(3).to_string(), "\n")
    mae_out.to_csv("evaluation_rolling_mae.csv", float_format="%.4f")
    imp_mae.to_csv("evaluation_rolling_improvement_mae.csv", float_format="%.4f")
    imp_rmse.to_csv("evaluation_rolling_improvement_rmse.csv", float_format="%.4f")
    ci.to_csv("evaluation_rolling_ci.csv", float_format="%.4f")


if __name__ == "__main__":
    main()