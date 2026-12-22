"""
Shared features: the same computation is used in evaluation (evaluate.py), training (train.py)
and the prediction service (main.py). This way the model gets exactly the same features
in production as in testing.

Features:
  - hour, dayofweek, month: from Finnish local time (daylight saving time handled)
  - temp, wind: weather (°C, m/s)
  - price_lag_24, price_lag_168: the price 24 h and 7 days earlier
"""
import pandas as pd

LOCAL_TZ = "Europe/Helsinki"
TRAIN_START = "2023-01-01"  # chosen on the validation period (evaluate.py, section 4)

CALENDAR = ["hour", "dayofweek", "month"]
WEATHER = ["temp", "wind"]
# Lag feature name -> how many hours back the price is taken from
LAG_HOURS = {"price_lag_24": 24, "price_lag_168": 168}
LAGS = list(LAG_HOURS)
# All features, in the column order the model expects
FEATURES = CALENDAR + WEATHER + LAGS
# Features used by the app's model (currently includes the lags, same as FEATURES)
MODEL_FEATURES = CALENDAR + WEATHER + LAGS


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features from Finnish local time. The index must be timezone-aware (UTC).

    Modifies df in place and also returns it.
    """
    # Convert to Finnish time so hour/day/month follow local time, including DST
    local = df.index.tz_convert(LOCAL_TZ)
    df["hour"] = local.hour
    df["dayofweek"] = local.dayofweek
    df["month"] = local.month
    return df


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """
    Database rows (price, time, temp, wind; time = UTC) -> an hourly training/evaluation
    table with all features and the target (price). Rows with any missing value
    are dropped.
    """
    df = data[["time", "price", "temp", "wind"]].copy()
    # Parse time as datetime and make sure it is timezone-aware (UTC)
    df["time"] = pd.to_datetime(df["time"])
    if df["time"].dt.tz is None:
        df["time"] = df["time"].dt.tz_localize("UTC")

    # Sort by time and use it as the index
    hourly = df.set_index("time").sort_index()
    #new line from latest update
    # Drop duplicate timestamps, keeping the first occurrence
    hourly = hourly[~hourly.index.duplicated()]

    # Add calendar features and lag features
    add_calendar_features(hourly)
    for col, hours in LAG_HOURS.items():
        # Old version: row-based shift, which gives wrong values if hours are missing
        #hourly[col] = hourly["price"].shift(hours)
        #new line from latest update
        # Time-based shift: the price exactly `hours` hours earlier (gaps -> NaN)
        hourly[col] = hourly["price"].shift(freq=pd.Timedelta(hours=hours)).reindex(hourly.index)
    # Drop rows with any missing values (e.g. the first week, which has no lag prices)
    return hourly.dropna()


#new function from latest update
def to_utc_hour(local_time) -> pd.Timestamp:
    """Finnish local time (or a tz-aware time) -> the start of that hour in UTC."""
    ts = pd.Timestamp(local_time).floor("60min")
    if ts.tz is None:
        # Spring DST gap (non-existent hour) -> next hour; autumn repeated hour -> the first one
        ts = ts.tz_localize(LOCAL_TZ, ambiguous=True, nonexistent="shift_forward")
    return ts.tz_convert("UTC")


def features_for_time(local_time, temp: float, wind: float, lags: dict[str, float]) -> pd.DataFrame:
    """
    Features for a single hour, for prediction. lags: {"price_lag_24": .., "price_lag_168": ..}
    local_time: Finnish local time (without timezone) or a timezone-aware time.
    Returns a one-row DataFrame with the columns in FEATURES order.
    """
    #new line from latest update
    ts = to_utc_hour(local_time)
    X = pd.DataFrame(
        {"temp": [temp], "wind": [wind], **{k: [v] for k, v in lags.items()}},
        index=pd.DatetimeIndex([ts])
    )
    # Old version (before to_utc_hour was extracted), kept for reference:
    #if ts.tz is None:
    #    # Spring DST gap (non-existent hour) -> next hour; autumn repeated hour -> the first one
    #    ts = ts.tz_localize(LOCAL_TZ, ambiguous=True, nonexistent="shift_forward")
    #X = pd.DataFrame(
    #    {"temp": [temp], "wind": [wind]}, index=pd.DatetimeIndex([ts.tz_convert("UTC")])
    #)
    add_calendar_features(X)
    # Select the features in the same column order as in training
    return X[FEATURES]
