"""
Prices for the lag features at prediction time. Read from the database first; any missing
hours are fetched from the porssisahko.net API, since the database data may not be up to date.
"""
import os

import pandas as pd
import requests
from sqlalchemy import bindparam, create_engine, text

from features import LAG_HOURS, LOCAL_TZ

TABLE = "electricity_data"
PRICE_URL = "https://api.porssisahko.net/v2/latest-prices.json"
CACHE_SECONDS = 15 * 60  # new prices are published once a day, so a short cache is plenty

# In-memory cache for the API response: when it was fetched and the resulting hourly prices
_cache = {"fetched": None, "prices": None}


class LagUnavailable(Exception):
    """The price needed for a lag feature has not been published / is not available yet."""


def get_engine():
    """Create a SQLAlchemy engine for the PostgreSQL database from environment variables."""
    return create_engine(
        f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )


def _from_db(engine, times_utc: list[pd.Timestamp]) -> dict[pd.Timestamp, float]:
    """Look up the prices for the given UTC hours in the database.

    Returns a {timestamp (UTC): price} dict; hours not found in the table are simply absent.
    """
    # The database stores time as UTC without a timezone, so strip tz info before querying
    naive = [t.tz_localize(None).to_pydatetime() for t in times_utc]
    # expanding=True turns the list into a proper "IN (...)" parameter list
    q = text(f"SELECT time, price FROM {TABLE} WHERE time IN :times").bindparams(
        bindparam("times", expanding=True)
    )
    df = pd.read_sql(q, engine, params={"times": naive})
    # Re-attach UTC so the keys match the tz-aware timestamps used by the caller
    times = pd.to_datetime(df["time"]).dt.tz_localize("UTC")
    return dict(zip(times, df["price"].astype(float)))


def _latest_hourly() -> pd.Series:
    """latest-prices (15 min, UTC) -> hourly averages, index = start of the hour in UTC."""
    now = pd.Timestamp.now(tz="UTC")
    # Serve from cache if it is still fresh, to avoid hitting the API on every prediction
    if _cache["fetched"] is not None and (now - _cache["fetched"]).total_seconds() < CACHE_SECONDS:
        return _cache["prices"]

    r = requests.get(PRICE_URL, timeout=10)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["prices"])
    df["startDate"] = pd.to_datetime(df["startDate"], utc=True)
    #df = df.rename(columns={"startDate": "time", "price": "price"})
    # Average the 15-minute prices into hourly prices
    hourly = df.groupby(df["startDate"].dt.floor("60min"))["price"].mean()

    # Only accept complete hours (all four 15-minute slots present)
    counts = df.groupby(df["startDate"].dt.floor("60min")).size()
    hourly = hourly[counts == 4]

    _cache.update(fetched=now, prices=hourly)
    return hourly


def lag_features(target_utc: pd.Timestamp, engine=None) -> dict[str, float]:
    """{"price_lag_24": .., "price_lag_168": ..} for the hour being predicted (UTC).

    Raises LagUnavailable if any lag price can be found neither in the database nor the API.
    """
    # Map each lag feature column to the UTC hour whose price it needs
    times = {col: target_utc - pd.Timedelta(hours=h) for col, h in LAG_HOURS.items()}

    # 1) Try the database first
    known = {}
    if engine is not None:
        try:
            known = _from_db(engine, list(times.values()))
        except Exception as e:  # a database failure must not block the prediction
            print(f"WARNING: lagien haku tietokannasta epäonnistui: {e}")

    # 2) Fill any hours missing from the database with the latest API prices
    missing = [t for t in times.values() if t not in known]
    if missing:
        try:
            latest = _latest_hourly()
        except requests.RequestException as e:
            raise LagUnavailable(f"porssisahko.net ei vastannut: {e}")
        known.update({t: float(latest[t]) for t in missing if t in latest.index})

    # 3) Build the result; fail clearly if some lag price is still missing
    out = {}
    for col, t in times.items():
        if t not in known:
            # Show the missing hour in Finnish local time in the error message
            local = t.tz_convert(LOCAL_TZ)
            raise LagUnavailable(
                f"{col}: hintaa {local:%Y-%m-%d %H:00} (Suomen aikaa) ei löydy "
                "tietokannasta eikä rajapinnan uusimmista hinnoista"
            )
        out[col] = known[t]
    return out
