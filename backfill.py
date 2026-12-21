"""
Fills the electricity_data table with historical data: prices are read from a CSV file,
weather data is fetched from Open-Meteo's historical (archive) API.

Price CSV:
  - columns: "time" and "price"
  - price: c/kWh, already in the same form as in the database (VAT included)
  - time: UTC (if a timezone is included it is converted to UTC; if not, UTC is assumed)
  - the data should be hourly (averaging sub-hourly data, e.g. 15 min, into hours is
    currently commented out in load_prices)

Weather data is fetched for the time range covered by the CSV.
NOTE: --start/--end are currently not applied (the filtering in load_prices is commented out).
You need the DB_* variables in a .env file.

Examples:
    python backfill.py --prices-csv hinnat.csv --dry-run
    python backfill.py --prices-csv hinnat.csv
    python backfill.py --prices-csv hinnat.csv --start 2023-01-01 --end 2026-10-01

The script only inserts rows whose `time` is not already in the table (no duplicates).
Columns and units match the current table: price c/kWh, temp °C, wind m/s,
time = UTC (without timezone).
"""
import argparse
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine

LAT, LON = 60.98208, 25.66611  # same location as in train.py
WEATHER_CHUNK_DAYS = 180  # fetch weather in chunks of this many days per API request
ARCHIVE_DELAY_DAYS = 2  # the archive API's data lags a few days behind
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TABLE = "electricity_data"
COLUMNS = ["price", "time", "temp", "wind"]  # column order of the database table


# ---------------------------------------------------------------- helpers
def chunks(start: pd.Timestamp, end: pd.Timestamp, days: int):
    """Split [start, end) into consecutive (chunk_start, chunk_end) pairs of at most `days` days."""
    cur = start
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=days), end)
        yield cur, nxt
        cur = nxt


def get_engine():
    """Create a SQLAlchemy engine for the PostgreSQL database from environment variables."""
    return create_engine(
        f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )


# ------------------------------------------------------------------ fetch
def load_prices(path: str, start=None, end=None) -> pd.Series:
    """Read prices from the CSV -> hourly prices in c/kWh, index in UTC (no tz).

    NOTE: start and end are currently ignored, because the filtering below is commented out.
    """
    raw = pd.read_csv(path, usecols=["time", "price"])
    # Parse as UTC, then drop the timezone to match the database (naive UTC)
    raw["time"] = pd.to_datetime(raw["time"], utc=True).dt.tz_localize(None)
    # Non-numeric prices become NaN
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    #raw = raw.dropna().drop_duplicates("time").sort_values("time")

    prices = raw.set_index("time")["price"]
    #prices = prices.resample("60min").mean()  # leaves hourly data unchanged, averages 15 min data
    #if start is not None:
    #    prices = prices[prices.index >= start]
    #if end is not None:
    #    prices = prices[prices.index < end]
    #prices = prices.dropna()
    prices.name = "price"
    print(f"  hinnat CSV:stä: {len(prices)} tuntia, {prices.index.min()} – {prices.index.max()}")
    return prices


def fetch_weather(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Open-Meteo archive -> temp (°C), wind (m/s), index in UTC (no tz)."""
    frames = []
    # Fetch in chunks to keep each request reasonably small
    for s, e in chunks(start, end, WEATHER_CHUNK_DAYS):
        params = {
            "latitude": LAT,
            "longitude": LON,
            "start_date": s.date().isoformat(),
            "end_date": (e - pd.Timedelta(days=1)).date().isoformat(),  # end_date is inclusive
            "hourly": "temperature_2m,wind_speed_10m",
            "windspeed_unit": "ms",
            "timezone": "UTC",
        }
        r = requests.get(ARCHIVE_URL, params=params, timeout=60)
        r.raise_for_status()
        h = r.json()["hourly"]
        frames.append(
            pd.DataFrame(
                {
                    "time": pd.to_datetime(h["time"]),
                    "temp": h["temperature_2m"],
                    "wind": h["wind_speed_10m"],
                }
            )
        )
        print(f"  sää {s:%Y-%m-%d} – {e:%Y-%m-%d}: {len(h['time'])} riviä")
        time.sleep(1)  # don't overload the free API
    # Combine the chunks; drop any hours that appear in two chunks
    return pd.concat(frames).drop_duplicates("time").set_index("time").sort_index()


# ------------------------------------------------------------------ build
def build_dataset(prices: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    """Join prices and weather on time into rows in the table's column order."""
    # Inner join: keep only hours that have both a price and weather data
    df = pd.concat([prices, weather], axis=1, join="inner").dropna()
    df = df.rename_axis("time").reset_index()
    df["price"] = df["price"].round(3)
    return df[COLUMNS]


# --------------------------------------------------------------- database
def write_to_db(df: pd.DataFrame, engine) -> int:
    """Append the rows whose time is not yet in the table. Returns the number of rows added."""
    existing = pd.read_sql(f"SELECT time, price FROM {TABLE}", engine)
    existing["time"] = pd.to_datetime(existing["time"])

    # Sanity check: do overlapping prices match (unit, VAT, timezone)?
    overlap = df.merge(existing, on="time", suffixes=("_new", "_db"))
    if len(overlap):
        diff = (overlap["price_new"] - overlap["price_db"]).abs()
        print(
            f"Päällekkäisiä rivejä {len(overlap)}: keskimääräinen ero "
            f"{diff.mean():.3f} c/kWh, suurin {diff.max():.3f} c/kWh"
        )
    else:
        print("Ei päällekkäisiä rivejä nykyisen datan kanssa (vertailua ei voitu tehdä).")

    # Insert only the new hours; existing rows are never overwritten
    new_rows = df[~df["time"].isin(existing["time"])]
    if new_rows.empty:
        return 0
    new_rows.to_sql(TABLE, engine, if_exists="append", index=False, method="multi", chunksize=1000)
    return len(new_rows)


# ------------------------------------------------------------------- main
def main():
    # The module docstring doubles as the --help text
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--prices-csv", required=True, help="CSV, jossa sarakkeet time ja price")
    parser.add_argument("--start", default=None, help="rajaa alkupäivä (YYYY-MM-DD), oletus CSV:n alku")
    parser.add_argument("--end", default=None, help="päivä, jota ei oteta mukaan, oletus CSV:n loppu")
    parser.add_argument("--dry-run", action="store_true", help="älä kirjoita tietokantaan")
    parser.add_argument("--preview-csv", default="backfill_preview.csv", help="dry-runin tulostiedosto")
    args = parser.parse_args()

    # Load the DB_* variables from .env
    load_dotenv()

    start = pd.Timestamp(args.start) if args.start else None
    end = pd.Timestamp(args.end) if args.end else None

    prices = load_prices(args.prices_csv, start, end)
    if prices.empty:
        raise SystemExit("Hintoja ei löytynyt annetulta aikaväliltä.")

    # Weather for the range covered by the CSV; the archive API's delay limits the end date
    weather_start = prices.index.min().normalize()
    latest_archive = pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=ARCHIVE_DELAY_DAYS)
    # +1 day so the last day of prices is included (the end is exclusive)
    weather_end = min(prices.index.max().normalize() + pd.Timedelta(days=1), latest_archive)
    print(f"Haetaan säädata {weather_start:%Y-%m-%d} – {weather_end:%Y-%m-%d}")
    weather = fetch_weather(weather_start, weather_end)

    df = build_dataset(prices, weather)
    print(f"\nValmis aineisto: {len(df)} tuntia, {df['time'].min()} – {df['time'].max()}")
    print(df["price"].describe().round(2).to_string())

    # Dry run: save a preview CSV instead of writing to the database
    if args.dry_run:
        df.to_csv(args.preview_csv, index=False)
        print(f"\nDry run: tallennettu {args.preview_csv}, tietokantaan ei kirjoitettu.")
        return

    added = write_to_db(df, get_engine())
    print(f"\nLisätty {added} uutta riviä tauluun {TABLE}.")


if __name__ == "__main__":
    main()
