"""
Ride Intelligence Platform - dataset downloader

Downloads:
  1. NYC TLC High-Volume FHV (Uber/Lyft) trips  -> monthly Parquet files
  2. NYC taxi zone lookup + zone shapefile
  3. Chicago TNP trips (Socrata API, paged, per month) -> Parquet
  4. NYC hourly weather (Open-Meteo archive)      -> CSV

Usage examples:
  python download_data.py nyc --months 2025-01 2025-02 2025-03
  python download_data.py nyc --range 2023-01 2025-12
  python download_data.py zones
  python download_data.py chicago --months 2025-01 --app-token YOUR_TOKEN
  python download_data.py weather --start 2025-01-01 --end 2025-03-31

Requires: pip install requests pandas pyarrow tqdm
"""
import argparse
import io
import pathlib
import time

import pandas as pd
import requests
from tqdm import tqdm

DATA = pathlib.Path("data/raw")

NYC_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{kind}_tripdata_{ym}.parquet"
ZONE_CSV = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
ZONE_SHP = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

# Chicago TNP dataset ids on data.cityofchicago.org
CHI_IDS = {"2018-2022": "m6dm-c72p", "2023-2024": "n26f-ihde", "2025+": "6dvr-xwnh"}
CHI_URL = "https://data.cityofchicago.org/resource/{id}.csv"


def month_range(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def stream_download(url: str, dest: pathlib.Path) -> None:
    """Resumable-ish download: skips files that already exist with non-zero size."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        if r.status_code == 404:
            print(f"not published yet: {url}")
            return
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


# ---------------------------------------------------------------- NYC
def download_nyc(months: list[str], kinds: list[str]) -> None:
    for kind in kinds:
        for ym in months:
            url = NYC_URL.format(kind=kind, ym=ym)
            stream_download(url, DATA / "nyc" / kind / f"{kind}_{ym}.parquet")


def download_zones() -> None:
    stream_download(ZONE_CSV, DATA / "nyc" / "zones" / "taxi_zone_lookup.csv")
    stream_download(ZONE_SHP, DATA / "nyc" / "zones" / "taxi_zones.zip")


# ---------------------------------------------------------------- Chicago
def chi_dataset_for(ym: str) -> str:
    year = int(ym[:4])
    if year <= 2022:
        return CHI_IDS["2018-2022"]
    if year <= 2024:
        return CHI_IDS["2023-2024"]
    return CHI_IDS["2025+"]


def download_chicago(months: list[str], app_token: str | None, page: int = 50_000) -> None:
    headers = {"X-App-Token": app_token} if app_token else {}
    for ym in months:
        dest = DATA / "chicago" / f"tnp_{ym}.parquet"
        if dest.exists():
            print(f"skip (exists): {dest}")
            continue
        start = pd.Timestamp(ym + "-01")
        end = start + pd.offsets.MonthBegin(1)
        where = (f"trip_start_timestamp >= '{start:%Y-%m-%dT%H:%M:%S}' "
                 f"AND trip_start_timestamp < '{end:%Y-%m-%dT%H:%M:%S}'")
        url = CHI_URL.format(id=chi_dataset_for(ym))
        frames, offset = [], 0
        with tqdm(desc=f"chicago {ym}", unit="rows") as bar:
            while True:
                params = {"$where": where, "$order": "trip_id",
                          "$limit": page, "$offset": offset}
                for attempt in range(5):
                    r = requests.get(url, params=params, headers=headers, timeout=120)
                    if r.status_code in (429, 500, 502, 503):
                        time.sleep(2 ** attempt)
                        continue
                    r.raise_for_status()
                    break
                df = pd.read_csv(io.StringIO(r.text))
                if df.empty:
                    break
                frames.append(df)
                bar.update(len(df))
                offset += page
                if len(df) < page:
                    break
        if frames:
            dest.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(frames, ignore_index=True).to_parquet(dest, index=False)
            print(f"saved {dest}")


# ---------------------------------------------------------------- Weather
def download_weather(start: str, end: str, lat=40.7128, lon=-74.0060, city="nyc") -> None:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": "temperature_2m,precipitation,rain,snowfall,wind_speed_10m,weather_code",
        "timezone": "America/New_York" if city == "nyc" else "America/Chicago",
        "format": "csv",
    }
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=120)
    r.raise_for_status()
    dest = DATA / "weather" / f"{city}_{start}_{end}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)  # keep server's UTF-8 bytes (write_text uses cp1252 on Windows)
    print(f"saved {dest}")


# ---------------------------------------------------------------- CLI
def months_from(args) -> list[str]:
    if args.range:
        return month_range(*args.range)
    return args.months or []


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("nyc")
    n.add_argument("--months", nargs="*")
    n.add_argument("--range", nargs=2, metavar=("START", "END"))
    n.add_argument("--kinds", nargs="*", default=["fhvhv"],
                   help="fhvhv (Uber/Lyft), yellow, green, fhv")

    sub.add_parser("zones")

    c = sub.add_parser("chicago")
    c.add_argument("--months", nargs="*")
    c.add_argument("--range", nargs=2, metavar=("START", "END"))
    c.add_argument("--app-token", default=None)

    w = sub.add_parser("weather")
    w.add_argument("--start", required=True)
    w.add_argument("--end", required=True)
    w.add_argument("--city", choices=["nyc", "chicago"], default="nyc")

    args = p.parse_args()
    if args.cmd == "nyc":
        download_nyc(months_from(args), args.kinds)
    elif args.cmd == "zones":
        download_zones()
    elif args.cmd == "chicago":
        download_chicago(months_from(args), args.app_token)
    elif args.cmd == "weather":
        lat, lon = (40.7128, -74.0060) if args.city == "nyc" else (41.8781, -87.6298)
        download_weather(args.start, args.end, lat, lon, args.city)


if __name__ == "__main__":
    main()
