"""Section 1-4: Route points, NASA catalog loading, API fetching/caching, and feature prep."""

import os
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import requests

# Fixed seed used everywhere for reproducible sampling and model splits
RANDOM_STATE = 42

# Section 1: Route points across Northern Pakistan (Islamabad -> Skardu)
ROUTE_POINTS = {
    "Islamabad": (33.6844, 73.0479),
    "Abbottabad": (34.1688, 73.2215),
    "Mansehra": (34.3313, 73.1980),
    "Besham": (34.9255, 72.8781),
    "Chilas": (35.4213, 74.0960),
    "Jaglot": (35.6761, 74.6186),
    "Gilgit": (35.9208, 74.3080),
    "Hunza": (36.3167, 74.6500),
    "Skardu": (35.2971, 75.6333),
}

FEATURE_COLS = ["rain_1day", "rain_3day", "rain_7day", "altitude", "temp_range", "wind"]


def load_nasa_catalog(csv_path="data/nasa_landslides.csv"):
    """Section 2: Load NASA Global Landslide Catalog and filter to Northern Pakistan."""
    if not os.path.exists(csv_path):
        print(f"[Catalog] '{csv_path}' not found. Will use cached/fallback data in Section 3.")
        return pd.DataFrame()

    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]

    # Filter to Pakistan and northern bounding box (lat 32-37.5, lon 71-77.5)
    country_col = "country_name" if "country_name" in df.columns else "country"
    df = df[df[country_col].astype(str).str.strip().str.lower() == "pakistan"].copy()
    df["latitude"] = pd.to_numeric(df.get("latitude"), errors="coerce")
    df["longitude"] = pd.to_numeric(df.get("longitude"), errors="coerce")
    df["event_date"] = pd.to_datetime(df.get("event_date"), format="mixed", errors="coerce")
    df["fatality_count"] = pd.to_numeric(df.get("fatality_count"), errors="coerce").fillna(0)

    df = df.dropna(subset=["event_date", "latitude", "longitude"])
    in_box = df["latitude"].between(32.0, 37.5) & df["longitude"].between(71.0, 77.5)
    df = df[in_box].copy()

    keep_cols = ["event_date", "latitude", "longitude", "landslide_trigger", "fatality_count"]
    for col in keep_cols:
        if col not in df.columns:
            df[col] = "unknown"
    df = df[keep_cols].reset_index(drop=True)
    print(f"[Catalog] Usable Northern Pakistan landslide events remaining: {len(df)}")
    return df


def fetch_weather_and_elevation(lat, lon, date_str, session=None):
    """Fetch 7-day historical Open-Meteo weather and Open-Elevation altitude for one point."""
    http = session or requests
    end_dt = pd.to_datetime(date_str)
    start_dt = end_dt - timedelta(days=6)
    weather_url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
        "timezone": "Asia/Karachi",
    }
    w_resp = http.get(weather_url, params=params, timeout=8)
    w_resp.raise_for_status()
    w_json = w_resp.json()
    daily = w_json["daily"]
    rain = [float(x or 0.0) for x in daily["precipitation_sum"]]

    elev_url = "https://api.open-elevation.com/api/v1/lookup"
    try:
        e_resp = http.get(elev_url, params={"locations": f"{lat:.4f},{lon:.4f}"}, timeout=4)
        e_resp.raise_for_status()
        altitude = float(e_resp.json()["results"][0]["elevation"])
    except Exception:
        # Instant fallback to elevation already returned by Open-Meteo Archive
        altitude = float(w_json.get("elevation", 1400.0))
    time.sleep(0.1)  # Polite delay to avoid rate limits

    return {
        "date": end_dt.strftime("%Y-%m-%d"),
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "altitude": round(altitude, 1),
        "rain_1day": round(rain[-1], 2),
        "rain_3day": round(sum(rain[-3:]), 2),
        "rain_7day": round(sum(rain), 2),
        "temp_max": round(float(daily["temperature_2m_max"][-1]), 2),
        "temp_min": round(float(daily["temperature_2m_min"][-1]), 2),
        "wind": round(float(daily["wind_speed_10m_max"][-1]), 2),
    }


def _sample_negatives(pos_df, count, rng):
    """Sample non-landslide dates and coordinates far enough from known catalog events."""
    min_yr, max_yr = int(pos_df["event_date"].dt.year.min()), int(pos_df["event_date"].dt.year.max())
    neg_rows = []
    while len(neg_rows) < count:
        lat = rng.uniform(33.5, 36.5)
        lon = rng.uniform(72.8, 75.7)
        year = int(rng.integers(min_yr, max_yr + 1))
        dt = pd.Timestamp(year=year, month=int(rng.integers(1, 13)), day=int(rng.integers(1, 28)))
        near_space = ((pos_df["latitude"] - lat).abs() < 0.15) & ((pos_df["longitude"] - lon).abs() < 0.15)
        near_time = (pos_df["event_date"] - dt).abs().dt.days < 7
        if not (near_space & near_time).any():
            neg_rows.append((lat, lon, dt.strftime("%Y-%m-%d")))
    return neg_rows


def build_training_dataset(catalog_df, fallback_path="data/fallback_data.csv", max_samples=120):
    """Section 3: Build training data from NASA catalog + APIs, with rule/CSV fallbacks."""
    rng = np.random.default_rng(RANDOM_STATE)

    if len(catalog_df) == 0 and os.path.exists(fallback_path):
        print(f"[Dataset] No NASA catalog events loaded; using cached dataset '{fallback_path}'.")
        return pd.read_csv(fallback_path)

    if len(catalog_df) >= 50:
        half = min(len(catalog_df), max_samples // 2)
        pos_sample = catalog_df.sample(n=half, random_state=RANDOM_STATE)
        neg_points = _sample_negatives(catalog_df, half, rng)
        targets = [(r.latitude, r.longitude, r.event_date.strftime("%Y-%m-%d"), 1) for r in pos_sample.itertuples()]
        targets += [(lat, lon, dt, 0) for lat, lon, dt in neg_points]
        use_rule_labels = False
    else:
        print("[Dataset] Fewer than 50 usable Pakistan events found; switching to rule-based labels.")
        route_coords = list(ROUTE_POINTS.values())
        targets = []
        for i in range(max_samples):
            lat, lon = route_coords[int(rng.integers(0, len(route_coords)))]
            lat += float(rng.uniform(-0.08, 0.08))
            lon += float(rng.uniform(-0.08, 0.08))
            # Mix monsoon/spring months with drier months so both classes appear
            month = int(rng.choice([3, 4, 7, 8] if i % 2 == 0 else [5, 6, 10, 11]))
            dt = f"{int(rng.integers(2016, 2023))}-{month:02d}-{int(rng.integers(1, 28)):02d}"
            targets.append((lat, lon, dt, None))
        use_rule_labels = True

    records = []
    session = requests.Session()
    try:
        print(f"[Dataset] Fetching historical weather & elevation for {len(targets)} samples...", flush=True)
        for idx, (lat, lon, dt, label) in enumerate(targets, start=1):
            try:
                row = fetch_weather_and_elevation(lat, lon, dt, session=session)
            except Exception:
                continue
            if use_rule_labels:
                # Rule-based fallback: heavy 7-day rain at high altitude OR heavy 1-day rain
                row["landslide"] = int((row["rain_7day"] > 50 and row["altitude"] > 1000) or row["rain_1day"] > 20)
            else:
                row["landslide"] = label
            records.append(row)
            if idx % 20 == 0 or idx == len(targets):
                print(f"[Dataset] Progress: {idx}/{len(targets)} processed ({len(records)} saved)", flush=True)
        if len(records) < 50:
            raise ValueError(f"Only {len(records)} rows fetched from APIs")
        dataset = pd.DataFrame(records)
        if dataset["landslide"].nunique() < 2 or dataset["landslide"].value_counts().min() < 10:
            raise ValueError("Generated API sample has too few minority-class rows")
        os.makedirs(os.path.dirname(fallback_path), exist_ok=True)
        dataset.to_csv(fallback_path, index=False)
        print(f"[Dataset] Fetched {len(dataset)} rows from APIs and cached to '{fallback_path}'.")
        return dataset
    except Exception as exc:
        print(f"[Dataset] Using cached dataset '{fallback_path}' (reason: {exc}).")
        return pd.read_csv(fallback_path)


def clean_and_engineer_features(df):
    """Section 4: Clean missing values, compute 6 features, and print class balance."""
    df = df.copy()
    df["temp_range"] = df["temp_max"] - df["temp_min"]

    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=["landslide"]).reset_index(drop=True)
    df["landslide"] = df["landslide"].astype(int)

    print("\n[Features] Class balance (0 = No Landslide, 1 = Landslide):")
    print(df["landslide"].value_counts())
    return df
