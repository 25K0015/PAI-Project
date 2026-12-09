"""Section 9: Tour Safety Advisor - forecast-based segment risk and best travel day."""

from datetime import datetime, timedelta
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from data_prep import FEATURE_COLS, RANDOM_STATE, ROUTE_POINTS
from eda_and_models import probability_to_risk

# Typical segment altitudes (m) used if Open-Elevation is offline
APPROX_ALTITUDES = {
    "Islamabad": 540, "Abbottabad": 1256, "Mansehra": 1088, "Besham": 745,
    "Chilas": 1265, "Jaglot": 1520, "Gilgit": 1500, "Hunza": 2438, "Skardu": 2228,
}


def _fetch_segment_window(lat, lon, fallback_alt, start_date, num_days=5):
    """Fetch 5-day forecast window with 6-day history from Open-Meteo, or offline fallback."""
    try:
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
                "past_days": 6,
                "forecast_days": 7,
                "timezone": "Asia/Karachi",
            },
            timeout=6,
        )
        w_resp.raise_for_status()
        daily = w_resp.json()["daily"]

        try:
            e_resp = requests.get(
                "https://api.open-elevation.com/api/v1/lookup",
                params={"locations": f"{lat:.4f},{lon:.4f}"},
                timeout=5,
            )
            alt = float(e_resp.json()["results"][0]["elevation"]) if e_resp.ok else fallback_alt
        except Exception:
            alt = fallback_alt

        dates = daily["time"]
        rain = [float(x or 0.0) for x in daily["precipitation_sum"]]
        rows = []
        start_idx = 6  # index 6 corresponds to today (after 6 past days)
        for offset in range(num_days):
            idx = min(start_idx + offset, len(dates) - 1)
            day_dt = (start_date + timedelta(days=offset)).strftime("%Y-%m-%d")
            rows.append({
                "date": day_dt,
                "rain_1day": round(rain[idx], 2),
                "rain_3day": round(sum(rain[max(0, idx - 2) : idx + 1]), 2),
                "rain_7day": round(sum(rain[max(0, idx - 6) : idx + 1]), 2),
                "altitude": round(alt, 1),
                "temp_range": round(float(daily["temperature_2m_max"][idx]) - float(daily["temperature_2m_min"][idx]), 2),
                "wind": round(float(daily["wind_speed_10m_max"][idx]), 2),
            })
        return rows, True
    except Exception:
        # Deterministic offline estimate if APIs are unreachable
        rng = np.random.default_rng(RANDOM_STATE + int((lat + lon) * 100))
        rows = []
        for offset in range(num_days):
            day_dt = (start_date + timedelta(days=offset)).strftime("%Y-%m-%d")
            r1 = float(rng.uniform(1.0, 26.0))
            r3 = r1 + float(rng.uniform(3.0, 32.0))
            r7 = r3 + float(rng.uniform(5.0, 40.0))
            rows.append({
                "date": day_dt,
                "rain_1day": round(r1, 2),
                "rain_3day": round(r3, 2),
                "rain_7day": round(r7, 2),
                "altitude": round(fallback_alt, 1),
                "temp_range": round(float(rng.uniform(9.5, 14.5)), 2),
                "wind": round(float(rng.uniform(14.0, 31.0)), 2),
            })
        return rows, False


def _plot_trip_predictions(day0_df, daily_avg, date, best_day, output_dir="images"):
    """Plot segment risk probabilities and 5-day travel advisor forecast."""
    os.makedirs(output_dir, exist_ok=True)
    risk_colors = {"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Segment-by-segment probability bar chart for requested date
    colors = [risk_colors[r] for r in day0_df["risk"]]
    y_pos = np.arange(len(day0_df))
    bars = ax1.barh(y_pos, day0_df["probability"], color=colors)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(day0_df["segment"])
    ax1.invert_yaxis()
    ax1.axvline(0.33, color="orange", linestyle="--", linewidth=1, label="Medium (0.33)")
    ax1.axvline(0.66, color="red", linestyle="--", linewidth=1, label="High (0.66)")
    ax1.set_xlim(0, 1.08)
    ax1.set_xlabel("Predicted Landslide Probability")
    ax1.set_title(f"Segment Risk Predictions ({date})")
    ax1.legend(loc="lower right", fontsize=8)
    for bar, risk in zip(bars, day0_df["risk"]):
        w = bar.get_width()
        ax1.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.2f} ({risk})", va="center", fontsize=8)

    # Right: 5-day forecast average risk across candidate travel days
    days = daily_avg.sort_index()
    day_colors = ["#2ca02c" if d == best_day else "#4c72b0" for d in days.index]
    bars2 = ax2.bar(days.index, days.values, color=day_colors)
    ax2.axhline(0.33, color="orange", linestyle="--", linewidth=1)
    ax2.axhline(0.66, color="red", linestyle="--", linewidth=1)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Average Route Probability")
    ax2.set_title(f"5-Day Travel Day Advisor (Best: {best_day})")
    ax2.tick_params(axis="x", rotation=20)
    ax2.bar_label(bars2, fmt="%.3f", padding=2, fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "trip_risk_predictions.png")
    plt.savefig(out_path, dpi=150)
    print(f"[Advisor] Saved trip prediction graphs to '{out_path}'.")


def plan_trip(route, date, model, scaler=None, output_dir="images"):
    """Section 9: Predict risk per route segment and recommend lowest-risk travel day."""
    start_dt = datetime.strptime(date, "%Y-%m-%d")
    segments = list(zip(route[:-1], route[1:]))
    all_records = []
    used_live_api = True

    for stop_a, stop_b in segments:
        lat_a, lon_a = ROUTE_POINTS[stop_a]
        lat_b, lon_b = ROUTE_POINTS[stop_b]
        mid_lat, mid_lon = (lat_a + lat_b) / 2, (lon_a + lon_b) / 2
        fallback_alt = (APPROX_ALTITUDES.get(stop_a, 1400) + APPROX_ALTITUDES.get(stop_b, 1400)) / 2

        window_rows, online = _fetch_segment_window(mid_lat, mid_lon, fallback_alt, start_dt, num_days=5)
        used_live_api = used_live_api and online
        for row in window_rows:
            row["segment"] = f"{stop_a} -> {stop_b}"
            all_records.append(row)

    if not used_live_api:
        print("\n[Advisor] Live forecast API unreachable; using offline weather estimates.")

    forecast_df = pd.DataFrame(all_records)
    X_pred = scaler.transform(forecast_df[FEATURE_COLS]) if scaler is not None else forecast_df[FEATURE_COLS]
    forecast_df["probability"] = model.predict_proba(X_pred)[:, 1]
    forecast_df["risk"] = forecast_df["probability"].apply(probability_to_risk)

    # Print segment-by-segment report for requested date
    day0_df = forecast_df[forecast_df["date"] == date][["segment", "altitude", "rain_7day", "probability", "risk"]].copy()
    day0_df["probability"] = day0_df["probability"].round(3)
    print(f"\n=== Segment Risk Report for {date} ===")
    print(day0_df.to_string(index=False))

    # Recommend the lowest-risk travel day over the 5-day window
    daily_avg = forecast_df.groupby("date")["probability"].mean().sort_values()
    best_day, best_prob = daily_avg.index[0], daily_avg.iloc[0]

    print("\n=== Tour Safety Advisor Summary ===")
    print(f"Route: {' -> '.join(route)}")
    print(f"Requested date ({date}) average risk: {probability_to_risk(daily_avg.loc[date])} (avg prob={daily_avg.loc[date]:.3f})")
    print(f"Recommended lowest-risk travel day: {best_day} ({probability_to_risk(best_prob)}, avg prob={best_prob:.3f})")
    print("Note: Always check official NHA / PDMA road advisories before departing.")
    _plot_trip_predictions(day0_df, daily_avg, date, best_day, output_dir=output_dir)
    return day0_df, best_day
