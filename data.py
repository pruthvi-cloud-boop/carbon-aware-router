"""Carbon-intensity data: synthetic generator, CSV loader and latency defaults.

All intensities are in gCO2 per kWh, sampled hourly.

The synthetic regions are ARCHETYPES (hydro, coal+solar, wind-heavy, solar duck
curve ...), not real measurements. Use `load_long_csv` to plug in real data.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

# base: baseline intensity, peak: morning/evening demand bump, solar: midday dip,
# wind: amplitude of slow wind-driven swings, noise: hourly noise, tz: UTC offset (hours)
REGION_PROFILES: dict[str, dict[str, float]] = {
    "Nordic-Hydro":     dict(base=40,  peak=10, solar=0,   wind=8,   noise=2,  weekend=3,  tz=1),
    "India-West":       dict(base=650, peak=70, solar=130, wind=45,  noise=15, weekend=15, tz=5.5),
    "Germany-Mixed":    dict(base=380, peak=60, solar=120, wind=150, noise=15, weekend=40, tz=1),
    "California-Solar": dict(base=270, peak=80, solar=160, wind=30,  noise=10, weekend=15, tz=-8),
    "Australia-NSW":    dict(base=600, peak=55, solar=190, wind=60,  noise=15, weekend=20, tz=10),
}

# Rough round-trip latencies in ms between the archetype regions (order = REGION_PROFILES).
_LAT = np.array(
    [
        [10, 140, 30, 150, 280],
        [140, 10, 120, 230, 150],
        [30, 120, 10, 150, 270],
        [150, 230, 150, 10, 160],
        [280, 150, 270, 160, 10],
    ],
    dtype=float,
)
DEFAULT_LATENCY = pd.DataFrame(_LAT, index=list(REGION_PROFILES), columns=list(REGION_PROFILES))


def generate_synthetic(train_days: int = 90, eval_days: int = 7, seed: int = 42,
                       start: str = "2025-01-06") -> pd.DataFrame:
    """Hourly synthetic carbon intensity for each archetype region (wide DataFrame)."""
    hours = (train_days + eval_days) * 24
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=hours, freq="h")
    utc_hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    dow = idx.dayofweek.to_numpy()
    out = {}
    for name, p in REGION_PROFILES.items():
        local = (utc_hour + p["tz"]) % 24
        solar = np.clip(np.sin(np.pi * (local - 6) / 12), 0, None)
        evening = np.exp(-0.5 * ((local - 19) / 2.5) ** 2)
        morning = 0.5 * np.exp(-0.5 * ((local - 8) / 2.0) ** 2)
        # slow AR(1) "weather" process: windy spells lower intensity for days
        phi = 0.985
        eps = rng.normal(size=hours)
        z = np.zeros(hours)
        for i in range(1, hours):
            z[i] = phi * z[i - 1] + np.sqrt(1 - phi**2) * eps[i]
        val = (p["base"] + p["peak"] * (evening + morning) - p["solar"] * solar
               - p["wind"] * z - p["weekend"] * (dow >= 5)
               + rng.normal(scale=p["noise"], size=hours))
        out[name] = np.clip(val, 10, None)
    return pd.DataFrame(out, index=idx)


def long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Long format (timestamp, region, gco2_per_kwh) -> hourly wide DataFrame."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"timestamp", "region", "gco2_per_kwh"}
    if not need.issubset(df.columns):
        raise ValueError(f"CSV needs columns {sorted(need)}; found {list(df.columns)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
    wide = df.pivot_table(index="timestamp", columns="region", values="gco2_per_kwh", aggfunc="mean")
    wide = wide.sort_index().resample("h").mean().interpolate(limit=6).ffill().bfill()
    wide = wide.dropna(axis=1, how="any")
    if wide.shape[1] < 2:
        raise ValueError("Need at least 2 regions with usable data.")
    return wide.clip(lower=1.0)


def load_long_csv(file) -> pd.DataFrame:
    return long_to_wide(pd.read_csv(file))


def template_csv(n_days: int = 3) -> bytes:
    """A small example of the expected upload format."""
    wide = generate_synthetic(train_days=0, eval_days=n_days, seed=1)
    long = wide.reset_index(names="timestamp").melt("timestamp", var_name="region", value_name="gco2_per_kwh")
    buf = io.StringIO()
    long["gco2_per_kwh"] = long["gco2_per_kwh"].round(1)
    long.to_csv(buf, index=False)
    return buf.getvalue().encode()


def latency_for(regions: list[str]) -> pd.DataFrame:
    """Known archetypes get the default matrix, anything else gets 10 ms local / 120 ms remote."""
    mat = np.full((len(regions), len(regions)), 120.0)
    np.fill_diagonal(mat, 10.0)
    lat = pd.DataFrame(mat, index=regions, columns=regions)
    for a in regions:
        for b in regions:
            if a in DEFAULT_LATENCY.index and b in DEFAULT_LATENCY.columns:
                lat.loc[a, b] = DEFAULT_LATENCY.loc[a, b]
    return lat


def tz_for(regions: list[str]) -> list[float]:
    return [REGION_PROFILES.get(r, {}).get("tz", 0.0) for r in regions]


def split_train_eval(wide: pd.DataFrame, eval_days: int):
    n_eval = eval_days * 24
    if len(wide) < n_eval + 24 * 14:
        raise ValueError("Not enough history: need at least 14 days of training data plus the evaluation window.")
    return wide.iloc[:-n_eval], wide.iloc[-n_eval:]
