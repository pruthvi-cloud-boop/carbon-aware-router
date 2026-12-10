"""EXPERIMENTAL client for a self-hosted Green Software Foundation Carbon Aware SDK WebAPI.

Run the SDK WebAPI yourself (see https://github.com/Green-Software-Foundation/carbon-aware-sdk),
then point `base_url` at it. Endpoint/field names follow the SDK's v1 API
(`GET /emissions/bylocation` -> [{location, time, rating, duration}]). This module has NOT been
tested against a live server in this repo, so treat it as a starting point. Historical data
availability depends on the data source you configured (WattTime, ElectricityMaps, JSON).
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import requests

from .data import long_to_wide


def fetch_history(base_url: str, locations: list[str], start: datetime, end: datetime,
                  timeout: int = 60) -> pd.DataFrame:
    rows = []
    for loc in locations:
        resp = requests.get(
            f"{base_url.rstrip('/')}/emissions/bylocation",
            params={"location": loc, "time": start.isoformat(), "toTime": end.isoformat()},
            timeout=timeout,
        )
        resp.raise_for_status()
        for item in resp.json():
            rows.append((item["time"], loc, float(item["rating"])))
    if not rows:
        raise ValueError("SDK returned no data for the requested locations/time range.")
    return long_to_wide(pd.DataFrame(rows, columns=["timestamp", "region", "gco2_per_kwh"]))
