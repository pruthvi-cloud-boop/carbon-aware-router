"""Workload generator + routing simulator.

Each request has: arrival hour, origin region, delay tolerance ("slack", hours), latency budget (ms)
and a flag saying whether a smaller/cheaper model is acceptable. A routing policy picks a
(region, hour) slot for it among the regions inside its latency budget and the hours
arrival .. arrival+slack, subject to per-region hourly capacity.
Carbon = energy (kWh) x ACTUAL grid intensity (gCO2/kWh) at the chosen region and hour.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POLICIES = {
    "round_robin": "Round-robin (carbon-blind)",
    "nearest": "Nearest region (carbon-blind)",
    "greedy_now": "Cleanest region now (spatial only)",
    "forecast_naive": "Forecast-aware: seasonal-naive forecast",
    "forecast_dl": "Forecast-aware: deep-learning forecast",
    "oracle": "Oracle: perfect forecast (upper bound)",
}


@dataclass
class WorkloadConfig:
    requests_per_hour: int = 120
    frac_interactive: float = 0.4   # slack 0h
    frac_flexible: float = 0.3      # slack up to slack_flexible hours
    slack_flexible: int = 4         # remaining requests are "batch"
    slack_batch: int = 12
    budget_interactive_ms: int = 200
    budget_flexible_ms: int = 500
    budget_batch_ms: int = 2000
    frac_small_ok: float = 0.4      # share of requests that may use the small model


@dataclass
class SimConfig:
    capacity_mult: float = 4.0      # per-region hourly capacity = mult * mean load / n_regions
    reserve_frac: float = 0.3       # share of each future slot kept free for requests arriving then
    energy_large_wh: float = 0.30   # PLACEHOLDERS: measure with CodeCarbon / Zeus for real numbers
    energy_small_wh: float = 0.05
    transfer_wh: float = 0.02       # extra energy when a request is served outside its origin region
    dynamic_model: bool = False     # use the small model when the grid is dirty (if request allows)
    dynamic_percentile: float = 70.0
    delay_penalty: float = 2.0      # gCO2/kWh "cost" per hour of delay (avoids pointless waiting)


def generate_workload(cfg: WorkloadConfig, T: int, tz_offsets: list[float], seed: int,
                      start_hour_utc: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    R = len(tz_offsets)
    utc = (start_hour_utc + np.arange(T)) % 24
    local = (utc[:, None] + np.asarray(tz_offsets)[None, :]) % 24          # (T, R)
    diurnal = 1 + 0.6 * np.sin(2 * np.pi * (local - 8) / 24)
    counts = rng.poisson(cfg.requests_per_hour / R * diurnal)              # (T, R)
    arrival = np.repeat(np.repeat(np.arange(T)[:, None], R, 1).ravel(), counts.ravel())
    origin = np.repeat(np.repeat(np.arange(R)[None, :], T, 0).ravel(), counts.ravel())
    n = len(arrival)
    u = rng.random(n)
    cls = np.where(u < cfg.frac_interactive, 0,
                   np.where(u < cfg.frac_interactive + cfg.frac_flexible, 1, 2))
    slack = np.where(cls == 0, 0,
                     np.where(cls == 1, rng.integers(0, cfg.slack_flexible + 1, n),
                              rng.integers(0, cfg.slack_batch + 1, n)))
    budget = np.array([cfg.budget_interactive_ms, cfg.budget_flexible_ms, cfg.budget_batch_ms])[cls]
    return dict(arrival=arrival, origin=origin, cls=cls, slack=np.minimum(slack, 24), budget=budget,
                tolerant=rng.random(n) < cfg.frac_small_ok)


def simulate(policy: str, wl: dict, actual: np.ndarray, forecasts: dict[str, np.ndarray],
             lat: np.ndarray, cfg: SimConfig, regions: list[str]) -> dict:
    """actual: (R, T) true intensities during the eval window. forecasts: name -> (R, T, H)."""
    R, T = actual.shape
    N = len(wl["arrival"])
    cap_per = max(1, int(np.ceil(cfg.capacity_mult * N / T / R)))
    cap = np.full((R, T), cap_per, dtype=np.int32)
    cap_future = np.floor(cap * (1 - cfg.reserve_frac)).astype(np.int32)  # limit for delayed jobs
    used = np.zeros((R, T), dtype=np.int32)
    thresh = np.percentile(actual, cfg.dynamic_percentile)
    F = {"forecast_dl": forecasts.get("dl"), "forecast_naive": forecasts.get("naive")}

    ok_cache: dict[tuple[int, int], np.ndarray] = {}

    def candidates(o: int, budget: int) -> np.ndarray:
        key = (o, budget)
        if key not in ok_cache:
            ok = np.where(lat[o] <= budget)[0]
            ok_cache[key] = ok if len(ok) else np.array([int(np.argmin(lat[o]))])
        return ok_cache[key]

    reg = np.empty(N, dtype=np.int32); slot = np.empty(N, dtype=np.int32)
    small = np.zeros(N, dtype=bool); energy = np.empty(N); carbon = np.empty(N)
    overflow = 0
    rr = 0
    arr, org, slk, bud, tol = (wl[k] for k in ("arrival", "origin", "slack", "budget", "tolerant"))
    order = np.lexsort((slk, arr))  # by arrival hour, least flexible first within the hour

    for i in order:
        t0, o = int(arr[i]), int(org[i])
        ok = candidates(o, int(bud[i]))
        K = 1
        if policy == "round_robin":
            S = ((np.arange(len(ok)) - rr) % len(ok)).astype(float)[:, None]
            rr += 1
        elif policy == "nearest":
            S = lat[o, ok].astype(float)[:, None]
        elif policy == "greedy_now":
            S = actual[ok, t0].astype(float)[:, None]
        else:
            K = min(int(slk[i]), T - 1 - t0) + 1
            S = np.empty((len(ok), K))
            S[:, 0] = actual[ok, t0]           # the present is known exactly
            if K > 1:
                if policy == "oracle":
                    S[:, 1:] = actual[ok, t0 + 1: t0 + K]
                else:
                    S[:, 1:] = F[policy][ok, t0, : K - 1]
            S += cfg.delay_penalty * np.arange(K)[None, :]
        limit = np.concatenate([cap[ok, t0:t0 + 1], cap_future[ok, t0 + 1:t0 + K]], axis=1)
        free = (limit - used[ok, t0:t0 + K]) > 0
        S2 = np.where(free, S, np.inf)
        j = int(np.argmin(S2))
        if np.isfinite(S2.flat[j]):
            a, k = divmod(j, K)
            r = int(ok[a])
        else:  # everything full: overflow to the nearest region now
            overflow += 1
            r, k = int(ok[np.argmin(lat[o, ok])]), 0
        t = t0 + k
        used[r, t] += 1
        use_small = cfg.dynamic_model and tol[i] and actual[r, t] > thresh
        e = cfg.energy_small_wh if use_small else cfg.energy_large_wh
        if r != o:
            e += cfg.transfer_wh
        reg[i], slot[i], small[i], energy[i] = r, t, use_small, e
        carbon[i] = e / 1000.0 * actual[r, t]

    delay = slot - arr
    latency = lat[org, reg]
    hourly = np.zeros(T)
    np.add.at(hourly, slot, carbon)
    region_share = np.bincount(reg, minlength=R) / N
    metrics = {
        "Total gCO2": carbon.sum(),
        "gCO2 / 1k requests": carbon.sum() / N * 1000,
        "Energy (kWh)": energy.sum() / 1000,
        "Avg intensity served (g/kWh)": carbon.sum() / (energy.sum() / 1000),
        "Mean delay (h)": delay.mean(),
        "P95 delay (h)": float(np.percentile(delay, 95)),
        "Mean latency (ms)": latency.mean(),
        "Delayed (%)": 100 * (delay > 0).mean(),
        "Moved region (%)": 100 * (reg != org).mean(),
        "Small model (%)": 100 * small.mean(),
        "Latency SLA violations": int((latency > bud).sum()),
        "Capacity overflows": overflow,
    }
    return dict(metrics=metrics, hourly=hourly, region_share=region_share, delay=delay,
                regions=regions, capacity_per_region_hour=cap_per)


def run_all(wl, actual, forecasts, lat, cfg, regions, policies=None):
    return {p: simulate(p, wl, actual, forecasts, lat, cfg, regions) for p in (policies or POLICIES)}
