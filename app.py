"""Streamlit app: carbon-aware inference routing with deep-learning carbon forecasts."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from carbonroute import forecast as fc
from carbonroute.data import (REGION_PROFILES, generate_synthetic, latency_for, load_long_csv,
                              split_train_eval, template_csv, tz_for)
from carbonroute.sdk_client import fetch_history
from carbonroute.simulator import POLICIES, SimConfig, WorkloadConfig, generate_workload, run_all

st.set_page_config(page_title="CarbonRoute", page_icon="🌱", layout="wide")
st.title("🌱 CarbonRoute: carbon-aware inference routing")
st.caption("Route (and optionally delay) model-inference requests to the cleanest region and hour, "
           "using a deep-learning carbon-intensity forecaster. Everything runs locally as a simulation.")

# ----------------------------------------------------------------------------- sidebar
sb = st.sidebar
sb.header("1 · Carbon data")
source = sb.radio("Source", ["Synthetic (demo)", "Upload CSV", "Carbon Aware SDK (experimental)"])
train_days = sb.slider("Training history (days)", 30, 180, 90, 10)
eval_days = sb.slider("Evaluation window (days)", 3, 14, 7)
seed = sb.number_input("Random seed", 0, 9999, 42)

uploaded, sdk_url, sdk_locs = None, "", ""
chosen_regions = None
if source == "Synthetic (demo)":
    chosen_regions = sb.multiselect(
        "Regions", list(REGION_PROFILES),
        default=[r for r in REGION_PROFILES if r != "Nordic-Hydro"],
        help="Adding the always-clean Nordic-Hydro archetype makes spatial routing dominate.")
elif source == "Upload CSV":
    uploaded = sb.file_uploader("Hourly CSV: timestamp, region, gco2_per_kwh", type="csv")
    sb.download_button("Download CSV template", template_csv(), "carbon_template.csv", "text/csv")
else:
    sdk_url = sb.text_input("SDK WebAPI base URL", "http://localhost:5073")
    sdk_locs = sb.text_input("Locations (comma-separated)", "eastus,westeurope")

sb.header("2 · Forecaster")
kind = sb.radio("Deep-learning model", ["DLinear", "LSTM"], horizontal=True)
epochs = sb.slider("Epochs", 5, 60, 25, 5)

sb.header("3 · Workload")
rph = sb.slider("Requests per hour (all regions)", 20, 400, 120, 20)
f_int = sb.slider("Interactive share (no delay allowed)", 0.0, 1.0, 0.4, 0.05)
f_flex = sb.slider("Flexible share", 0.0, 1.0 - f_int, min(0.3, 1.0 - f_int), 0.05)
sb.caption(f"Batch share = {1 - f_int - f_flex:.0%}")
slack_flex = sb.slider("Flexible: max delay (h)", 1, 12, 4)
slack_batch = sb.slider("Batch: max delay (h)", 1, 24, 12)

sb.header("4 · System")
cap_mult = sb.slider("Capacity headroom (× mean load)", 1.0, 8.0, 4.0, 0.5,
                     help="Per-region hourly capacity = headroom × mean load ÷ regions.")
reserve = sb.slider("Capacity reserved for on-time traffic", 0.0, 0.8, 0.3, 0.1)
e_large = sb.number_input("Large model energy (Wh/request)", 0.001, 10.0, 0.30, format="%.3f")
e_small = sb.number_input("Small model energy (Wh/request)", 0.001, 10.0, 0.05, format="%.3f")
e_xfer = sb.number_input("Cross-region transfer energy (Wh)", 0.0, 1.0, 0.02, format="%.3f")
dyn = sb.checkbox("Dynamic model selection (use small model when grid is dirty)")
dyn_pct = sb.slider("'Dirty' = above this percentile", 50, 95, 70) if dyn else 70
delay_pen = sb.slider("Delay penalty (gCO₂/kWh per hour)", 0.0, 20.0, 2.0, 0.5)
run = sb.button("▶ Run experiment", type="primary", width="stretch")


# ----------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def cached_synthetic(train_d, eval_d, seed_):
    return generate_synthetic(train_d, eval_d, seed_)


@st.cache_data(show_spinner=False)
def cached_forecast(values, train_hours, kind_, epochs_, seed_):
    return fc.fit_and_forecast(values, train_hours, kind_, epochs_, seed_)


def load_data() -> pd.DataFrame:
    if source == "Synthetic (demo)":
        if len(chosen_regions or []) < 2:
            raise ValueError("Pick at least 2 regions.")
        return cached_synthetic(train_days, eval_days, int(seed))[chosen_regions]
    if source == "Upload CSV":
        if uploaded is None:
            raise ValueError("Upload a CSV first (or download the template from the sidebar).")
        return load_long_csv(uploaded)
    locs = [x.strip() for x in sdk_locs.split(",") if x.strip()]
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return fetch_history(sdk_url, locs, end - timedelta(days=train_days + eval_days), end)


# ----------------------------------------------------------------------------- run
if run:
    try:
        wide = load_data()
        train_df, eval_df = split_train_eval(wide, eval_days)
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        st.stop()

    regions = list(wide.columns)
    values = wide.to_numpy(dtype=np.float64)
    train_hours = len(train_df)
    with st.spinner(f"Training {kind} on {train_days} days × {len(regions)} regions ..."):
        F_dl, hist = cached_forecast(values, train_hours, kind, epochs, int(seed))
    forecasts = {"dl": F_dl, "naive": fc.seasonal_naive(values, train_hours),
                 "oracle": fc.oracle_forecast(values, train_hours)}
    fmetrics = fc.evaluate(values, train_hours, forecasts)

    wcfg = WorkloadConfig(requests_per_hour=rph, frac_interactive=f_int, frac_flexible=f_flex,
                          slack_flexible=slack_flex, slack_batch=slack_batch)
    scfg = SimConfig(capacity_mult=cap_mult, reserve_frac=reserve, energy_large_wh=e_large,
                     energy_small_wh=e_small, transfer_wh=e_xfer, dynamic_model=dyn,
                     dynamic_percentile=dyn_pct, delay_penalty=delay_pen)
    T_eval = len(eval_df)
    st.session_state["lat_default"] = latency_for(regions)
    st.session_state["pending"] = dict(
        wide=wide, regions=regions, values=values, train_hours=train_hours, forecasts=forecasts,
        fmetrics=fmetrics, hist=hist, wcfg=wcfg, scfg=scfg, T_eval=T_eval, seed=int(seed),
        kind=kind, eval_start_hour=int(eval_df.index[0].hour))

if "pending" not in st.session_state:
    st.info("👈 Choose a data source and settings in the sidebar, then press **Run experiment**.")
    with st.expander("How it works", expanded=True):
        st.markdown(
            "1. **Carbon data**: hourly gCO₂/kWh per region (synthetic archetypes, your CSV, or a Carbon Aware SDK).\n"
            "2. **Deep-learning forecaster**: DLinear or LSTM predicts the next 24 h of intensity per region.\n"
            "3. **Workload**: requests with different delay tolerance, latency budgets and an optional small-model fallback.\n"
            "4. **Routers**: round-robin, nearest, cleanest-now, forecast-aware (naive vs deep learning) and a perfect-foresight oracle.\n"
            "5. **Score**: carbon = energy × the *actual* grid intensity where and when the request ran."
        )
    st.stop()

P = st.session_state["pending"]
regions = P["regions"]

# Latency matrix is editable and the simulation re-runs when it changes.
with st.expander("Region-to-region latency (ms) — editable"):
    lat_df = st.data_editor(latency_for(regions), key="lat_editor_" + "|".join(regions))
lat = lat_df.to_numpy(dtype=float)

with st.spinner("Simulating routing policies ..."):
    wl = generate_workload(P["wcfg"], P["T_eval"], tz_for(regions), P["seed"] + 1, P["eval_start_hour"])
    actual = P["values"][P["train_hours"]:].T
    results = run_all(wl, actual, P["forecasts"], lat, P["scfg"], regions)

names = POLICIES
base = results["round_robin"]["metrics"]["gCO2 / 1k requests"]
rows = []
for k, r in results.items():
    m = dict(r["metrics"])
    m["Savings vs round-robin (%)"] = 100 * (1 - m["gCO2 / 1k requests"] / base)
    rows.append({"Policy": names[k], **m})
table = pd.DataFrame(rows).set_index("Policy")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Results", "🔮 Forecaster", "🌍 Carbon data", "ℹ️ Notes"])

with tab1:
    n_req = len(wl["arrival"])
    c = st.columns(4)
    realistic = table["Savings vs round-robin (%)"].drop(names["oracle"])
    best, best_save = realistic.idxmax(), realistic.max()
    dl = results["forecast_dl"]["metrics"]
    c[0].metric("Requests simulated", f"{n_req:,}")
    c[1].metric("Round-robin gCO₂/1k req", f"{base:,.1f}")
    c[2].metric("DL-forecast gCO₂/1k req", f"{dl['gCO2 / 1k requests']:,.1f}",
                f"{-table.loc[names['forecast_dl'], 'Savings vs round-robin (%)']:.1f}%", delta_color="inverse")
    c[3].metric("Best realistic policy saves", f"{best_save:.1f}%", help=f"{best} (vs round-robin)")

    fig = px.bar(table.reset_index(), x="Policy", y="gCO2 / 1k requests", color="Policy", text_auto=".1f",
                 title="Carbon per 1,000 requests (lower is better)")
    fig.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(fig, width="stretch")

    st.dataframe(table.style.format("{:,.2f}"), width="stretch")
    st.download_button("Download results CSV", table.to_csv().encode(), "results.csv", "text/csv")

    colA, colB = st.columns(2)
    with colA:
        cum = pd.DataFrame({names[k]: np.cumsum(r["hourly"]) for k, r in results.items()})
        st.plotly_chart(px.line(cum, title="Cumulative gCO₂ over the evaluation window",
                                labels={"index": "hour", "value": "gCO₂"}), width="stretch")
    with colB:
        share = pd.DataFrame({names[k]: r["region_share"] for k, r in results.items()}, index=regions).T
        share = (share * 100).reset_index(names="Policy").melt("Policy", var_name="Region", value_name="% of requests")
        st.plotly_chart(px.bar(share, x="Policy", y="% of requests", color="Region",
                               title="Where requests were served"), width="stretch")

with tab2:
    st.subheader(f"{P['kind']} forecaster")
    h = P["hist"]
    m = P["fmetrics"]
    a, b, c3 = st.columns(3)
    a.metric(f"{P['kind']} MAE (g/kWh)", f"{m['dl']['overall']:.1f}")
    b.metric("Seasonal-naive MAE", f"{m['naive']['overall']:.1f}")
    c3.metric("Model parameters", f"{h['n_params']:,}")
    st.plotly_chart(px.line(pd.DataFrame({"train": h["train"], "validation": h["val"]}),
                            title="Training curve (L1 loss on z-scored data)",
                            labels={"index": "epoch", "value": "L1 loss"}), width="stretch")
    hz = pd.DataFrame({f"{P['kind']}": m["dl"]["by_horizon"], "Seasonal naive": m["naive"]["by_horizon"]},
                      index=np.arange(1, fc.H + 1))
    st.plotly_chart(px.line(hz, title="Forecast error by horizon (hours ahead)",
                            labels={"index": "hours ahead", "value": "MAE (gCO₂/kWh)"}), width="stretch")

    st.markdown("**Inspect a single forecast**")
    r_name = st.selectbox("Region", regions)
    ri = regions.index(r_name)
    i = st.slider("Forecast issued at evaluation hour", 0, P["T_eval"] - 1, min(48, P["T_eval"] - 1))
    t0 = P["train_hours"] + i
    vals = P["values"][:, ri]
    past_x = np.arange(-47, 1)
    fut_n = min(fc.H, len(vals) - 1 - t0)
    fig = go.Figure()
    fig.add_scatter(x=past_x, y=vals[t0 - 47: t0 + 1], name="observed (past)")
    fig.add_scatter(x=np.arange(1, fut_n + 1), y=vals[t0 + 1: t0 + 1 + fut_n], name="actual (future)")
    fig.add_scatter(x=np.arange(1, fc.H + 1), y=P["forecasts"]["dl"][ri, i], name=P["kind"] + " forecast",
                    line=dict(dash="dash"))
    fig.add_scatter(x=np.arange(1, fc.H + 1), y=P["forecasts"]["naive"][ri, i], name="seasonal naive",
                    line=dict(dash="dot"))
    fig.update_layout(xaxis_title="hours relative to forecast time", yaxis_title="gCO₂/kWh")
    st.plotly_chart(fig, width="stretch")

with tab3:
    wide = P["wide"]
    st.plotly_chart(px.line(wide.iloc[P["train_hours"]:], title="Carbon intensity during the evaluation window",
                            labels={"value": "gCO₂/kWh", "index": "time", "variable": "region"}),
                    width="stretch")
    prof = wide.groupby(wide.index.hour).mean()
    st.plotly_chart(px.imshow(prof.T, aspect="auto", color_continuous_scale="RdYlGn_r",
                              labels=dict(x="hour of day (UTC)", y="region", color="gCO₂/kWh"),
                              title="Average intensity by hour of day"), width="stretch")

with tab4:
    st.markdown(
        """
**What is being simulated**
- Each request may be served in any region within its latency budget and, if it tolerates delay, in any hour up to its slack.
- Per-region hourly capacity is limited; delayed requests may only use part of a future hour's capacity (the "reserved" share is kept for on-time traffic).
- Forecast-aware routers know the current intensity exactly and use the model's forecast for future hours.
- Carbon is always computed from the **actual** intensity, so forecast errors are penalised.

**Caveats (read before quoting numbers)**
- The default data is synthetic. Savings on real grids will differ. Upload real data to test properly.
- Energy per request is a placeholder. Measure your own models with CodeCarbon or Zeus.
- Latencies are rough defaults. Edit the matrix above.
- Average (not marginal) intensity is used. Average intensity is not the same as the emissions caused by extra load.
- Greedy sequential assignment under tight capacity can make even a perfect-foresight router worse than a simpler one.
        """
    )
