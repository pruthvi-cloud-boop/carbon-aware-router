# 🌱 CarbonRoute: carbon-aware inference routing with deep learning

A self-contained Streamlit project that simulates **routing (and delaying) ML-inference requests to the
cleanest region and hour**, using a **deep-learning carbon-intensity forecaster** (DLinear or LSTM, PyTorch).

It compares six routers on the same workload:

| Router | Idea |
|---|---|
| Round-robin | carbon-blind baseline |
| Nearest region | carbon-blind, lowest latency |
| Cleanest region now | spatial routing using current intensity |
| Forecast-aware (seasonal naive) | spatial + temporal shifting, "same hour yesterday" forecast |
| **Forecast-aware (deep learning)** | spatial + temporal shifting with DLinear/LSTM forecasts |
| Oracle | perfect foresight (upper bound) |

Carbon is always scored with the **actual** grid intensity, so forecast errors cost you.

## Quick start

```bash
git clone <your-repo-url> && cd carbon-aware-router
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then press **Run experiment** in the sidebar. No API keys or data downloads are needed: the demo uses a
synthetic generator.

CPU-only machines: to avoid the large CUDA build of PyTorch, run
`pip install torch --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.

### Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo.
2. On https://share.streamlit.io choose the repo and set the main file to `app.py`.
3. Deploy. The first build takes a few minutes because of PyTorch.

## Project layout

```
app.py                    Streamlit UI
carbonroute/
  data.py                 synthetic regions, CSV loader, latency defaults
  forecast.py             DLinear + LSTM forecasters, seasonal-naive & oracle baselines, metrics
  simulator.py            workload generator + routing policies + carbon accounting
  sdk_client.py           EXPERIMENTAL client for a self-hosted Carbon Aware SDK WebAPI
tests/test_smoke.py       pytest smoke tests  (run: pytest -q)
```

## Using real data

Upload a CSV with hourly rows: `timestamp,region,gco2_per_kwh` (a template is downloadable in the app).
You need at least 14 days of history plus the evaluation window. Unknown region names get default
latencies (10 ms local / 120 ms remote), which you can edit in the app.

Sources of real intensity data: ElectricityMaps, WattTime, or the
[Green Software Foundation Carbon Aware SDK](https://github.com/Green-Software-Foundation/carbon-aware-sdk)
(its WebAPI can be queried through `carbonroute/sdk_client.py`; that client is untested against a live server).

## How it works

1. **Forecaster.** One pooled model per run maps the previous 72 h of z-scored intensity to the next 24 h and
   is trained with L1 loss on the training days only. Evaluation days are never seen in training.
2. **Workload.** Poisson arrivals with a daily cycle per origin region. Three classes: interactive (no delay),
   flexible (delay ≤ N h) and batch (delay ≤ M h), each with a latency budget. A share of requests may use a
   small model.
3. **Routing.** For each request the router scores every (region within latency budget × hour within slack)
   slot, adds a small delay penalty, and picks the best slot with free capacity. Delayed requests may use only
   part of a future hour's capacity so that on-time traffic is not starved.
4. **Accounting.** `gCO2 = energy_kWh × actual_intensity(region, hour)`, plus optional extra energy for
   cross-region transfer.

## Caveats

- Default data is **synthetic**; reported savings are illustrative, not predictions for real grids.
- Per-request energy values are **placeholders**. Measure your models with CodeCarbon or Zeus and enter them.
- Average (not marginal) intensity is used.
- With the always-clean `Nordic-Hydro` archetype included, spatial routing dominates and forecasting adds little.
  Remove it (the default) to see temporal shifting matter.
- Under tight capacity, a greedy sequential router can lose to simpler policies even with perfect foresight.

## Ideas to extend

- Replace the greedy router with a deep-RL agent (PPO/DQN) whose state is intensity, queue length and latency.
- Replace placeholder energies with measured CodeCarbon/Zeus numbers from real model servers.
- Add forecast uncertainty (quantile loss) and route on the upper bound to be risk-averse.
- Train per-region models, or add weather features.

## License
MIT
