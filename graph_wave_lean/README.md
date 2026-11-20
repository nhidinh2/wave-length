# Cross-sectional graph wave equation (QuantConnect LEAN)

A side study to the order-book work in `ofi_research/`: instead of a wave response in one stock's
order flow, a damped wave equation across stocks on a correlation graph.

    wave:  r(t+1) = a·r(t) − b·L·u(t) − m·u(t)      (a = inertia, b = coupling, m = restoring)
    heat:  r(t+1) =        − b·L·u(t) − m·u(t)      (diffusion baseline)
    ar:    r(t+1) = a·r(t)                          (no-graph control, intraday only)

u = residual (market-removed) log price minus its EMA, r = residual return, L = normalized Laplacian of a
5-nearest-neighbour graph on rolling residual-return correlations. 40 large US stocks across 7 sectors.
Coefficients refit every step by pooled OLS on past data only; skill = cross-sectional IC.

| Folder | What |
|---|---|
| `daily/` | Daily version, 2015–2025 (`trade=0` skill only, `trade=1` trades) |
| `intraday/` | Minute data sampled every 5 or 15 min, 2025 |
| `tests/` | Local stand-in for the LEAN API + synthetic planted-wave and placebo checks |

## Result: negative

| Data | Model | IC | t |
|---|---|---|---|
| Daily 2015–2025 | wave | −0.002 | −0.47 |
| Daily 2015–2025 | heat | 0.000 | 0.03 |
| 15 min 2025 | wave / heat | 0.006 / −0.010 | 1.37 / −2.10 |
| 5 min 2025 | wave | 0.0135 | 5.18 |
| 5 min 2025 | heat | −0.004 | −1.48 |
| 5 min 2025 | **ar (no graph)** | **0.018** | **5.87** |

The only signal is 5-minute short-term reversal (fitted a < 0, the wrong sign for wave inertia), and it fades
through 2025. Graph coupling adds nothing at any horizon, and adding it to reversal lowers skill. Daily trading in
2025: −16.0%, Sharpe −1.54, $15k fees.

The code recovers planted parameters on synthetic data (a=.25, b=.15 → .23–.28, .14–.17) and finds nothing on
random walks. One bug caught that way: forecasting Δu of an EMA-detrended field is spuriously predictable even for
random walks (IC 0.21 on noise); the target must be the next return.

Run: paste `main.py` into a QuantConnect Python project (free plan works; it caps a backtest at 10,000 orders and one
node). Local checks: `python3 tests/run_wave.py tests daily/main.py`, `python3 tests/run_intraday.py tests intraday/main.py`.

Next idea: a sector or supply-chain graph instead of correlations, since a correlation graph mostly links stocks
that already move together at the same instant.
