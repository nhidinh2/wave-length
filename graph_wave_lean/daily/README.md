# Graph Wave Equation Alpha (LEAN)

A damped wave equation on a stock-correlation graph, tested against a diffusion (heat-equation) baseline.

**Model.** u = each stock's residual (market-removed) log price minus its own 20-day EMA; r = its residual daily return.
L is the normalized Laplacian of a 5-nearest-neighbour graph on 126-day residual-return correlations, rebuilt weekly.

    wave:  r(t+1) = a·r(t) − b·L·u(t) − m·u(t) + noise      a = 1 − γ (inertia), b = c² (coupling)
    heat:  r(t+1) =        − b·L·u(t) − m·u(t) + noise      same model without inertia

a, b, m are refit every day by pooled OLS on the past 252 days. Each day the book is market-neutral,
weights proportional to the demeaned forecast, gross exposure 1.0. Daily orders fill at the next open.

**The research question:** does the inertia term a carry real information beyond diffusion?
Run both versions; compare the logged mean daily IC (and its t-stat), the fitted a over time, and net Sharpe.

## Run on QuantConnect (free plan works: daily data)
New Algorithm → Python → paste `main.py` → Backtest. Then set the parameter `model` to `heat` and backtest again.

## Synthetic check (run before delivery, using a local stand-in for the LEAN API)
| Synthetic market | Model | Mean daily IC (t) | Fitted coefficients |
|---|---|---|---|
| Planted wave, a=.25 b=.15 m=.03 | wave | 0.289 (77) | a=.28 b=.17 m=.02 |
| Planted wave | heat | 0.140 (41) | b=.13 m=−.03 |
| Pure random walks (placebo) | wave | −0.003 (−0.6) | ≈ 0 |
| Pure random walks (placebo) | heat | −0.002 (−0.4) | ≈ 0 |

This shows the code recovers the dynamics when they exist and finds nothing when they don't.
It says nothing about real markets. On the placebo, daily full rebalancing lost ~2 Sharpe to costs:
real-data results will hinge on turnover.

## Real-data results (QuantConnect cloud, 40 large caps, daily, run 2026-11-19)
Project "Graph Wave Equation Alpha" in your QuantConnect account. Parameters: `model` (wave/heat),
`trade` (0 = forecast skill only, 1 = also trade), `start_year`, `end_year`.

| Run | Mean daily IC (t) | Fitted coefficients (mean) |
|---|---|---|
| wave, skill only, 2015-2025 | -0.0024 (-0.47) | a = 0.004 (positive 62% of days), b = 0.011, m = -0.002 |
| heat, skill only, 2015-2025 | 0.0002 (0.03) | b = 0.011, m = -0.003 |
| wave, trading, 2025 | -0.0157 (-0.92) | a = -0.014 |

Trading 2025: -16.0% return, Sharpe -1.54, max drawdown 18.2%, 9,307 orders, $15.2k fees, 65% daily turnover.
No year in 2015-2025 had |t| above 1.5 for either model. At daily resolution on this universe, neither the
inertia term nor graph diffusion forecasts next-day residual returns.

## Next steps
- Turnover control: trade only when the target weight moves more than a threshold, or smooth forecasts.
- Graph choice: correlation kNN vs. GICS sectors vs. supply-chain links.
- Minute data (free plan) with a 5- or 30-minute step, where propagation through the graph should be faster.
