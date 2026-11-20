# Graph Wave Equation — Intraday (LEAN)

Same model as the daily version, sampled every `step_minutes` from 10:00 to 15:45, overnight returns excluded,
graph rebuilt every morning from the last `corr_days` of intraday residual returns. Forecast skill only (no orders).

    wave:  r(t+1) = a·r(t) − b·L·u(t) − m·u(t)
    heat:  r(t+1) =        − b·L·u(t) − m·u(t)
    ar:    r(t+1) = a·r(t)                         (own last return only, no graph: the control)

Parameters: `model` (wave / heat / ar), `step_minutes`, `trend_window`, `fit_steps`, `corr_days`, `k_neighbors`,
`start_year`, `start_month`, `end_year`. QuantConnect project: "Graph Wave Intraday".

## Results, 40 large caps, 2025, minute data (QuantConnect free plan, run 2026-11-19)

| Step | Model | Mean IC | t (over 236 days) | Fitted a |
|---|---|---|---|---|
| 15 min | wave | 0.0059 | 1.37 | −0.004 |
| 15 min | heat | −0.0098 | −2.10 | — |
| 5 min | wave | 0.0135 | 5.18 | −0.006 (positive on 34% of steps) |
| 5 min | heat | −0.0038 | −1.48 | — |
| 5 min | ar (no graph) | **0.0178** | **5.87** | −0.006 |

Reading: the only real signal is 5-minute short-term reversal (a < 0: a stock's residual move partly undoes itself
over the next 5 minutes). The graph terms add nothing: diffusion alone has no skill or negative skill, and adding them
to reversal (the wave model) lowers IC from 0.018 to 0.0135. The reversal signal also faded through the year
(Q1 IC 0.046, Q4 −0.002). Inertia a is negative, the opposite sign of wave-like propagation.

Synthetic check (planted wave a=.25, b=.15, m=.03): recovered a=.23, b=.14, m=.028; placebo IC ≈ 0.
