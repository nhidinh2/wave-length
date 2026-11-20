"""Run graph_wave/main.py on synthetic markets: planted damped wave vs pure noise."""
import sys, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); import AlgorithmImports as AI
spec = importlib.util.spec_from_file_location("main", sys.argv[2])
main = importlib.util.module_from_spec(spec); spec.loader.exec_module(main)
tick = main.GraphWaveAlpha.TICKERS
n, T = len(tick), 2300
sector = np.repeat(np.arange(7), [9, 7, 5, 6, 5, 5, 3])

def market(planted, seed=3, a=0.25, b=0.15, m=0.03):
    rng = np.random.default_rng(seed)
    W = (sector[:, None] == sector[None, :]).astype(float); np.fill_diagonal(W, 0)
    d = W.sum(1); L = np.eye(n) - W / np.sqrt(np.outer(d, d))
    u = np.zeros((T, n))
    for t in range(1, T - 1):
        shock = 0.010 * rng.standard_normal(n) + 0.006 * rng.standard_normal(7)[sector]
        if planted:
            u[t + 1] = u[t] + a * (u[t] - u[t - 1]) - b * L @ u[t] - m * u[t] + shock
        else:
            u[t + 1] = u[t] + shock          # random walks: nothing to find
    mkt = np.cumsum(rng.normal(0.0003, 0.01, T))
    dates = pd.bdate_range("2015-01-01", periods=T)
    px = pd.DataFrame(100 * np.exp(mkt[:, None] + u), index=dates, columns=tick)
    px["SPY"] = 100 * np.exp(mkt)
    return px

def run(px, model):
    AI.QCAlgorithm.PRICES = px
    AI.QCAlgorithm.PARAMS = {"model": model, "trade": "1"}
    algo = main.GraphWaveAlpha()
    start = 126 + 252 + 60 + 10
    algo._i = start
    algo.initialize()
    eq, prev_week = [], None
    for i in range(start, T):
        algo._i = i
        wk = px.index[i].isocalendar()[1]
        if wk != prev_week:
            for fn in algo._scheduled: fn()
            prev_week = wk
        algo.on_data(AI.Slice({algo._syms[t]: px[t].iloc[i] for t in tick}))
        eq.append(algo.portfolio.total_portfolio_value)
    eq = pd.Series(eq)
    r = eq.pct_change().dropna()
    ic = np.array(algo.ic)
    return dict(sharpe=r.mean() / r.std() * np.sqrt(252), ret=eq.iloc[-1] / eq.iloc[0] - 1,
                ic=ic.mean(), ic_t=ic.mean() / ic.std() * np.sqrt(len(ic)), coef=algo._fit(*[x.iloc[-(algo.fit_window + 1):].to_numpy() for x in algo._field(algo.closes)]))

for name, planted in [("planted wave (a=.25, b=.15, m=.03)", True), ("pure noise (placebo)", False)]:
    px = market(planted)
    print(f"\n== {name}")
    for model in ["wave", "heat"]:
        res = run(px, model)
        print(f"  {model:4s}  IC {res['ic']:.3f} (t={res['ic_t']:5.1f})  Sharpe {res['sharpe']:5.2f}  "
              f"total ret {res['ret']:7.1%}  last fit {np.round(res['coef'], 3)}")
