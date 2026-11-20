import sys, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); import AlgorithmImports as AI
spec = importlib.util.spec_from_file_location("main", sys.argv[2])
main = importlib.util.module_from_spec(spec); spec.loader.exec_module(main)
tick = main.GraphWaveIntraday.TICKERS
n = len(tick); sector = np.repeat(np.arange(7), [9, 7, 5, 6, 5, 5, 3])
days = pd.bdate_range("2025-01-01", periods=60)
times = [d + pd.Timedelta(minutes=600 + 15 * k) for d in days for k in range(24)]   # 10:00..15:45

def market(planted, seed=5, a=0.25, b=0.15, m=0.03):
    rng = np.random.default_rng(seed)
    W = (sector[:, None] == sector[None, :]).astype(float); np.fill_diagonal(W, 0)
    d = W.sum(1); L = np.eye(n) - W / np.sqrt(np.outer(d, d))
    T = len(times); u = np.zeros((T, n))
    for t in range(1, T - 1):
        shock = 0.002 * rng.standard_normal(n) + 0.0012 * rng.standard_normal(7)[sector]
        if t % 24 == 0:
            shock = shock * 3                                   # overnight gap: bigger, no dynamics
            u[t + 1] = u[t] + shock
        elif planted:
            u[t + 1] = u[t] + a * (u[t] - u[t - 1]) - b * L @ u[t] - m * u[t] + shock
        else:
            u[t + 1] = u[t] + shock
    mkt = np.cumsum(rng.normal(0, 0.002, T))
    px = pd.DataFrame(100 * np.exp(mkt[:, None] + u), index=pd.DatetimeIndex(times), columns=tick)
    px["SPY"] = 100 * np.exp(mkt)
    return px

def run(px, model):
    AI.QCAlgorithm.PRICES = px
    AI.QCAlgorithm.PARAMS = {"model": model}
    algo = main.GraphWaveIntraday(); algo.initialize()
    graph_fn = [fn for r, fn in algo._sched_rules if r[0] == "at"][0]
    step_fn = [fn for r, fn in algo._sched_rules if r[0] == "every"][0]
    prev = None
    for i in range(len(px)):
        algo._i = i
        if px.index[i].date() != prev:
            graph_fn(); prev = px.index[i].date()
        step_fn()
    algo.on_end_of_algorithm()
    return [l for l in algo._logs if "RESULT" in l and "Q" not in l.split("]")[1][:8]]

for name, planted in [("planted", True), ("placebo", False)]:
    px = market(planted)
    for model in ["wave", "heat"]:
        print(name, model, *run(px, model), sep="\n  ")
