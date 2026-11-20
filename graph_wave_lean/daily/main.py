# region imports
from AlgorithmImports import *
import numpy as np
import pandas as pd
# endregion


class GraphWaveAlpha(QCAlgorithm):
    """
    Damped wave equation on a stock-correlation graph, vs. a diffusion (heat) baseline.

    Field      u_i(t) = residual log price (market removed) minus its own EMA trend
                        (each stock's idiosyncratic displacement); r_i(t) = residual daily log return.
    Graph      kNN graph on rolling correlations of residual returns,
               normalized Laplacian L = I - D^-1/2 W D^-1/2 (eigenvalues in [0, 2]).
    Dynamics   discrete damped Klein-Gordon / wave equation, written for next-day residual return r:
                 r(t+1) = a * r(t)  -  b * L u(t)  -  m * u(t)  + noise
               a = 1 - gamma (inertia), b = c^2 (coupling), m = on-site restoring force.
    Baseline   "heat": the same model with a = 0 (no inertia) -> pure diffusion + mean reversion.
    Fitting    pooled OLS over the last `fit_window` days, refit daily; uses past data only.
    Trading    market-neutral: weight_i proportional to (predicted du_i - mean), gross = `gross`.
               Daily-resolution orders fill at the next open.
    """

    TICKERS = [
        # tech
        "AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "INTC", "ADBE", "QCOM", "TXN",
        # financials
        "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP",
        # energy
        "XOM", "CVX", "COP", "SLB", "EOG",
        # health care
        "JNJ", "PFE", "MRK", "UNH", "ABT", "AMGN",
        # staples
        "PG", "KO", "PEP", "WMT", "COST",
        # industrials
        "CAT", "HON", "UNP", "LMT", "DE",
        # consumer discretionary
        "HD", "MCD", "NKE",
    ]

    def initialize(self):
        # free-plan friendly: trade=0 measures forecast skill only (no orders, no order cap);
        # trade=1 also trades the signal (free plan caps a backtest at 10,000 orders, ~1 year here)
        self.trade = self.get_parameter("trade", "0") == "1"
        self.set_start_date(int(self.get_parameter("start_year", 2015)), 1, 1)
        self.set_end_date(int(self.get_parameter("end_year", 2025)), 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)

        self.model = self.get_parameter("model", "wave")            # "wave" or "heat"
        self.corr_window = int(self.get_parameter("corr_window", 126))
        self.fit_window = int(self.get_parameter("fit_window", 252))
        self.trend_window = int(self.get_parameter("trend_window", 20))
        self.k = int(self.get_parameter("k_neighbors", 5))
        self.gross = float(self.get_parameter("gross", 1.0))

        self.symbols = [self.add_equity(t, Resolution.DAILY).symbol for t in self.TICKERS]
        spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(spy)

        self.max_rows = self.corr_window + self.fit_window + 3 * self.trend_window + 10
        hist = self.history(self.symbols, self.max_rows, Resolution.DAILY)
        self.closes = (hist["close"].unstack(level=0).reindex(columns=self.symbols)
                       if not hist.empty else pd.DataFrame(columns=self.symbols))

        self.L = None
        self.last_pred = None
        self.ic = []
        self.ic_years = []
        self.coefs = []
        self.schedule.on(self.date_rules.week_start(spy),
                         self.time_rules.after_market_open(spy, 1),
                         self.rebuild_graph)

    # ------------------------------------------------------------------ field & graph
    def _field(self, closes):
        """U: detrended residual log price (the displacement). R: residual daily log return."""
        logp = np.log(closes.ffill())
        resid = logp.sub(logp.mean(axis=1), axis=0)                 # remove the market (cross-sectional mean)
        U = resid - resid.ewm(span=self.trend_window, adjust=False).mean()
        R = resid.diff()
        return U, R

    def rebuild_graph(self):
        if len(self.closes) < self.corr_window + 1:
            return
        r = np.log(self.closes.ffill()).diff().iloc[-self.corr_window:]
        r = r.sub(r.mean(axis=1), axis=0).fillna(0.0)               # residual (market-removed) returns
        C = np.nan_to_num(np.corrcoef(r.to_numpy().T))
        np.fill_diagonal(C, 0.0)
        n = C.shape[0]
        W = np.zeros_like(C)
        for i in range(n):
            nb = np.argsort(C[i])[-self.k:]
            W[i, nb] = np.clip(C[i, nb], 0.0, None)
        W = np.maximum(W, W.T)
        d = W.sum(axis=1)
        dinv = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
        self.L = np.eye(n) - dinv[:, None] * W * dinv[None, :]

    # ------------------------------------------------------------------ model
    def _design(self, U, R):
        """Pooled rows (stock, day t). Target: next residual return R(t+1).
        Features: velocity R(t) [wave only], coupling -L u(t), on-site restoring -u(t).
        Forecasting returns (not changes in the EMA-detrended field) matters: the detrending
        alone makes du look predictable even for pure random walks."""
        LU = U @ self.L.T
        y = R[1:].ravel()
        cols = [R[:-1].ravel()] if self.model == "wave" else []
        cols += [-LU[:-1].ravel(), -U[:-1].ravel()]
        return np.column_stack(cols), y

    def _fit(self, U, R):
        X, y = self._design(U, R)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[ok], y[ok]
        lam = 1e-6 * len(y)
        return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

    def _predict(self, U, R, coef):
        feats = ([R[-1]] if self.model == "wave" else []) + [-(self.L @ U[-1]), -U[-1]]
        return np.column_stack(feats) @ coef

    # ------------------------------------------------------------------ main loop
    def on_data(self, data):
        row = {s: data.bars[s].close for s in self.symbols if data.bars.contains_key(s)}
        if not row:
            return
        self.closes.loc[self.time] = pd.Series(row).reindex(self.symbols)
        self.closes = self.closes.iloc[-self.max_rows:]
        if self.L is None:
            self.rebuild_graph()
        if self.L is None or len(self.closes) < self.fit_window + 3 * self.trend_window:
            return

        U, R = self._field(self.closes)
        U = U.iloc[-(self.fit_window + 1):].to_numpy()
        R = R.iloc[-(self.fit_window + 1):].to_numpy()
        if not (np.isfinite(U[-1]).all() and np.isfinite(R[-1]).all()):
            return

        # score yesterday's forecast against today's realized residual return (information coefficient)
        if self.last_pred is not None:
            self.ic.append(float(np.corrcoef(self.last_pred, R[-1])[0, 1]))
            self.ic_years.append(self.time.year)

        coef = self._fit(U, R)
        pred = self._predict(U, R, coef)
        self.last_pred = pred
        self.coefs.append(coef)
        if self.time.weekday() == 4:                     # plot weekly to stay within chart limits
            names = (["a_inertia"] if self.model == "wave" else []) + ["b_coupling", "m_restoring"]
            for nm, c in zip(names, coef):
                self.plot("Fitted coefficients", nm, float(c))
            if len(self.ic) >= 20:
                self.plot("Forecast skill", "IC (20d avg)", float(np.mean(self.ic[-20:])))
        if not self.trade:
            return

        s = pred - pred.mean()
        if np.abs(s).sum() == 0:
            return
        w = self.gross * s / np.abs(s).sum()
        self.set_holdings([PortfolioTarget(sym, float(wi)) for sym, wi in zip(self.symbols, w)])

    def on_end_of_algorithm(self):
        if not self.ic:
            return
        ic, yrs = np.array(self.ic), np.array(self.ic_years)
        t = ic.mean() / ic.std() * np.sqrt(len(ic))
        self.log(f"RESULT [{self.model}] mean daily IC {ic.mean():.4f}  t-stat {t:.2f}  days {len(ic)}")
        for y in sorted(set(yrs)):
            v = ic[yrs == y]
            self.log(f"RESULT [{self.model}] {y}: IC {v.mean():.4f}  t {v.mean() / v.std() * np.sqrt(len(v)):.2f}")
        C = np.array(self.coefs)
        names = (["a_inertia"] if self.model == "wave" else []) + ["b_coupling", "m_restoring"]
        for j, nm in enumerate(names):
            self.log(f"RESULT [{self.model}] {nm}: mean {C[:, j].mean():.4f}  median {np.median(C[:, j]):.4f}  "
                     f"share>0 {(C[:, j] > 0).mean():.2f}")
