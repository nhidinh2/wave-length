# region imports
from AlgorithmImports import *
import numpy as np
import pandas as pd
# endregion


class GraphWaveIntraday(QCAlgorithm):
    """
    Intraday version of the graph wave-equation test (forecast skill only, no orders).

    Every `step_minutes` during regular hours (from 10:00 to 15:45), sample each stock's price.
      u_i(t)  residual log price (cross-sectional mean removed) minus its EMA over `trend_window` steps
      r_i(t)  residual log return over the last step; overnight steps are excluded (NaN)
      L       normalized Laplacian of a kNN graph on residual step-return correlations
              over the last `corr_days` days, rebuilt every morning
    wave:  r(t+1) = a*r(t) - b*L u(t) - m*u(t)      heat: same with a = 0
    Coefficients are refit each step by pooled OLS on the last `fit_steps` steps (past data only).
    Skill = daily mean cross-sectional correlation (IC) between forecast and realized next-step return.
    """

    TICKERS = [
        "AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "INTC", "ADBE", "QCOM", "TXN",
        "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP",
        "XOM", "CVX", "COP", "SLB", "EOG",
        "JNJ", "PFE", "MRK", "UNH", "ABT", "AMGN",
        "PG", "KO", "PEP", "WMT", "COST",
        "CAT", "HON", "UNP", "LMT", "DE",
        "HD", "MCD", "NKE",
    ]

    def initialize(self):
        self.set_start_date(int(self.get_parameter("start_year", 2025)), int(self.get_parameter("start_month", 1)), 1)
        self.set_end_date(int(self.get_parameter("end_year", 2025)), 12, 31)
        self.set_cash(1_000_000)

        self.model = self.get_parameter("model", "wave")
        self.step = int(self.get_parameter("step_minutes", 15))
        self.trend_window = int(self.get_parameter("trend_window", 26))       # ~1 day of 15-min steps
        self.corr_days = int(self.get_parameter("corr_days", 20))
        self.fit_steps = int(self.get_parameter("fit_steps", 260))            # ~10 days of 15-min steps
        self.k = int(self.get_parameter("k_neighbors", 5))

        self.symbols = [self.add_equity(t, Resolution.MINUTE).symbol for t in self.TICKERS]
        self.spy = self.add_equity("SPY", Resolution.MINUTE).symbol

        steps_per_day = int((15 * 60 + 45 - 10 * 60) / self.step) + 1
        self.corr_steps = self.corr_days * steps_per_day
        self.max_rows = self.corr_steps + self.fit_steps + 3 * self.trend_window + 10
        self.rows, self.index, self.newday = [], [], []
        self.L = None
        self.last_pred = None
        self.ic, self.ic_day, self.coefs = [], [], []
        self.daily_ic = {}

        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(9, 45), self.rebuild_graph)
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.every(timedelta(minutes=self.step)),
                         self.on_step)

    # ------------------------------------------------------------------ helpers
    def _frames(self):
        closes = pd.DataFrame(self.rows, index=self.index, columns=self.symbols)
        logp = np.log(closes.ffill())
        resid = logp.sub(logp.mean(axis=1), axis=0)
        U = resid - resid.ewm(span=self.trend_window, adjust=False).mean()
        R = resid.diff()
        R[np.array(self.newday)] = np.nan                    # no overnight returns
        return U.to_numpy(), R.to_numpy()

    def rebuild_graph(self):
        if len(self.rows) < self.corr_steps // 2:
            return
        _, R = self._frames()
        r = R[-self.corr_steps:]
        r = r[np.isfinite(r).all(axis=1)]
        if len(r) < 50:
            return
        r = r - r.mean(axis=1, keepdims=True)
        C = np.nan_to_num(np.corrcoef(r.T))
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

    def _features(self, U, R, t):
        if self.model == "ar":                           # baseline: own last return only, no graph
            return np.column_stack([R[t]])
        cols = ([R[t]] if self.model == "wave" else []) + [-(U[t] @ self.L.T), -U[t]]
        return np.column_stack(cols)

    # ------------------------------------------------------------------ main step
    def on_step(self):
        if not self.is_market_open(self.spy):
            return
        hm = self.time.hour * 60 + self.time.minute
        if hm < 10 * 60 or hm > 15 * 60 + 45:
            return
        px = [self.securities[s].price for s in self.symbols]
        if min(px) <= 0:
            return
        is_new_day = not self.index or self.index[-1].date() != self.time.date()
        self.rows.append(px)
        self.index.append(self.time)
        self.newday.append(is_new_day)
        if len(self.rows) > self.max_rows:
            self.rows, self.index, self.newday = (self.rows[-self.max_rows:], self.index[-self.max_rows:],
                                                  self.newday[-self.max_rows:])
        if self.L is None:
            self.rebuild_graph()
        if self.L is None or len(self.rows) < self.fit_steps + 3 * self.trend_window:
            return

        U, R = self._frames()
        U, R = U[-(self.fit_steps + 1):], R[-(self.fit_steps + 1):]

        if self.last_pred is not None and np.isfinite(R[-1]).all():
            ic = float(np.corrcoef(self.last_pred, R[-1])[0, 1])
            self.daily_ic.setdefault(self.time.date(), []).append(ic)
        self.last_pred = None

        # pooled design over the fit window: features at t, target R[t+1]
        X = np.vstack([self._features(U, R, t) for t in range(len(U) - 1)])
        y = R[1:].ravel()
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        if ok.sum() < 500 or not np.isfinite(R[-1]).all():
            return
        X, y = X[ok], y[ok]
        coef = np.linalg.solve(X.T @ X + 1e-6 * len(y) * np.eye(X.shape[1]), X.T @ y)
        self.coefs.append(coef)
        if hm < 15 * 60 + 45:                             # no forecast across the close
            self.last_pred = self._features(U, R, len(U) - 1) @ coef

    def on_end_of_algorithm(self):
        if not self.daily_ic:
            self.log("RESULT no forecasts scored")
            return
        days = sorted(self.daily_ic)
        d_ic = np.array([np.mean(self.daily_ic[d]) for d in days])
        all_ic = np.concatenate([self.daily_ic[d] for d in days])
        t = d_ic.mean() / d_ic.std() * np.sqrt(len(d_ic))
        self.log(f"RESULT [{self.model}] step {self.step}m  mean IC {all_ic.mean():.4f}  "
                 f"t-stat over days {t:.2f}  days {len(d_ic)}  forecasts {len(all_ic)}")
        for q in sorted(set((d.year, (d.month - 1) // 3 + 1) for d in days)):
            v = np.array([np.mean(self.daily_ic[d]) for d in days if (d.year, (d.month - 1) // 3 + 1) == q])
            self.log(f"RESULT [{self.model}] {q[0]}Q{q[1]}: IC {v.mean():.4f}  t {v.mean() / v.std() * np.sqrt(len(v)):.2f}")
        C = np.array(self.coefs)
        names = ["a_reversal"] if self.model == "ar" else (["a_inertia"] if self.model == "wave" else []) + ["b_coupling", "m_restoring"]
        for j, nm in enumerate(names):
            self.log(f"RESULT [{self.model}] {nm}: mean {C[:, j].mean():.4f}  median {np.median(C[:, j]):.4f}  "
                     f"share>0 {(C[:, j] > 0).mean():.2f}")
