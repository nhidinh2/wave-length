"""Minimal stand-in for LEAN's Python API, just enough to smoke-test main.py."""
import numpy as np
import pandas as pd


class Resolution:
    DAILY = "daily"
    MINUTE = "minute"


class BrokerageName:
    INTERACTIVE_BROKERS_BROKERAGE = "ib"


class AccountType:
    MARGIN = "margin"


class Symbol:
    def __init__(self, v):
        self.value = v

    def __repr__(self):
        return self.value

    def __lt__(self, other):
        return self.value < other.value


class PortfolioTarget:
    def __init__(self, symbol, quantity):
        self.symbol, self.quantity = symbol, quantity


class _Sec:
    def __init__(self, s):
        self.symbol = s


class _Rules:
    def month_start(self, *_):
        return "month_start"

    def week_start(self, *_):
        return "week_start"

    def after_market_open(self, *_):
        return None


class _Schedule:
    def __init__(self, algo):
        self.algo = algo

    def on(self, date_rule, time_rule, fn):
        self.algo._scheduled.append(fn)
        self.algo._sched_rules = getattr(self.algo, "_sched_rules", []) + [(time_rule, fn)]


class _Portfolio:
    def __init__(self, algo):
        self.algo = algo

    @property
    def total_portfolio_value(self):
        return self.algo._value()


class QCAlgorithm:
    PRICES: pd.DataFrame = None  # injected by the runner (index: dates, cols: tickers)
    COST_BPS = 5

    def __init__(self):
        self._syms, self._scheduled, self._logs = {}, [], []
        self.schedule = _Schedule(self)
        self.date_rules = self.time_rules = _Rules()
        self.portfolio = _Portfolio(self)
        self._shares, self._cashbal, self._i, self._warm = {}, 0.0, 0, 0
        self.trades = 0

    # ---- setup API
    def set_start_date(self, *a): pass
    def set_end_date(self, *a): pass
    def set_cash(self, c): self._cashbal = float(c)
    def set_brokerage_model(self, *a): pass
    def set_benchmark(self, s): self._bench = s
    PARAMS = {}
    def get_parameter(self, name, default=None): return self.PARAMS.get(name, default)
    def plot(self, *a): pass
    def set_warm_up(self, n, *_): self._warm = n

    def add_equity(self, t, *_):
        s = self._syms.setdefault(t, Symbol(t))
        return _Sec(s)

    # ---- runtime API
    @property
    def is_warming_up(self):
        return self._i < self._warm

    @property
    def time(self):
        return self.PRICES.index[self._i]

    def history(self, symbols, bars, *_):
        # LEAN returns data strictly before the current bar at a scheduled event
        win = self.PRICES.iloc[max(0, self._i - bars):self._i]
        frames = []
        for s in symbols:
            col = win[s.value].dropna()
            frames.append(pd.DataFrame({"close": col.values},
                                       index=pd.MultiIndex.from_arrays([[s] * len(col), col.index])))
        return pd.concat(frames)

    def _px(self, s):
        return self.PRICES[s.value].iloc[self._i]

    def _value(self):
        return self._cashbal + sum(q * self._px(s) for s, q in self._shares.items())

    def set_holdings(self, targets, liquidate_existing_holdings=False):
        val = self._value()
        want = {t.symbol: t.quantity for t in targets}
        if liquidate_existing_holdings:
            for s in list(self._shares):
                want.setdefault(s, 0.0)
        for s, w in want.items():
            px = self._px(s)
            new_q = val * w / px
            dq = new_q - self._shares.get(s, 0.0)
            if abs(dq) * px < 1:
                continue
            self._cashbal -= dq * px + abs(dq) * px * self.COST_BPS / 1e4
            self._shares[s] = new_q
            self.trades += 1

    def log(self, msg):
        self._logs.append(msg)


class _Bar:
    def __init__(self, c):
        self.close = c


class Slice:
    def __init__(self, row: dict):
        self.bars = self
        self._row = row

    def contains_key(self, s):
        return s in self._row

    def __getitem__(self, s):
        return _Bar(self._row[s])

from datetime import timedelta


def _every_day(self, *_):
    return "every_day"


def _at(self, *a):
    return ("at", a)


def _every(self, *a):
    return ("every", a)


_Rules.every_day = _every_day
_Rules.at = _at
_Rules.every = _every


class _SecPx:
    def __init__(self, algo, s):
        self.algo, self.s = algo, s

    @property
    def price(self):
        return float(self.algo.PRICES[self.s.value].iloc[self.algo._i])


class _Securities:
    def __init__(self, algo):
        self.algo = algo

    def __getitem__(self, s):
        return _SecPx(self.algo, s)


QCAlgorithm.is_market_open = lambda self, s: True
QCAlgorithm.securities = property(lambda self: _Securities(self))
QCAlgorithm.add_equity_orig = QCAlgorithm.add_equity
