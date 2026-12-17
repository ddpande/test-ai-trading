"""Backtest of the user's "Trend resume (pullback ending)" strategy, 15m candles.

Rules (as given):
  LONG  : close > EMA200, EMA20 > EMA50, ADX > 22, +DI > -DI, close > session VWAP,
          RSI14 crosses up 45, Mon-Fri, not in the first hour of the session.
  SHORT : mirror (RSI14 crosses down 55).
  EXIT long : close crosses down EMA20 OR MACD crosses down signal OR RSI > 75 OR ADX < 18
  EXIT short: close crosses up EMA20  OR MACD crosses up signal   OR RSI < 25 OR ADX < 18
  Opposite signal closes and reverses. Stop 1.0% (crypto) / 0.6% (gold, GBP/JPY), optional TP 2x stop.
  Risk 1% of equity per trade (compounding), notional capped at 10x leverage.

Not testable in a backtest: "AI double-check each trade" and "News veto".

Signals use the closed candle; entries and rule exits fill at the next candle's open.
Stop / target are checked inside each candle (stop first if both are touched; gaps fill at the open).

Usage:  python backtest/trend_resume_test.py            # 90-day test per asset + one-change re-tests
        python backtest/trend_resume_test.py --long     # also 2-year Year1/Year2 check on BTC/ETH/SOL
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from strategy.popular import ema, rma, atr, rsi, cross_up, cross_down  # noqa: E402

END = pd.Timestamp("2026-12-17")
DAYS = 90

ASSETS = {
    # name: (file, session start hour UTC, stop %, round-trip cost %)
    "BTC/USD": ("data/futures/BTCUSDT_15m_730d.csv", 0, 1.0, 0.20),
    "ETH/USD": ("data/futures/ETHUSDT_15m_730d.csv", 0, 1.0, 0.20),
    "SOL/USD": ("data/futures/SOLUSDT_15m_730d.csv", 0, 1.0, 0.20),
    "XAU/USD": ("data/futures/XAUUSDT_15m_130d.csv", 22, 0.6, 0.20),   # Binance XAUUSDT perpetual
    "GBP/JPY": ("data/fx/GBPJPY_15m_60d.csv", 22, 0.6, 0.03),          # Yahoo spot FX, no volume
}

BASE = dict(adx_in=22, adx_out=18, rsi_long=45, rsi_short=55, rsi_ob=75, rsi_os=25,
            ema_f=20, ema_s=50, ema_t=200, tp_mult=0.0, stop_scale=1.0,
            use_macd_exit=True, use_adx_exit=True, use_vwap=True, skip_first_hour=True,
            weekdays_only=True, reverse=True)

VARIANTS = [  # (label, one change vs BASE)
    ("base (TP off)", {}),
    ("TP = 2x stop", dict(tp_mult=2.0)),
    ("ADX entry 22 -> 25", dict(adx_in=25)),
    ("ADX entry 22 -> 18", dict(adx_in=18)),
    ("RSI cross 45/55 -> 50/50", dict(rsi_long=50, rsi_short=50)),
    ("RSI cross 45/55 -> 40/60", dict(rsi_long=40, rsi_short=60)),
    ("stop x1.5", dict(stop_scale=1.5)),
    ("stop x2", dict(stop_scale=2.0)),
    ("no MACD exit", dict(use_macd_exit=False)),
    ("no ADX<18 exit", dict(use_adx_exit=False)),
    ("no VWAP condition", dict(use_vwap=False)),
    ("weekends allowed", dict(weekdays_only=False)),
]


def load(path):
    df = pd.read_csv(ROOT / path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    return df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def indicators(df, p, start_hour):
    out = pd.DataFrame(index=df.index)
    c = df.close
    out["ef"], out["es"], out["et"] = ema(c, p["ema_f"]), ema(c, p["ema_s"]), ema(c, p["ema_t"])
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, 14)
    out["pdi"], out["mdi"] = 100 * rma(plus, 14) / a, 100 * rma(minus, 14) / a
    out["adx"] = rma(100 * (out.pdi - out.mdi).abs() / (out.pdi + out.mdi).replace(0, np.nan), 14)
    out["rsi"] = rsi(c, 14)
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    out["macd_dn"], out["macd_up"] = cross_down(macd, sig), cross_up(macd, sig)
    # session VWAP; session starts at start_hour UTC. No volume (FX) -> equal weights.
    sess = (df.index - pd.Timedelta(hours=start_hour)).floor("D")
    tp = (df.high + df.low + c) / 3
    vol = df.volume if df.volume.sum() > 0 else pd.Series(1.0, index=df.index)
    out["vwap"] = (tp * vol).groupby(sess).cumsum() / vol.groupby(sess).cumsum()
    out["first_hour"] = df.index.hour == start_hour
    out["weekday"] = df.index.dayofweek < 5
    out["rsi_up"] = (out.rsi > p["rsi_long"]) & (out.rsi.shift() <= p["rsi_long"])
    out["rsi_dn"] = (out.rsi < p["rsi_short"]) & (out.rsi.shift() >= p["rsi_short"])
    return out


def signals(df, ind, p):
    ok = pd.Series(True, index=df.index)
    if p["weekdays_only"]:
        ok &= ind.weekday
    if p["skip_first_hour"]:
        ok &= ~ind.first_hour
    c = df.close
    vw_l = (c > ind.vwap) if p["use_vwap"] else True
    vw_s = (c < ind.vwap) if p["use_vwap"] else True
    long_ = ok & (c > ind.et) & (ind.ef > ind.es) & (ind.adx > p["adx_in"]) & (ind.pdi > ind.mdi) & vw_l & ind.rsi_up
    short = ok & (c < ind.et) & (ind.ef < ind.es) & (ind.adx > p["adx_in"]) & (ind.mdi > ind.pdi) & vw_s & ind.rsi_dn
    adx_x = (ind.adx < p["adx_out"]) if p["use_adx_exit"] else False
    xl = cross_down(c, ind.ef) | (ind.rsi > p["rsi_ob"]) | adx_x
    xs = cross_up(c, ind.ef) | (ind.rsi < p["rsi_os"]) | adx_x
    if p["use_macd_exit"]:
        xl = xl | ind.macd_dn
        xs = xs | ind.macd_up
    return long_.fillna(False).values, short.fillna(False).values, xl.fillna(False).values, xs.fillna(False).values


def simulate(df, p, stop_pct, cost_pct, t0, t1, start_hour):
    """Returns list of trades (entry_time, side, R, equity_ret) and equity curve, for entries in [t0, t1)."""
    ind = indicators(df, p, start_hour)
    L, S, XL, XS = signals(df, ind, p)
    o, h, l, cl = (df[k].values for k in ("open", "high", "low", "close"))
    t = df.index
    stop = stop_pct * p["stop_scale"] / 100
    cost = cost_pct / 100
    frac = min(0.01 / stop, 10.0)            # notional as share of equity (1% risk, max 10x)
    eq, peak, mdd = 1.0, 1.0, 0.0
    trades = []
    pos = 0
    entry = sp = tg = None
    et = None
    i0 = np.searchsorted(t, t0)
    i1 = np.searchsorted(t, t1)
    pending = 0                              # +1/-1 = enter at this bar's open
    for i in range(max(i0, 1), len(t)):
        # 1) fill pending entry at the open
        if pending and pos == 0:
            pos, entry, et = pending, o[i], t[i]
            sp = entry * (1 - pos * stop)
            tg = entry * (1 + pos * stop * p["tp_mult"]) if p["tp_mult"] > 0 else None
        pending = 0
        exit_px = None
        # 2) stop / target inside the bar
        if pos:
            if pos == 1:
                if o[i] <= sp: exit_px = o[i]
                elif l[i] <= sp: exit_px = sp
                elif tg and o[i] >= tg: exit_px = o[i]
                elif tg and h[i] >= tg: exit_px = tg
            else:
                if o[i] >= sp: exit_px = o[i]
                elif h[i] >= sp: exit_px = sp
                elif tg and o[i] <= tg: exit_px = o[i]
                elif tg and l[i] <= tg: exit_px = tg
        # 3) rule exits / reversal on this bar's close -> fill next open
        rev = 0
        if pos and exit_px is None and i + 1 < len(t):
            opp = (pos == 1 and S[i]) or (pos == -1 and L[i])
            if (pos == 1 and XL[i]) or (pos == -1 and XS[i]) or (p["reverse"] and opp):
                exit_px = o[i + 1]
                if p["reverse"] and opp and i < i1:
                    rev = -pos
        if pos and exit_px is not None:
            move = pos * (exit_px / entry - 1)
            r_eq = frac * (move - cost)
            eq *= 1 + r_eq
            peak = max(peak, eq)
            mdd = max(mdd, 1 - eq / peak)
            trades.append((et, pos, r_eq / 0.01, r_eq))
            pos = 0
            if rev:
                pending = rev
                continue
        # 4) new entry signal on this close
        if pos == 0 and i < i1 and i + 1 < len(t):
            if L[i]: pending = 1
            elif S[i]: pending = -1
        if pos == 0 and i >= i1 and not pending:
            break
    return trades, eq, mdd


def summarize(trades, eq, mdd):
    n = len(trades)
    if n == 0:
        return dict(trades=0, win=np.nan, ret=0.0, dd=0.0, avgR=np.nan)
    r = np.array([x[2] for x in trades])
    return dict(trades=n, win=100 * (r > 0).mean(), ret=100 * (eq - 1), dd=100 * mdd, avgR=r.mean())


def main():
    long_check = "--long" in sys.argv
    data = {k: load(v[0]) for k, v in ASSETS.items()}
    t1 = END
    t0 = END - pd.Timedelta(days=DAYS)
    rows = []
    print(f"90-day test: {t0.date()} -> {t1.date()}  (risk 1%/trade, max 10x, costs incl.)\n")
    for label, change in VARIANTS:
        p = {**BASE, **change}
        for name, (_, sh, sl, cost) in ASSETS.items():
            df = data[name]
            a0 = max(t0, df.index[0] + pd.Timedelta(minutes=15 * 400))   # need EMA200 warm-up
            tr, eq, mdd = simulate(df, p, sl, cost, a0, t1, sh)
            s = summarize(tr, eq, mdd)
            s.update(variant=label, asset=name, days=(t1 - a0).days, longs=sum(1 for x in tr if x[1] == 1))
            rows.append(s)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "backtest/trend_resume_results.csv", index=False)

    base = res[res.variant == "base (TP off)"]
    print("BASE rules, per asset")
    print(f"{'asset':9} {'days':>4} {'trades':>6} {'longs':>5} {'win%':>6} {'return%':>8} {'maxDD%':>7} {'avgR':>6}")
    for _, r in base.iterrows():
        flag = "  <30 trades: unreliable" if r.trades < 30 else ""
        print(f"{r.asset:9} {r.days:>4} {r.trades:>6} {r.longs:>5} {r.win:>6.1f} {r.ret:>8.2f} {r.dd:>7.2f} {r.avgR:>6.2f}{flag}")

    print("\nONE change at a time: total return % per asset (assets profitable)")
    piv = res.pivot(index="variant", columns="asset", values="ret").loc[[v[0] for v in VARIANTS]]
    tw = res.pivot(index="variant", columns="asset", values="trades").loc[[v[0] for v in VARIANTS]]
    print(f"{'variant':26}" + "".join(f"{a:>10}" for a in ASSETS) + "   prof  trades")
    for v in piv.index:
        print(f"{v:26}" + "".join(f"{piv.loc[v, a]:>10.2f}" for a in ASSETS)
              + f"   {int((piv.loc[v] > 0).sum())}/5  {int(tw.loc[v].sum()):>5}")

    if long_check:
        print("\n2-year check on crypto (Year 1 = 2024-12-17..2025-12-15, Year 2 = ..2026-12-17)")
        split = pd.Timestamp("2025-12-15")
        for label, change in VARIANTS:
            p = {**BASE, **change}
            out = []
            for name in ("BTC/USD", "ETH/USD", "SOL/USD"):
                _, sh, sl, cost = ASSETS[name]
                df = data[name]
                y1 = summarize(*simulate(df, p, sl, cost, df.index[0] + pd.Timedelta(days=5), split, sh))
                y2 = summarize(*simulate(df, p, sl, cost, split, END, sh))
                out.append(f"{name[:3]} {y1['ret']:+7.1f}/{y2['ret']:+7.1f} ({y1['trades']}/{y2['trades']}, {y1['win']:.0f}/{y2['win']:.0f}%)")
            print(f"{label:26} " + " | ".join(out))


if __name__ == "__main__":
    main()
