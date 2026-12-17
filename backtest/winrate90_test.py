"""Search for 90%+ win-rate strategies and check whether they make money.

High win rate = small take-profit, wide stop-loss, entering on a pullback in the trend's direction.
Entries (long in an uptrend, short in a downtrend; trend = close vs EMA200):
  rsi14   : RSI(14) < 30 (long) / > 70 (short)
  rsi2    : RSI(2)  < 10 (long) / > 90 (short)          (Connors-style)
  bb      : close below lower / above upper Bollinger band (20, 2)
Exits: take-profit TP x ATR, stop-loss SL x ATR, optional time limit. No signal exit.

Markets
  gold 1h / 4h : Yahoo gold futures, Year 1 = Dec 2024-Dec 2025, Year 2 = Dec 2025-Dec 2026
  gold 15m     : Binance XAUUSDT, Half 1 = Dec 2025-Jun 2026, Half 2 = Jun-Dec 2026
  crypto 1h/15m: BTC ETH SOL XRP BNB futures (max 5 open), Year 1 / Year 2
Costs: 0.2% round trip (market orders) and 0.04% (limit orders). Risk 1% per trade.

    python backtest/winrate90_test.py
"""
import itertools
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backtest.futures_popular as fp       # noqa: E402
from strategy.popular import ema, rsi       # noqa: E402

COINS = ["BTC", "ETH", "SOL", "XRP", "BNB"]
ENTRIES = ["rsi14", "rsi2", "bb"]
TP = [0.25, 0.5, 0.75, 1.0]
SL = [3.0, 5.0, 8.0]
HOLD = [48, 24 * 14]                        # hours; 336h = effectively no time limit
COSTS = {"0.2%": 0.002, "0.04%": 0.0004}
Y_START, Y_SPLIT = pd.Timestamp("2024-12-17"), pd.Timestamp("2025-12-15")
H_START, H_SPLIT = pd.Timestamp("2025-12-15"), pd.Timestamp("2026-06-15")
OUT = ROOT / "backtest" / "winrate90_results.csv"


def resample(df, rule):
    return df.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                  "close": "last", "volume": "sum"}).dropna()


def markets():
    gc1 = pd.read_csv(ROOT / "data/fx/GC_1h.csv", index_col="datetime", parse_dates=True)
    x15 = pd.read_csv(ROOT / "data/futures/XAUUSDT_15m_375d.csv", index_col="datetime", parse_dates=True)
    m = {"gold 1h": ([gc1], 1.0, "Y"), "gold 4h": ([resample(gc1, "4h")], 4.0, "Y"),
         "gold 15m": ([x15], 0.25, "H")}
    for tf, h in (("1h", 1.0), ("15m", 0.25)):
        m[f"crypto {tf}"] = ([pd.read_csv(ROOT / f"data/futures/{c}USDT_{tf}_730d.csv", index_col="datetime",
                                          parse_dates=True) for c in COINS], h, "Y")
    return m


def signals(df, entry):
    c = df.close
    up, dn = c > ema(c, 200), c < ema(c, 200)
    if entry == "rsi14":
        r = rsi(c, 14); lo, hi = r < 30, r > 70
    elif entry == "rsi2":
        r = rsi(c, 2); lo, hi = r < 10, r > 90
    else:
        mid, sd = c.rolling(20).mean(), c.rolling(20).std()
        lo, hi = c < mid - 2 * sd, c > mid + 2 * sd
    no = pd.Series(False, index=df.index)
    return (up & lo), (dn & hi), no, no


def run(args):
    mname, entry, tp, sl, hold, cname = args
    dfs, hours, split = MARKETS[mname]
    fp.COST = COSTS[cname]
    trades = []
    for k, df in enumerate(dfs):
        for t in fp.simulate_coin(df, signals(df, entry), stop_atr=sl, rr=tp / sl,
                                  use_signal_exit=False, max_hours=hold, hours_per_bar=hours):
            trades.append((k,) + t)
    tr = fp.portfolio(trades)
    a0, s = (Y_START, Y_SPLIT) if split == "Y" else (H_START, H_SPLIT)
    return dict(market=mname, entry=entry, tp=tp, sl=sl, hold=hold, cost=cname,
                **{f"{k}1": v for k, v in fp.stats(tr[(tr.index >= a0) & (tr.index < s)]).items()},
                **{f"{k}2": v for k, v in fp.stats(tr[tr.index >= s]).items()})


MARKETS = markets()


def main():
    combos = list(itertools.product(MARKETS, ENTRIES, TP, SL, HOLD, COSTS))
    print(f"{len(combos)} tests ...", flush=True)
    with ProcessPoolExecutor() as pool:
        res = pd.DataFrame(pool.map(run, combos, chunksize=8))
    res.to_csv(OUT, index=False)

    hi = res[(res.win1 >= 90) & (res.trades1 >= 30)]
    print(f"\nVersions with 90%+ wins in period 1 (>= 30 trades): {len(hi)} of {len(res)}")
    print(f"  of those, still 90%+ wins in period 2: {(hi.win2 >= 90).sum()}")
    print(f"  of those, profitable in period 1: {(hi.ret1 > 0).sum()}, in period 2: {(hi.ret2 > 0).sum()}, "
          f"in both: {((hi.ret1 > 0) & (hi.ret2 > 0)).sum()}")
    cols = ["market", "entry", "tp", "sl", "hold", "cost", "trades1", "win1", "ret1", "dd1", "trades2", "win2", "ret2", "dd2"]
    print("\nBest 90%+ versions by period-1 return:")
    print(hi.sort_values("ret1", ascending=False)[cols].head(15).round(1).to_string(index=False))
    print("\nPer market: 90%+ versions / profitable in both periods")
    for m in MARKETS:
        h = hi[hi.market == m]
        print(f"  {m:10} {len(h):>3} versions, {((h.ret1 > 0) & (h.ret2 > 0)).sum():>2} profitable in both; "
              f"avg win {h.win1.mean():.1f}% / {h.win2.mean():.1f}%, avg return {h.ret1.mean():+.1f}% / {h.ret2.mean():+.1f}%")
    both = res[(res.ret1 > 0) & (res.ret2 > 0) & (res.trades1 >= 30) & (res.trades2 >= 30)]
    print(f"\nAny win rate, profitable in both periods (>= 30 trades each): {len(both)}")
    print(both.sort_values("ret2", ascending=False)[cols].head(12).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
