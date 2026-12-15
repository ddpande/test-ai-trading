"""Is Supertrend's result robust, or a lucky setting? Test neighbouring settings on both years.

    python backtest/supertrend_robustness.py
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.futures_popular import EXITS, FUT_DIR, SPLIT, portfolio, simulate_coin, stats  # noqa: E402
from strategy.popular import supertrend  # noqa: E402

warnings.filterwarnings("ignore")
PERIODS, MULTS = (7, 10, 14, 20), (2.0, 2.5, 3.0, 3.5, 4.0)


def run(p):
    n, m = p
    trades = []
    for f in sorted(FUT_DIR.glob("*_1h_730d.csv")):
        df = pd.read_csv(f, index_col="datetime", parse_dates=True)
        if len(df) < 2000:
            continue
        for t in simulate_coin(df, supertrend(df, n, m), hours_per_bar=1.0, **EXITS["signal exit"]):
            trades.append((f.name,) + t)
    tr = portfolio(trades)
    return p, stats(tr[tr.index < SPLIT]), stats(tr[tr.index >= SPLIT])


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(run, [(n, m) for n in PERIODS for m in MULTS]))
    print("Supertrend 1h, signal exit. Each cell: Year1 / Year2 return (Year1 / Year2 max drawdown),")
    print("in % of equity at 1% risk per trade.\n")
    print("ATR".ljust(6) + "".join(f"mult {m}".rjust(26) for m in MULTS))
    for n in PERIODS:
        cells = [f"{a['ret']:+.0f}/{b['ret']:+.0f} ({a['dd']:.0f}/{b['dd']:.0f})" for (pn, _), a, b in res if pn == n]
        print(str(n).ljust(6) + "".join(c.rjust(26) for c in cells))
    both = [(p, a, b) for p, a, b in res if a["ret"] > 0 and b["ret"] > 0]
    print(f"\nProfitable in both years: {len(both)} of {len(res)} settings")
