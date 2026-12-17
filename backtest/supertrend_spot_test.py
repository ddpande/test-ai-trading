"""Supertrend 14/3.5 long-only on Binance SPOT 1h (the spot bot's rules), month by month.

BUY on an up-flip, SELL on a down-flip, stop 2 x ATR(14), sell after 7 days. No shorts.
Coins: the spot files in data/ (*_1h_730d.csv). Costs 0.1% fee + 0.05% slippage per side
(0.3% round trip), and 0.04% as a best case. 1% risk, max 5 open, one per coin.
Optional BTC filter: only buy while BTC is above its 200-candle EMA.

    python backtest/supertrend_spot_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import backtest.monthly4_test as m4  # noqa: E402
from strategy.popular import atr, ema, supertrend  # noqa: E402

STABLE = {"RLUSDUSDT"}


def main():
    files = [f for f in sorted((ROOT / "data").glob("*_1h_730d.csv")) if f.name.split("_")[0] not in STABLE]
    btc = pd.read_csv(ROOT / "data/BTCUSDT_1h_730d.csv", index_col="datetime", parse_dates=True)
    btc_up = btc.close > ema(btc.close, 200)
    print(f"{len(files)} spot coins")
    print(f"{'Setting':<10}{'Cost':<8}{'BTC filter':<12}{'Trades':>7}{'Win%':>6}{'Y1 ret':>8}{'Y2 ret':>8}"
          f"{'MaxDD':>7}{'+months':>9}{'Worst':>7}")
    rows = []
    for n, mu in [(14, 3.5), (10, 3.0)]:
        for cost in (0.003, 0.0004):
            for filt in (False, True):
                m4.COST = cost
                trades = []
                for f in files:
                    df = pd.read_csv(f, index_col="datetime", parse_dates=True)
                    if len(df) < 2000:
                        continue
                    df["funding"] = 0.0
                    le, se, lx, sx = (s.fillna(False).to_numpy() for s in supertrend(df, n, mu))
                    if filt:
                        le = le & btc_up.reindex(df.index).fillna(False).to_numpy()
                    never = np.zeros(len(df), bool)
                    t = m4.simulate(df, le, never, lx, never, 2.0 * atr(df, 14).to_numpy(), 1.0, 168)
                    trades += [(f.name.split("_")[0],) + x for x in t]
                tr = m4.portfolio(trades)
                s = m4.summary(tr, m4.monthly(tr))
                rows.append(dict(setting=f"{n}/{mu:g}", cost=cost, btc_filter=filt, **s))
                print(f"{f'{n}/{mu:g}':<10}{cost*100:<8.2f}{'on' if filt else 'off':<12}{s['trades']:>7}{s['win']:>6.1f}"
                      f"{s['y1']:>+8.1f}{s['y2']:>+8.1f}{s['dd']:>7.1f}{s['pos_months']:>5}/{s['months']:<3}{s['worst']:>+7.1f}")
    pd.DataFrame(rows).to_csv(Path(__file__).parent / "supertrend_spot_results.csv", index=False)


if __name__ == "__main__":
    main()
