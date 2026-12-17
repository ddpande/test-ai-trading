"""Supertrend on 5m and 15m vs 1h, month by month - same rules and costs as monthly4_test.py.

Rules: LONG on an up-flip, SHORT on a down-flip, exit on the opposite flip, stop 2 x ATR(14)
of that timeframe, close after 7 days. 1% risk, max 5 open, one per coin. 0.2% round trip
(taker + slippage) and also 0.04% (limit/maker orders), plus funding while a trade is open.

Coins: "majors" = the 10 coins with 5m data (BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI),
so every timeframe is compared on the same coins; 15m and 1h also on "all" (49 coins).

    python backtest/supertrend_tf_test.py
    python backtest/supertrend_tf_test.py 10/2 10/2.5 10/3 10/3.5   # other settings
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import backtest.monthly4_test as m4  # noqa: E402
from strategy.popular import atr, supertrend  # noqa: E402

MAJORS = "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI".split()
HOURS = {"5m": 5 / 60, "15m": 0.25, "1h": 1.0}
SETTINGS = [(10, 3.0), (14, 3.5), (20, 4.0), (30, 5.0)]
COSTS = {"taker 0.2%": 0.002, "maker 0.04%": 0.0004}


def run_one(job):
    tf, coin, n, mult, cost = job
    m4.COST = cost
    df = m4.load(coin, tf)
    if len(df) < 2000:
        return job, []
    le, se, lx, sx = (s.fillna(False).to_numpy() for s in supertrend(df, n, mult))
    t = m4.simulate(df, le, se, lx, sx, 2.0 * atr(df, 14).to_numpy(), HOURS[tf], 168)
    return job, [(coin,) + x for x in t]


def main():
    global SETTINGS
    if len(sys.argv) > 1:
        SETTINGS = [(int(a.split("/")[0]), float(a.split("/")[1])) for a in sys.argv[1:]]
    all_coins = [c for c in m4.coins("1h")]
    universes = {"majors": [f"{c}USDT" for c in MAJORS], "all": all_coins}
    jobs = set()
    for uni, coins in universes.items():
        for tf in HOURS:
            if uni == "all" and tf == "5m":
                continue
            for c in coins:
                if (m4.FUT_DIR / f"{c}_{tf}_730d.csv").exists():
                    for n, mu in SETTINGS:
                        for cost in COSTS.values():
                            jobs.add((tf, c, n, mu, cost))
    print(f"Running {len(jobs)} coin backtests ...", flush=True)
    res = {}
    with ProcessPoolExecutor() as pool:
        for job, t in pool.map(run_one, sorted(jobs), chunksize=1):
            res[job] = t

    rows = []
    head = (f"{'Universe':<8}{'TF':<5}{'Setting':<8}{'Cost':<13}{'Trades':>7}{'Win%':>6}{'Y1 ret':>9}{'Y2 ret':>9}"
            f"{'MaxDD':>8}{'+months':>9}{'Worst':>8}")
    print(head)
    for uni, coins in universes.items():
        for tf in HOURS:
            if uni == "all" and tf == "5m":
                continue                                  # 5m data exists for the majors only
            for n, mu in SETTINGS:
                for cname, cost in COSTS.items():
                    trades = [x for c in coins for x in res.get((tf, c, n, mu, cost), [])]
                    if not trades:
                        continue
                    tr = m4.portfolio(trades)
                    mo = m4.monthly(tr)
                    s = m4.summary(tr, mo)
                    rows.append(dict(universe=uni, tf=tf, setting=f"{n}/{mu:g}", cost=cname, **s))
                    print(f"{uni:<8}{tf:<5}{f'{n}/{mu:g}':<8}{cname:<13}{s['trades']:>7}{s['win']:>6.1f}"
                          f"{s['y1']:>+9.1f}{s['y2']:>+9.1f}{s['dd']:>8.1f}{s['pos_months']:>5}/{s['months']:<3}"
                          f"{s['worst']:>+8.1f}")
    name = "supertrend_tf_results.csv" if len(sys.argv) == 1 else "supertrend_tf_results_custom.csv"
    pd.DataFrame(rows).to_csv(Path(__file__).parent / name, index=False)


if __name__ == "__main__":
    main()
