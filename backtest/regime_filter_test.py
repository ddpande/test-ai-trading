"""Does the market-mood score (strategy/regime.py) make Supertrend 1h futures better?

Filters, all fixed in advance from the skill's own zones (not tuned):
  none        trade every Supertrend flip (baseline)
  zones       long only in RISK_ON (>=80), short only in RISK_OFF (<40), sit out NEUTRAL
  not-against no longs in RISK_OFF, no shorts in RISK_ON; NEUTRAL trades both ways
  lean 50     long only if score >= 50, short only if score < 50

Tested on all 20 Supertrend settings (a real edge should help most of them, not just 10/3)
and on the other 10 popular strategies, 1h, own exit signal. Year 1 / Year 2 as before.

    python backtest/regime_filter_test.py
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.futures_popular import EXITS, FUT_DIR, SPLIT, portfolio, simulate_coin, stats  # noqa: E402
from strategy.popular import STRATEGIES, supertrend  # noqa: E402
from strategy.regime import regime_score, zone  # noqa: E402

warnings.filterwarnings("ignore")
DAILY_DAYS = 1110                     # from Dec 2023: a year of history before the test starts
REGIME_CSV = FUT_DIR / "regime_daily.csv"
FILTERS = {
    "none":        (lambda s: np.ones_like(s, bool), lambda s: np.ones_like(s, bool)),
    "zones":       (lambda s: s >= 80, lambda s: s < 40),
    "not-against": (lambda s: s >= 40, lambda s: s < 80),
    "lean 50":     (lambda s: s >= 50, lambda s: s < 50),
}


def build_regime():
    from data.futures import futures_exchange, load_futures
    ex = futures_exchange()
    ex.load_markets()
    by_id = {m["id"]: s for s, m in ex.markets.items() if m.get("swap") and m.get("linear")}
    closes, funding = {}, {}
    for f in sorted(FUT_DIR.glob("*_1h_730d.csv")):
        name = f.name.split("_")[0]
        d = load_futures(by_id[name], "1d", DAILY_DAYS, ex=ex)
        base = name[:-4]
        closes["BTC" if base == "BTC" else base] = d.close
        ext = FUT_DIR / f"{name}_1h_730d_extras.csv"
        if ext.exists():
            fu = pd.read_csv(ext, index_col="datetime", parse_dates=True).funding
            funding[base] = fu.resample("1D").last()          # funding in force at day's end
        print(f"  {name:<14} {len(d)} days from {d.index[0]:%Y-%m-%d}", flush=True)
    daily = pd.DataFrame(closes).sort_index()
    daily = daily[daily.index < daily.index.max()]            # drop today's unfinished candle
    reg = regime_score(daily, pd.DataFrame(funding).mean(axis=1))
    reg.to_csv(REGIME_CSV)
    return reg


def hourly_score(index: pd.DatetimeIndex, reg: pd.DataFrame) -> np.ndarray:
    s = reg["score"].copy()
    s.index = s.index + pd.Timedelta(days=1)                  # day D's score is usable from D+1
    return s.reindex(index.floor("D")).to_numpy()


_CACHE = {}


def _coins():
    if not _CACHE:
        reg = pd.read_csv(REGIME_CSV, index_col=0, parse_dates=True)
        for f in sorted(FUT_DIR.glob("*_1h_730d.csv")):
            df = pd.read_csv(f, index_col="datetime", parse_dates=True)
            if len(df) >= 2000:
                _CACHE[f.name.split("_")[0]] = (df, np.nan_to_num(hourly_score(df.index, reg), nan=50.0))
    return _CACHE


def run(job):
    label, kind, arg, filt = job
    long_ok, short_ok = FILTERS[filt]
    trades = []
    for name, (df, score) in _coins().items():
        le, se, lx, sx = supertrend(df, *arg) if kind == "st" else STRATEGIES[arg](df)
        le, se = le & long_ok(score), se & short_ok(score)
        for t in simulate_coin(df, (le, se, lx, sx), hours_per_bar=1.0, **EXITS["signal exit"]):
            trades.append((name,) + t)
    tr = portfolio(trades)
    return (label, filt), stats(tr[tr.index < SPLIT]), stats(tr[tr.index >= SPLIT])


def main():
    if "--refresh" in sys.argv or not REGIME_CSV.exists():
        print("Downloading daily candles and building the market-mood score ...")
        reg = build_regime()
    else:
        reg = pd.read_csv(REGIME_CSV, index_col=0, parse_dates=True)

    print("\n=== Market mood over the test period (share of days) ===")
    for name, part in (("Year 1", reg[(reg.index >= "2024-12-15") & (reg.index < SPLIT)]),
                       ("Year 2", reg[reg.index >= SPLIT])):
        z = part.score.apply(zone).value_counts(normalize=True) * 100
        print(f"  {name}: avg score {part.score.mean():.0f}   "
              + "   ".join(f"{k} {z.get(k, 0):.0f}%" for k in ("RISK_ON", "NEUTRAL", "RISK_OFF", "UNKNOWN")))
    last = reg.dropna(subset=["score"]).iloc[-1]
    print(f"  Latest ({reg.dropna(subset=['score']).index[-1]:%Y-%m-%d}): score {last.score:.0f} = {zone(last.score)}  "
          + ", ".join(f"{c} {last[c]:.0f}" for c in ("btc_trend", "alt_breadth", "funding", "drawdown_vol", "momentum")))

    st_grid = [(n, m) for n in (7, 10, 14, 20) for m in (2.0, 2.5, 3.0, 3.5, 4.0)]
    jobs = [(f"Supertrend {n}/{m}", "st", (n, m), f) for n, m in st_grid for f in FILTERS]
    jobs += [(s, "pop", s, f) for s in STRATEGIES if not s.startswith("Supertrend") for f in FILTERS]
    print(f"\nRunning {len(jobs)} backtests ...", flush=True)
    with ProcessPoolExecutor() as pool:
        res = {k: (a, b) for k, a, b in pool.map(run, jobs, chunksize=4)}

    def row(k):
        a, b = res[k]
        return (f"{a['trades']:>6}{a['ret']:>+8.0f}%{a['dd']:>6.0f}%   {b['trades']:>6}{b['ret']:>+8.0f}%{b['dd']:>6.0f}%")

    head = f"{'':<30}{'Filter':<13}{'Y1 trades':>9}{'return':>9}{'DD':>7}   {'Y2 trades':>9}{'return':>9}{'DD':>7}"
    print("\n=== Supertrend 10/3 (the setting that passed before) ===")
    print(head)
    for f in FILTERS:
        print(f"{'Supertrend 10/3.0':<30}{f:<13}{row(('Supertrend 10/3.0', f))}")

    print("\n=== All 20 Supertrend settings: how many made money, and median result ===")
    print(f"{'Filter':<13}{'Y1 >0':>7}{'Y2 >0':>7}{'both >0':>9}{'Y1 median':>11}{'Y2 median':>11}{'Y2 median DD':>14}")
    for f in FILTERS:
        rs = [res[(f"Supertrend {n}/{m}", f)] for n, m in st_grid]
        y1, y2 = [a["ret"] for a, _ in rs], [b["ret"] for _, b in rs]
        print(f"{f:<13}{sum(x > 0 for x in y1):>5}/20{sum(x > 0 for x in y2):>5}/20"
              f"{sum(a > 0 and b > 0 for a, b in zip(y1, y2)):>7}/20{np.median(y1):>+10.0f}%{np.median(y2):>+10.0f}%"
              f"{np.median([b['dd'] for _, b in rs]):>13.0f}%")

    print("\n=== Other popular strategies, 1h, own exit ===")
    print(head)
    for s in STRATEGIES:
        if s.startswith("Supertrend"):
            continue
        for f in FILTERS:
            print(f"{s:<30}{f:<13}{row((s, f))}")

    pd.DataFrame([{"strategy": k[0], "filter": k[1], **{f"y1_{x}": v for x, v in a.items()},
                   **{f"y2_{x}": v for x, v in b.items()}} for k, (a, b) in res.items()]
                 ).to_csv(Path(__file__).parent / "regime_filter_results.csv", index=False)


if __name__ == "__main__":
    main()
