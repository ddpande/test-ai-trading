"""Futures research: 2:1 take-profit / stop-loss, long AND short, 50 most-traded crypto perpetuals.

Every trade:
  entry  = next candle's open after the signal
  stop   = 1.5 x ATR away, take-profit = 2 x the stop distance (2:1)
  exit   = whichever is hit first; if both in the same candle we assume the STOP (conservative);
           after 48 candles we close at market
  costs  = 0.05% taker fee + 0.05% slippage, on entry and exit (0.2% round trip). Funding ignored.
  size   = 1% of equity risked, max 5 positions at once, one position per coin

Honest protocol:
  Year 1 (Dec 2024 - Dec 2025): build and choose everything
     - model trained on the first 9 months, calibrated + threshold chosen on the last 3 months
  Year 2 (Dec 2025 - Dec 2026): UNSEEN - the real test

    python backtest/futures_research.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=DeprecationWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.futures import FUT_DIR  # noqa: E402

SL_ATR, RR, HORIZON = 1.5, 2.0, 48
COST = 2 * (0.0005 + 0.0005)          # round trip: fees + slippage, as a fraction of price
MAX_OPEN = 5
SPLIT = pd.Timestamp("2025-12-15")
CALIB_START = pd.Timestamp("2025-09-15")
PURGE = pd.Timedelta(hours=HORIZON)   # labels look 48h ahead: keep that gap between data sets

PRICE_FEATURES = ["ret1", "ret4", "ret24", "ret96", "rsi14", "rsi2", "d_ema20", "d_ema50", "d_ema200",
                  "ema50_200", "atr_pct", "bb_pos", "vol_z", "don_pos", "hour", "dow",
                  "btc_ret24", "btc_d200", "btc_rsi14"]
# futures-only data: funding rates, aggressive buy/sell flow, trade count, coin vs. market
FUTURES_FEATURES = ["funding", "funding_3d", "funding_z", "taker_ratio", "taker_ratio_4",
                    "taker_ratio_24", "trades_z", "btc_funding", "ret4_rel", "ret24_rel"]
FEATURES = PRICE_FEATURES + FUTURES_FEATURES


# ---------------- indicators & features ----------------

def rsi(close, n):
    d = close.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def indicators(df):
    df = df.copy()
    c = df["close"]
    for n in (20, 50, 200):
        df[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    pc = c.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi14"], df["rsi2"] = rsi(c, 14), rsi(c, 2)
    for k in (1, 4, 24, 96):
        df[f"ret{k}"] = c.pct_change(k)
    df["d_ema20"] = (c - df.ema20) / df.atr
    df["d_ema50"] = (c - df.ema50) / df.atr
    df["d_ema200"] = (c - df.ema200) / df.atr
    df["ema50_200"] = (df.ema50 - df.ema200) / df.atr
    df["atr_pct"] = df.atr / c
    sma, sd = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_pos"] = (c - sma) / (2 * sd)
    df["vol_z"] = df.volume / df.volume.rolling(24).mean()
    hh, ll = df.high.shift().rolling(20).max(), df.low.shift().rolling(20).min()
    df["don_hi"], df["don_lo"] = hh, ll
    df["don_pos"] = (c - ll) / (hh - ll)
    df["hour"], df["dow"] = df.index.hour, df.index.dayofweek
    if "taker_buy" in df:
        v = df.volume.replace(0, np.nan)
        df["taker_ratio"] = df.taker_buy / v
        df["taker_ratio_4"] = df.taker_buy.rolling(4).sum() / v.rolling(4).sum()
        df["taker_ratio_24"] = df.taker_buy.rolling(24).sum() / v.rolling(24).sum()
        df["trades_z"] = df.trades / df.trades.rolling(24).mean()
        f = df.funding
        df["funding_3d"] = f.rolling(72).mean()
        df["funding_z"] = (f - f.rolling(720).mean()) / f.rolling(720).std()
    return df


# ---------------- trade outcomes ----------------

def outcomes(df, direction):
    """For a trade signalled at each candle: net result in R, and how many candles it lasts."""
    n = len(df)
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = df["atr"].to_numpy()
    R = np.full(n, np.nan)
    bars = np.full(n, HORIZON)
    tp_hit = np.zeros(n, dtype=bool)
    sign = 1 if direction == "long" else -1

    entry = np.roll(o, -1)
    dist = SL_ATR * atr
    stop = entry - sign * dist
    target = entry + sign * RR * dist
    open_ = np.ones(n, dtype=bool)
    open_[-HORIZON - 1:] = False                  # not enough future candles to judge
    R_gross = np.full(n, np.nan)

    for k in range(1, HORIZON + 1):
        idx = np.arange(n) + k
        valid = idx < n
        idx = np.where(valid, idx, n - 1)
        hk, lk, ok_ = h[idx], l[idx], o[idx]
        if sign == 1:
            sl_now, tp_now = lk <= stop, hk >= target
            gap_loss = np.minimum(ok_, stop)           # gapped through the stop -> worse fill
            sl_R = (gap_loss - entry) / dist
        else:
            sl_now, tp_now = hk >= stop, lk <= target
            gap_loss = np.maximum(ok_, stop)
            sl_R = (entry - gap_loss) / dist
        m_sl = open_ & valid & sl_now
        R_gross[m_sl], bars[m_sl] = sl_R[m_sl], k
        open_ &= ~m_sl
        m_tp = open_ & valid & tp_now
        R_gross[m_tp], bars[m_tp], tp_hit[m_tp] = RR, k, True
        open_ &= ~m_tp

    # still open after HORIZON candles: close at market
    last = np.minimum(np.arange(n) + HORIZON, n - 1)
    timeout = open_
    R_gross[timeout] = sign * (c[last][timeout] - entry[timeout]) / dist[timeout]
    R = R_gross - COST * entry / dist
    R[-HORIZON - 1:] = np.nan
    return R, bars, tp_hit


def load_all():
    files = sorted(FUT_DIR.glob("*_1h_730d.csv"))
    raw = {}
    for f in files:
        df = pd.read_csv(f, index_col="datetime", parse_dates=True)
        extras = f.with_name(f.stem + "_extras.csv")
        if extras.exists():
            df = df.join(pd.read_csv(extras, index_col="datetime", parse_dates=True), how="left")
        raw[f.name.split("_")[0]] = df
    btc = indicators(raw["BTCUSDT"])
    btc_feat = pd.DataFrame({"btc_ret24": btc.ret24, "btc_d200": btc.close / btc.ema200 - 1,
                             "btc_rsi14": btc.rsi14, "btc_funding": btc.get("funding")})
    frames = []
    for sym, df in raw.items():
        if len(df) < 1500:
            continue
        d = indicators(df).join(btc_feat, how="left")
        for direction in ("long", "short"):
            R, bars, tp = outcomes(d, direction)
            d[f"R_{direction}"], d[f"bars_{direction}"], d[f"tp_{direction}"] = R, bars, tp
        d["symbol"] = sym
        frames.append(d.iloc[250:])          # skip indicator warm-up
    data = pd.concat(frames).replace([np.inf, -np.inf], np.nan)
    # how each coin moved compared with the whole market in the same hour
    for k in (4, 24):
        data[f"ret{k}_rel"] = data[f"ret{k}"] - data.groupby(level=0)[f"ret{k}"].transform("median")
    return data.dropna(subset=FEATURES + ["R_long", "R_short"])


# ---------------- portfolio simulation ----------------

def simulate(cands: pd.DataFrame) -> dict:
    """cands: rows with time index, symbol, dir, R, bars, tp, score. Max MAX_OPEN positions."""
    if cands.empty:
        return {"trades": 0, "win": 0, "avgR": 0, "ret": 0, "dd": 0, "series": pd.Series(dtype=float)}
    cands = cands.sort_values(["score"], ascending=False).sort_index(kind="stable")
    busy, open_until, taken = {}, [], []
    for t, row in cands.iterrows():
        open_until = [x for x in open_until if x > t]
        if busy.get(row.symbol, pd.Timestamp.min) > t or len(open_until) >= MAX_OPEN:
            continue
        end = t + pd.Timedelta(hours=int(row.bars) + 1)
        busy[row.symbol] = end
        open_until.append(end)
        taken.append((t, row.R, row.tp))
    tr = pd.DataFrame(taken, columns=["t", "R", "tp"]).set_index("t")
    eq = tr.R.cumsum()                                  # in R = % of equity at 1% risk
    dd = (eq.cummax().clip(lower=0) - eq).max()
    return {"trades": len(tr), "win": tr.tp.mean() * 100, "avgR": tr.R.mean(),
            "ret": tr.R.sum(), "dd": dd, "series": eq}


def candidates_from_rules(d, rule):
    c = d["close"]
    if rule == "trend pullback":
        long_ = (c > d.ema200) & (d.ema50 > d.ema200) & (d.rsi14 < 40)
        short = (c < d.ema200) & (d.ema50 < d.ema200) & (d.rsi14 > 60)
    elif rule == "breakout + trend":
        long_ = (c > d.don_hi) & (c > d.ema200)
        short = (c < d.don_lo) & (c < d.ema200)
    elif rule == "RSI extremes":
        long_, short = d.rsi14 < 30, d.rsi14 > 70
    elif rule == "funding contrarian":
        # crowded shorts paying longs + oversold -> long; crowded longs paying a lot + overbought -> short
        long_ = (d.funding < -0.0001) & (d.rsi14 < 35)
        short = (d.funding > 0.0003) & (d.rsi14 > 65)
    elif rule == "buy/sell flow + trend":
        # strong aggressive buying in an uptrend -> long; strong selling in a downtrend -> short
        long_ = (d.taker_ratio_4 > 0.58) & (c > d.ema200) & (d.ret4_rel > 0)
        short = (d.taker_ratio_4 < 0.42) & (c < d.ema200) & (d.ret4_rel < 0)
    out = []
    for direction, m in (("long", long_), ("short", short)):
        x = d[m]
        out.append(pd.DataFrame({"symbol": x.symbol, "dir": direction, "R": x[f"R_{direction}"],
                                 "bars": x[f"bars_{direction}"], "tp": x[f"tp_{direction}"],
                                 "score": 0.0}, index=x.index))
    return pd.concat(out)


def candidates_from_model(d, p_long, p_short, threshold):
    out = []
    for direction, p, other in (("long", p_long, p_short), ("short", p_short, p_long)):
        m = (p >= threshold) & (p >= other)
        x = d[m]
        out.append(pd.DataFrame({"symbol": x.symbol, "dir": direction, "R": x[f"R_{direction}"],
                                 "bars": x[f"bars_{direction}"], "tp": x[f"tp_{direction}"],
                                 "score": p[m]}, index=x.index))
    return pd.concat(out)


def row(name, s):
    return (f"{name:<34}{s['trades']:>7}{s['win']:>8.1f}%{s['avgR']:>+8.3f}{s['ret']:>+9.1f}%{s['dd']:>8.1f}%")


HEAD = f"{'':<34}{'Trades':>7}{'TP hit':>9}{'Avg R':>8}{'Return':>10}{'Max DD':>9}"


def main():
    print("Loading data and computing trade outcomes ...", flush=True)
    data = load_all()
    y1 = data[data.index < SPLIT - PURGE]
    y2 = data[data.index >= SPLIT]
    be = (1 + COST / 0.015) / (1 + RR)     # rough break-even TP rate with a ~1.5% stop
    print(f"{data.symbol.nunique()} coins, {len(data):,} candles. "
          f"Break-even TP-hit rate is about {be * 100:.0f}% (2:1 after fees).\n")

    # 1) simple rule-based 2:1 strategies
    print("=== Rule-based strategies, 2:1 TP/SL, long + short ===")
    for period, d in (("Year 1", y1), ("Year 2 (unseen)", y2)):
        print(f"-- {period}\n{HEAD}")
        for rule in ("trend pullback", "breakout + trend", "RSI extremes",
                     "funding contrarian", "buy/sell flow + trend"):
            print(row(rule, simulate(candidates_from_rules(d, rule))))
    print()

    # 2) model: chance that the take-profit is hit before the stop
    train = y1[y1.index < CALIB_START - PURGE]
    calib = y1[y1.index >= CALIB_START]

    def fit(features):
        ms, cs = {}, {}
        for direction in ("long", "short"):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                 min_samples_leaf=200, l2_regularization=1.0,
                                                 random_state=0)
            clf.fit(train[features], train[f"tp_{direction}"])
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                clf.predict_proba(calib[features])[:, 1], calib[f"tp_{direction}"])
            ms[direction], cs[direction] = clf, iso
        return ms, cs

    print("=== How much can the model predict? (AUC on unseen Year 2: 0.50 = coin flip, 1.00 = perfect) ===")
    for label, feats in (("price & volume only", PRICE_FEATURES), ("+ funding & buy/sell flow", FEATURES)):
        ms, _ = fit(feats)
        aucs = [roc_auc_score(y2[f"tp_{k}"], ms[k].predict_proba(y2[feats])[:, 1]) for k in ms]
        print(f"{label:<28} long {aucs[0]:.3f}   short {aucs[1]:.3f}")
    print()
    models, cal = fit(FEATURES)

    def probs(d):
        return {k: cal[k].predict(models[k].predict_proba(d[FEATURES])[:, 1]) for k in models}

    pc, p2 = probs(calib), probs(y2)

    print("=== Model: is it honest? Predicted chance vs what actually happened in Year 2 ===")
    print(f"{'Model said':<14}{'Candles':>10}{'TP actually hit':>18}")
    for direction in ("long", "short"):
        p = p2[direction]
        y = y2[f"tp_{direction}"].to_numpy()
        for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.01)):
            m = (p >= lo) & (p < hi)
            if m.sum():
                print(f"{direction:<6}{lo * 100:>3.0f}-{min(hi, 1) * 100:<3.0f}% {m.sum():>10,}{y[m].mean() * 100:>16.1f}%")
    print()

    print("=== Model-picked trades by confidence threshold ===")
    results = {}
    for period, d, p in (("Year 1, last 3 months (used to choose)", calib, pc), ("Year 2 (unseen)", y2, p2)):
        print(f"-- {period}\n{HEAD}")
        for th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            s = simulate(candidates_from_model(d, p["long"], p["short"], th))
            results[(period, th)] = s
            print(row(f"confidence >= {th:.0%}", s))
    best_th = max((th for th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
                   if results[("Year 1, last 3 months (used to choose)", th)]["trades"] >= 30),
                  key=lambda th: results[("Year 1, last 3 months (used to choose)", th)]["ret"])
    s = results[("Year 2 (unseen)", best_th)]
    print(f"\nThreshold chosen on Year 1 data: {best_th:.0%}  ->  Year 2: {s['trades']} trades, "
          f"TP hit {s['win']:.1f}%, return {s['ret']:+.1f}%, max drawdown {s['dd']:.1f}%")
    if s["trades"]:
        monthly = s["series"].resample("ME").last().ffill().diff().fillna(s["series"].resample("ME").last().iloc[0])
        print("Year 2 month by month (% of equity):",
              " ".join(f"{m:%b} {v:+.1f}" for m, v in monthly.items()))


if __name__ == "__main__":
    main()
