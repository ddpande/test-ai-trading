"""Daily crypto market-mood score (0-100), rebuilt from Binance futures data.

Modeled on the crypto-regime-analyzer skill from tradermonty/claude-trading-skills (MIT),
using its published bands and weights. Differences:
  - BTC dominance (15%) is left out: Binance has no history for it. The skill itself
    redistributes a missing component's weight over the others, which we do too.
  - The coin universe is our 50 futures coins (today's most traded), not CoinGecko's top 20.

Score for day D uses only data up to D's close, so it can be applied from day D+1 on.
Zones (from the skill): 80-100 RISK_ON, 40-79 NEUTRAL, 0-39 RISK_OFF.
"""
import numpy as np
import pandas as pd

WEIGHTS = {"btc_trend": 25, "alt_breadth": 20, "funding": 15, "drawdown_vol": 15, "momentum": 10}
FULL_WEIGHT = 100        # incl. the 15% dominance component we can't compute


def _band(x, bands, else_value):
    for limit, score in bands:
        if x >= limit:
            return score
    return else_value


def btc_trend(close: pd.Series) -> pd.Series:
    s50, s200 = close.rolling(50).mean(), close.rolling(200).mean()
    slope = (s200 - s200.shift(20)) / s200.shift(20)
    out = pd.Series(np.nan, index=close.index)
    for d in close.index:
        p, a, b, sl = close[d], s50[d], s200[d], slope[d]
        if np.isnan(b) or np.isnan(sl):
            continue
        if p > a > b:
            base = 90                 # bull stack
        elif b < p <= a and a > b:
            base = 65                 # pullback, stack intact
        elif p <= b and a > b:
            base = 55                 # below both, 50 still above 200
        elif p > a and a <= b:
            base = 45                 # recovery attempt
        else:
            base = 15                 # bear stack
        base += 10 if sl > 0.005 else -10 if sl < -0.005 else 0
        out[d] = min(100, max(0, base))
    return out


def alt_breadth(alts: pd.DataFrame) -> pd.Series:
    s200 = alts.rolling(200, min_periods=200).mean()
    s50 = alts.rolling(50, min_periods=50).mean()
    usable = s200.notna()
    n = usable.sum(axis=1)
    pct200 = ((alts > s200) & usable).sum(axis=1) / n * 100
    pct50 = ((alts > s50) & usable).sum(axis=1) / n * 100
    bands = [(80, 95), (65, 80), (50, 65), (35, 45), (20, 25)]
    base = pct200.apply(lambda x: _band(x, bands, 10) if np.isfinite(x) else np.nan)
    lead = pct50 - pct200
    base = base + np.where(lead >= 15, 5, np.where(lead <= -15, -5, 0))
    return base.where(n >= 5)


def funding_score(avg_funding: pd.Series) -> pd.Series:
    def f(x):
        if not np.isfinite(x):
            return np.nan
        if x <= -0.0001:
            return 80
        if x <= 0:
            return 65
        if x <= 0.0001:
            return 75
        if x <= 0.0003:
            return 55
        if x <= 0.0006:
            return 30
        return 10
    return avg_funding.apply(f)


def drawdown_vol(close: pd.Series) -> pd.Series:
    dd = 1 - close / close.rolling(365, min_periods=365).max()
    vol = np.log(close).diff().rolling(30).std() * np.sqrt(365)
    out = pd.Series(np.nan, index=close.index)
    bands = [(0.10, 90), (0.20, 75), (0.35, 55), (0.50, 35), (0.65, 20)]
    for i, d in enumerate(close.index):
        x = dd.iloc[i]
        if not np.isfinite(x) or i < 365:
            continue
        base = next((s for lim, s in bands if x <= lim), 10)
        sample = vol.iloc[i - 364:i + 1:7].dropna()          # trailing year, weekly stride
        pr = (sample < vol.iloc[i]).mean() if len(sample) else 0.5
        base += 10 if pr < 1 / 3 else -10 if pr > 2 / 3 else 0
        if x > 0.65 and pr > 2 / 3:
            base = max(base, 15)
        out[d] = min(100, max(0, base))
    return out


def momentum(all_closes: pd.DataFrame) -> pd.Series:
    r30 = all_closes / all_closes.shift(30) - 1
    n = r30.notna().sum(axis=1)
    pct = (r30 > 0).sum(axis=1) / n * 100
    bands = [(85, 90), (65, 75), (45, 55), (25, 35), (10, 20)]
    return pct.apply(lambda x: _band(x, bands, 35) if np.isfinite(x) else np.nan).where(n >= 5)


def regime_score(daily_closes: pd.DataFrame, avg_funding: pd.Series) -> pd.DataFrame:
    """daily_closes: one column per coin incl. 'BTC'. Returns components + 'score' per day."""
    btc = daily_closes["BTC"].dropna()
    comp = pd.DataFrame({
        "btc_trend": btc_trend(btc),
        "alt_breadth": alt_breadth(daily_closes.drop(columns="BTC")),
        "funding": funding_score(avg_funding.reindex(daily_closes.index)),
        "drawdown_vol": drawdown_vol(btc),
        "momentum": momentum(daily_closes),
    })
    w = pd.Series(WEIGHTS)
    avail = comp.notna()
    weight_avail = avail.mul(w, axis=1).sum(axis=1)
    score = comp.fillna(0).mul(w, axis=1).sum(axis=1) / weight_avail
    ok = (avail.sum(axis=1) >= 4) & (weight_avail >= 0.65 * FULL_WEIGHT)
    comp["score"] = score.where(ok)
    return comp


def zone(score: float) -> str:
    if not np.isfinite(score):
        return "UNKNOWN"
    return "RISK_ON" if score >= 80 else "RISK_OFF" if score < 40 else "NEUTRAL"
