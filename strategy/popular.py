"""Popular trading strategies, as signals for long AND short (futures).

Each function takes a candle DataFrame (open, high, low, close, volume; datetime index) and
returns four boolean Series, all decided on the CLOSE of a candle (the trade happens on the
next candle's open, so nothing looks into the future):
    long_entry, short_entry, long_exit, short_exit
"""
import numpy as np
import pandas as pd


# ---------------- building blocks ----------------

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):  # Wilder's smoothing, as used by RSI / ATR / ADX
    return s.ewm(alpha=1 / n, adjust=False).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def rsi(close, n=14):
    d = close.diff()
    g, l = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def cross_up(a, b):
    return (a > b) & (a.shift() <= b.shift())


def cross_down(a, b):
    return (a < b) & (a.shift() >= b.shift())


# ---------------- strategies ----------------

def supertrend_line(df, n=10, mult=3.0):
    """Supertrend trend (+1 / -1) and the line's price for every candle, as two Series."""
    a = atr(df, n).to_numpy()
    hl2 = ((df.high + df.low) / 2).to_numpy()
    c = df.close.to_numpy()
    up, dn = hl2 - mult * a, hl2 + mult * a
    trend = np.ones(len(df))
    for i in range(1, len(df)):
        if c[i - 1] > up[i - 1]:
            up[i] = max(up[i], up[i - 1])
        if c[i - 1] < dn[i - 1]:
            dn[i] = min(dn[i], dn[i - 1])
        if trend[i - 1] == -1 and c[i] > dn[i - 1]:
            trend[i] = 1
        elif trend[i - 1] == 1 and c[i] < up[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    line = np.where(trend == 1, up, dn)
    return pd.Series(trend, index=df.index), pd.Series(line, index=df.index)


def supertrend(df, n=10, mult=3.0):
    """Supertrend(10, 3): go with the trend when the line flips."""
    t, _ = supertrend_line(df, n, mult)
    flip_up, flip_dn = (t == 1) & (t.shift() == -1), (t == -1) & (t.shift() == 1)
    return flip_up, flip_dn, flip_dn, flip_up


def macd_ema200(df):
    """MACD(12,26,9) cross below/above zero, in the direction of the 200 EMA."""
    m = ema(df.close, 12) - ema(df.close, 26)
    s = ema(m, 9)
    trend = ema(df.close, 200)
    le = cross_up(m, s) & (m < 0) & (df.close > trend)
    se = cross_down(m, s) & (m > 0) & (df.close < trend)
    return le, se, cross_down(m, s), cross_up(m, s)


def ema_9_21(df):
    """EMA 9 / EMA 21 crossover."""
    f, s = ema(df.close, 9), ema(df.close, 21)
    return cross_up(f, s), cross_down(f, s), cross_down(f, s), cross_up(f, s)


def stochrsi_3ema(df):
    """Triple EMA (8 > 14 > 50) trend + Stochastic RSI cross from oversold/overbought."""
    e8, e14, e50 = ema(df.close, 8), ema(df.close, 14), ema(df.close, 50)
    r = rsi(df.close, 14)
    st = (r - r.rolling(14).min()) / (r.rolling(14).max() - r.rolling(14).min())
    k = st.rolling(3).mean() * 100
    d = k.rolling(3).mean()
    up, down = (e8 > e14) & (e14 > e50), (e8 < e14) & (e14 < e50)
    le = up & cross_up(k, d) & (d < 20)
    se = down & cross_down(k, d) & (d > 80)
    return le, se, cross_down(e8, e14), cross_up(e8, e14)


def squeeze(df):
    """TTM / LazyBear squeeze: Bollinger Bands inside Keltner Channel, trade the release."""
    c = df.close
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    kc_rng = atr(df, 20) * 1.5
    on = ((mid - 2 * sd) > (mid - kc_rng)) & ((mid + 2 * sd) < (mid + kc_rng))
    released = (~on) & on.shift(fill_value=False)
    base = ((df.high.rolling(20).max() + df.low.rolling(20).min()) / 2 + mid) / 2
    mom = (c - base).ewm(span=5, adjust=False).mean()   # smoothed momentum (fast stand-in for linreg)
    le = released & (mom > 0) & (mom > mom.shift())
    se = released & (mom < 0) & (mom < mom.shift())
    return le, se, cross_down(mom, 0 * mom), cross_up(mom, 0 * mom)


def ichimoku(df):
    """Ichimoku: Tenkan/Kijun cross on the right side of the cloud."""
    h, l = df.high, df.low
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    le = cross_up(tenkan, kijun) & (df.close > top)
    se = cross_down(tenkan, kijun) & (df.close < bot)
    return le, se, cross_down(tenkan, kijun), cross_up(tenkan, kijun)


def adx_di(df, n=14):
    """ADX > 25 (strong trend) and +DI / -DI cross."""
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi, mdi = 100 * rma(plus, n) / a, 100 * rma(minus, n) / a
    adx = rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), n)
    le = cross_up(pdi, mdi) & (adx > 25)
    se = cross_down(pdi, mdi) & (adx > 25)
    return le, se, cross_down(pdi, mdi), cross_up(pdi, mdi)


def psar_ema200(df, step=0.02, max_af=0.2):
    """Parabolic SAR flip in the direction of the 200 EMA."""
    h, l = df.high.to_numpy(), df.low.to_numpy()
    n = len(df)
    sar, trend = np.zeros(n), np.ones(n)
    sar[0], ep, af = l[0], h[0], step
    for i in range(1, n):
        prev = sar[i - 1] + af * (ep - sar[i - 1])
        if trend[i - 1] == 1:
            prev = min(prev, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < prev:
                trend[i], sar[i], ep, af = -1, ep, l[i], step
            else:
                trend[i], sar[i] = 1, prev
                if h[i] > ep:
                    ep, af = h[i], min(af + step, max_af)
        else:
            prev = max(prev, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > prev:
                trend[i], sar[i], ep, af = 1, ep, h[i], step
            else:
                trend[i], sar[i] = -1, prev
                if l[i] < ep:
                    ep, af = l[i], min(af + step, max_af)
    t = pd.Series(trend, index=df.index)
    flip_up, flip_dn = (t == 1) & (t.shift() == -1), (t == -1) & (t.shift() == 1)
    e = ema(df.close, 200)
    return flip_up & (df.close > e), flip_dn & (df.close < e), flip_dn, flip_up


def vwap_reversion(df):
    """Daily VWAP mean reversion: fade 2-sigma moves away from VWAP, exit back at VWAP."""
    day = df.index.floor("D")
    tp = (df.high + df.low + df.close) / 3
    v = df.volume
    cum_v = v.groupby(day).cumsum()
    vwap = (tp * v).groupby(day).cumsum() / cum_v
    var = ((tp - vwap) ** 2 * v).groupby(day).cumsum() / cum_v
    sd = np.sqrt(var)
    r = rsi(df.close, 14)
    early = df.index.hour < 2           # VWAP is unreliable right after the daily reset
    le = (df.close < vwap - 2 * sd) & (r < 30) & ~early
    se = (df.close > vwap + 2 * sd) & (r > 70) & ~early
    return le, se, df.close >= vwap, df.close <= vwap


def heikin_ashi(df):
    """Heikin Ashi: strong candle (no wick against it) in the direction of EMA 50."""
    ha_c = (df.open + df.high + df.low + df.close) / 4
    o = np.empty(len(df))
    o[0] = (df.open.iloc[0] + df.close.iloc[0]) / 2
    hc = ha_c.to_numpy()
    for i in range(1, len(df)):
        o[i] = (o[i - 1] + hc[i - 1]) / 2
    ha_o = pd.Series(o, index=df.index)
    ha_h = np.maximum(df.high, np.maximum(ha_o, ha_c))
    ha_l = np.minimum(df.low, np.minimum(ha_o, ha_c))
    green, red = ha_c > ha_o, ha_c < ha_o
    e = ema(df.close, 50)
    strong_up = green & (ha_l >= ha_o * 0.9999)
    strong_dn = red & (ha_h <= ha_o * 1.0001)
    le = strong_up & ~strong_up.shift(fill_value=False) & (df.close > e)
    se = strong_dn & ~strong_dn.shift(fill_value=False) & (df.close < e)
    return le, se, red, green


def asia_range_breakout(df):
    """Session breakout: range of 00:00-08:00 UTC (Asia), trade the first break in London/NY.
    Signal exit = close before the next day starts."""
    day = df.index.floor("D")
    asia = df.index.hour < 8
    hi = df.high.where(asia).groupby(day).transform("max")
    lo = df.low.where(asia).groupby(day).transform("min")
    trading = (df.index.hour >= 8) & (df.index.hour < 20)
    up_break = trading & (df.close > hi)
    dn_break = trading & (df.close < lo)
    first_up = up_break & (up_break.astype(int).groupby(day).cumsum() == 1)
    first_dn = dn_break & (dn_break.astype(int).groupby(day).cumsum() == 1)
    eod = pd.Series(df.index.hour == 23, index=df.index)   # close during the last hour of the day
    return first_up, first_dn, eod, eod


STRATEGIES = {
    "Supertrend 10/3": supertrend,
    "MACD + EMA200": macd_ema200,
    "EMA 9/21 cross": ema_9_21,
    "StochRSI + 3 EMA": stochrsi_3ema,
    "Squeeze momentum": squeeze,
    "Ichimoku TK cross": ichimoku,
    "ADX + DI cross": adx_di,
    "Parabolic SAR + EMA200": psar_ema200,
    "VWAP reversion": vwap_reversion,
    "Heikin Ashi + EMA50": heikin_ashi,
    "Asia range breakout": asia_range_breakout,
}
