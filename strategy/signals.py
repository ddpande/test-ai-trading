"""Pandas version of the same rules, used by the paper/live trader."""
import pandas as pd

import config
from strategy.popular import atr as wilder_atr, supertrend


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=config.FAST_EMA, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=config.SLOW_EMA, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / config.RSI_PERIOD, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / config.RSI_PERIOD, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss)

    prev_close = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / config.ATR_PERIOD, adjust=False).mean()
    return df


def btc_uptrend(btc: pd.DataFrame) -> tuple[bool, float, float]:
    """BTC market filter: is BTC's last closed candle above its EMA(BTC_FILTER_EMA)?"""
    ema = btc["close"].ewm(span=config.BTC_FILTER_EMA, adjust=False).mean()
    close, level = float(btc["close"].iloc[-1]), float(ema.iloc[-1])
    return close > level, close, level


def dip_signal(df: pd.DataFrame) -> dict:
    """Dip-buying rules on the last *closed* candle: 'buy' when RSI < DIP_RSI_ENTRY."""
    delta = df["close"].diff()
    n = config.DIP_RSI_PERIOD
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    prev_close = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / config.ATR_PERIOD, adjust=False).mean()

    last_rsi, last_atr = float(rsi.iloc[-1]), float(atr.iloc[-1])
    return {"action": "buy" if last_rsi < config.DIP_RSI_ENTRY else "hold",
            "rsi": last_rsi, "atr": last_atr, "close": float(df["close"].iloc[-1])}


def latest_signal(df: pd.DataFrame) -> dict:
    """Look at the last *closed* candle and return 'buy', 'sell' or 'hold'."""
    df = add_indicators(df)
    prev, last = df.iloc[-2], df.iloc[-1]
    crossed_up = prev.ema_fast <= prev.ema_slow and last.ema_fast > last.ema_slow
    crossed_down = prev.ema_fast >= prev.ema_slow and last.ema_fast < last.ema_slow

    action = "hold"
    if crossed_up and last.rsi < config.RSI_MAX_ENTRY:
        action = "buy"
    elif crossed_down:
        action = "sell"

    return {
        "action": action,
        "close": float(last.close),
        "stop": float(last.close - config.STOP_ATR_MULT * last.atr),
        "target": float(last.close + config.TARGET_ATR_MULT * last.atr),
        "rsi": float(last.rsi),
    }


def supertrend_signal(df: pd.DataFrame) -> dict:
    """Supertrend(SPOT_ST_PERIOD, SPOT_ST_MULT) on the last *closed* candle (same code as the backtest).
    action 'buy' = the line flipped up on this candle; trend = direction since the last flip."""
    up, dn, _, _ = supertrend(df, config.SPOT_ST_PERIOD, config.SPOT_ST_MULT)
    flips = up.astype(int) - dn.astype(int)
    flips = flips[flips != 0]
    trend = "up" if len(flips) and flips.iloc[-1] == 1 else "down" if len(flips) else "unknown"
    return {"action": "buy" if bool(up.iloc[-1]) else "hold", "trend": trend,
            "atr": float(wilder_atr(df, 14).iloc[-1]), "close": float(df["close"].iloc[-1])}
