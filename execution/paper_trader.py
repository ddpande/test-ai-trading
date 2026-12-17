"""Multi-coin paper trader for the Binance Spot TESTNET (fake money).

Strategy (config.SPOT_STRATEGY, settings in config.py):
  "supertrend" (default): Supertrend(14, 3.5) on 1h, long only
  * BUY   when a coin's Supertrend line flips up on a closed 1h candle
  * SELL  when the line points down again (checked every closed candle), at the 2 x ATR stop-loss
          order on Binance, or after 7 days
  "dip": 1h dip-buying with a BTC market filter
  * BUY   when a coin's RSI(14) < 30 on a closed 1h candle, and BTC is above its 200-candle EMA
  * SELL  at +1.5 ATR (take-profit), -3 ATR (stop-loss order on Binance), or after 48 hours

Usage:
    python execution/paper_trader.py          # run forever
    python execution/paper_trader.py --once   # one full check and exit (for testing)
    python execution/paper_trader.py --reset  # start a fresh SPOT_START_EQUITY budget (positions must be closed)

How it runs:
  * Every closed candle: look for new entries (max MAX_OPEN_POSITIONS, 1% risk each).
  * Every EXIT_CHECK_SECONDS: check open positions for take-profit, time limit, or a filled stop.
  * The stop-loss sits on Binance, so it works even if this script crashes. If it can't be
    placed, the coin is sold again immediately - no unprotected positions.
  * No new trades for the rest of the UTC day after MAX_DAILY_LOSS.
  * Budget: the bot trades as if the account held SPOT_START_EQUITY USDT (500). It remembers the
    testnet USDT balance at the start ("usdt_baseline"), so its equity = SPOT_START_EQUITY + the USDT
    it has gained or lost since + the coins it holds. Coins already in the account are never sold.

Real money: only runs with USE_TESTNET=false in .env AND the --live flag AND a typed
confirmation. Do not do this until paper trading has worked for weeks.
"""
import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from data.universe import pick_symbols  # noqa: E402
from risk.position import position_size  # noqa: E402
from strategy.signals import btc_uptrend, dip_signal, supertrend_signal  # noqa: E402

USE_ST = config.SPOT_STRATEGY == "supertrend"
MAX_HOURS = config.SPOT_ST_MAX_HOURS if USE_ST else config.DIP_MAX_HOURS

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
STATE_FILE = LOG_DIR / "state.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / "trader.log"), logging.StreamHandler()],
)
log = logging.getLogger("trader")


# ---------- setup ----------

def make_exchange(live: bool) -> ccxt.binance:
    load_dotenv(ROOT / ".env")
    use_testnet = os.getenv("USE_TESTNET", "true").strip().lower() != "false"

    if use_testnet:
        key, secret = os.getenv("BINANCE_TESTNET_API_KEY"), os.getenv("BINANCE_TESTNET_API_SECRET")
    else:
        if not live:
            sys.exit("USE_TESTNET=false but --live not given. Refusing to trade real money.")
        answer = input("REAL MONEY trading on Binance. Type 'I UNDERSTAND' to continue: ")
        if answer.strip() != "I UNDERSTAND":
            sys.exit("Aborted.")
        key, secret = os.getenv("BINANCE_API_KEY"), os.getenv("BINANCE_API_SECRET")

    if not key or not secret:
        sys.exit("API key/secret missing in .env (see .env.example).")

    ex = ccxt.binance({"apiKey": key, "secret": secret, "enableRateLimit": True,
                       "options": {"defaultType": "spot"}})
    if use_testnet:
        ex.set_sandbox_mode(True)
    ex.load_markets()
    log.info("Connected to Binance %s", "TESTNET (paper)" if use_testnet else "LIVE (REAL MONEY)")
    return ex


def load_state() -> dict:
    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text())
        if "positions" in state:
            return state
        if state.get("in_position"):
            sys.exit("logs/state.json has an open BTC position in the old format - close it first.")
    return {"positions": {}, "day": None, "day_start_equity": None,
            "symbols": [], "symbols_day": None}


def save_state(state: dict) -> None:
    state["heartbeat"] = time.time()   # the dashboard uses this to show "bot running"
    STATE_FILE.write_text(json.dumps(state, indent=2))


# ---------- helpers ----------

def closed_candles(ex, symbol: str, limit: int = 300) -> pd.DataFrame:
    rows = ex.fetch_ohlcv(symbol, config.TIMEFRAME, limit=limit)
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.iloc[:-1]  # drop the candle that is still forming
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.set_index("datetime")


def place_stop(ex, symbol: str, amount: float, stop: float) -> str:
    stop_p = float(ex.price_to_precision(symbol, stop))
    limit_p = float(ex.price_to_precision(symbol, stop * 0.995))  # 0.5% below trigger
    order = ex.create_order(symbol, "STOP_LOSS_LIMIT", "sell", amount, limit_p,
                            params={"stopPrice": stop_p, "timeInForce": "GTC"})
    log.info("%s stop-loss placed: trigger %s limit %s", symbol, stop_p, limit_p)
    return order["id"]


def sell_own_coins(ex, symbol: str, bought: float, reason: str) -> None:
    """Sell only what this bot bought (minus fee), never other coins already in the account."""
    base = ex.market(symbol)["base"]
    free = float(ex.fetch_balance()["free"].get(base, 0) or 0)
    amount = float(ex.amount_to_precision(symbol, min(bought * (1 - config.FEE_RATE), free)))
    if amount > 0:
        order = ex.create_market_sell_order(symbol, amount)
        log.info("SELL %s %s (%s) avg %s", amount, symbol, reason, order.get("average"))


def exit_position(ex, state: dict, symbol: str, reason: str) -> None:
    pos = state["positions"][symbol]
    try:
        ex.cancel_order(pos["stop_order_id"], symbol)
    except ccxt.OrderNotFound:
        pass
    sell_own_coins(ex, symbol, pos["amount"], reason)
    del state["positions"][symbol]


def refresh_symbols(ex, state: dict, today: str) -> list[str]:
    if state.get("symbols_day") != today or not state.get("symbols"):
        state["symbols"] = pick_symbols(ex)
        state["symbols_day"] = today
        log.info("Watching %d coins: %s", len(state["symbols"]),
                 ", ".join(s.split("/")[0] for s in state["symbols"]))
    return state["symbols"]


# ---------- exits: every EXIT_CHECK_SECONDS ----------

def manage_positions(ex, state: dict) -> None:
    if not state["positions"]:
        return
    tickers = ex.fetch_tickers(list(state["positions"]))
    for symbol in list(state["positions"]):
        pos = state["positions"][symbol]
        try:
            stop_order = ex.fetch_order(pos["stop_order_id"], symbol)
            price = float(tickers[symbol]["last"])
            held_hours = (time.time() - pos.get("opened_at", time.time())) / 3600
            if stop_order["status"] == "closed":
                log.info("%s stop-loss was hit at %s", symbol, stop_order.get("average"))
                del state["positions"][symbol]
            elif stop_order["status"] == "canceled":
                log.warning("%s stop order was cancelled outside the bot - selling.", symbol)
                sell_own_coins(ex, symbol, pos["amount"], "stop missing")
                del state["positions"][symbol]
            elif pos.get("target") and price >= pos["target"]:
                exit_position(ex, state, symbol, "take-profit")
            elif held_hours >= MAX_HOURS:
                exit_position(ex, state, symbol, f"time limit {MAX_HOURS}h")
        except ccxt.BaseError as e:
            log.error("%s: %s", symbol, e)
        save_state(state)


# ---------- entries: every closed candle ----------

def supertrend_exits(ex, state: dict) -> None:
    """Every closed candle: sell positions whose Supertrend points down."""
    for symbol in list(state["positions"]):
        try:
            sig = supertrend_signal(closed_candles(ex, symbol))
            if sig["trend"] == "down":
                exit_position(ex, state, symbol, "Supertrend flipped down")
        except ccxt.BaseError as e:
            log.error("%s: %s", symbol, e)
        save_state(state)


def try_entry(ex, state: dict, symbol: str, price: float, equity: float, cash: float) -> float:
    """Open a position on a buy signal. Returns the USDT spent."""
    df = closed_candles(ex, symbol)
    if USE_ST:
        sig = supertrend_signal(df)
        if sig["action"] != "buy":
            return 0.0
        stop, target = price - config.SPOT_ST_STOP_ATR * sig["atr"], None
        why = "Supertrend flipped up"
    else:
        sig = dip_signal(df)
        if sig["action"] != "buy":
            return 0.0
        stop = price - config.DIP_STOP_ATR * sig["atr"]
        target = price + config.DIP_TARGET_ATR * sig["atr"]
        why = "dip (RSI %.1f)" % sig["rsi"]
    if target is not None and (target - price) / price < config.MIN_TARGET_PCT:
        log.info("%s dip (RSI %.1f) skipped: target only %.2f%% away, too small after fees",
                 symbol, sig["rsi"], (target - price) / price * 100)
        return 0.0
    if (price - stop) / price > config.MAX_STOP_PCT:
        log.info("%s %s skipped: stop would be %.1f%% away, too volatile",
                 symbol, why, (price - stop) / price * 100)
        return 0.0
    slot_cash = min(cash, equity / config.MAX_OPEN_POSITIONS)
    size = position_size(equity, slot_cash, price, stop,
                         config.RISK_PER_TRADE, config.MAX_POSITION_PCT)
    amount = float(ex.amount_to_precision(symbol, size))
    min_cost = (ex.market(symbol)["limits"]["cost"] or {}).get("min") or 0
    if amount <= 0 or amount * price < max(min_cost, 10):
        log.info("%s %s but order too small (%s), skipping.", symbol, why, amount)
        return 0.0

    order = ex.create_market_buy_order(symbol, amount)
    filled = float(order.get("filled") or amount)
    avg = float(order.get("average") or price)
    log.info("BUY %s %s avg %s | %s | stop %.6g | target %s | risk %.2f USDT",
             filled, symbol, avg, why, stop, "%.6g" % target if target else "none (exit on flip)",
             equity * config.RISK_PER_TRADE)
    try:
        stop_amount = float(ex.amount_to_precision(symbol, filled * (1 - config.FEE_RATE)))
        stop_id = place_stop(ex, symbol, stop_amount, stop)
    except ccxt.BaseError as e:
        log.error("%s could not place stop-loss (%s) - selling again, skipping this coin today.", symbol, e)
        sell_own_coins(ex, symbol, filled, "no stop-loss")
        state.setdefault("blocked", {})[symbol] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return 0.0

    state["positions"][symbol] = dict(amount=filled, entry=avg, stop=stop, target=target,
                                      stop_order_id=stop_id, opened_at=time.time())
    return filled * avg


def candle_step(ex, state: dict) -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    symbols = refresh_symbols(ex, state, today)
    watch = sorted(set(symbols) | set(state["positions"]))
    tickers = ex.fetch_tickers(watch)
    prices = {s: float(tickers[s]["last"]) for s in watch if s in tickers and tickers[s].get("last")}

    # equity = USDT + value of the coins this bot holds
    bal = ex.fetch_balance()
    free_usdt = float(bal["free"].get(config.QUOTE, 0) or 0)
    usdt_total = float(bal["total"].get(config.QUOTE, 0) or 0)
    if state.get("usdt_baseline") is None:
        # first run of this budget: count USDT already spent on open positions as part of the budget
        state["usdt_baseline"] = usdt_total + sum(p["amount"] * p["entry"] for p in state["positions"].values())
        state["start_equity"] = config.SPOT_START_EQUITY
        log.info("New budget: %.2f USDT (testnet USDT now %.2f)", config.SPOT_START_EQUITY, usdt_total)
    bot_usdt = state["start_equity"] + usdt_total - state["usdt_baseline"]   # this bot's own USDT
    cash = max(0.0, min(free_usdt, bot_usdt))
    equity = bot_usdt + sum(p["amount"] * prices.get(s, p["entry"])
                            for s, p in state["positions"].items())
    if state.get("day") != today or not state.get("day_start_equity"):
        state.update(day=today, day_start_equity=equity)
    day_pnl = equity / state["day_start_equity"] - 1

    if USE_ST:
        supertrend_exits(ex, state)

    btc_ok, btc_close, btc_ema = True, None, None
    if config.BTC_FILTER and not USE_ST:
        btc_ok, btc_close, btc_ema = btc_uptrend(closed_candles(ex, "BTC/USDT", limit=1000))
    state["btc_filter"] = {"ok": btc_ok, "close": btc_close, "ema": btc_ema}
    if USE_ST:
        filter_txt = "not used by Supertrend"
    elif not config.BTC_FILTER:
        filter_txt = "disabled"
    elif btc_ok:
        filter_txt = "BTC above EMA%d, buying allowed" % config.BTC_FILTER_EMA
    else:
        filter_txt = "BTC below EMA%d, no new buys" % config.BTC_FILTER_EMA
    log.info("equity %.2f USDT | day PnL %+.2f%% | open: %s | BTC filter %s",
             equity, day_pnl * 100, ", ".join(state["positions"]) or "none", filter_txt)

    cash_before = cash
    if day_pnl <= -config.MAX_DAILY_LOSS:
        log.warning("Daily loss limit reached - no new trades until tomorrow (UTC).")
    elif btc_ok:
        for symbol in symbols:
            if len(state["positions"]) >= config.MAX_OPEN_POSITIONS:
                break
            if symbol in state["positions"] or symbol not in prices:
                continue
            if state.get("blocked", {}).get(symbol) == today:
                continue
            try:
                cash -= try_entry(ex, state, symbol, prices[symbol], equity, cash)
            except ccxt.BaseError as e:
                log.error("%s: %s", symbol, e)
            save_state(state)
    # USDT held after this cycle's trades; the dashboard adds live coin values to it
    state["cash_usdt"] = bot_usdt - (cash_before - cash)
    save_state(state)


# ---------- main loop ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="run one full check and exit")
    ap.add_argument("--live", action="store_true", help="allow REAL MONEY when USE_TESTNET=false")
    ap.add_argument("--reset", action="store_true", help="start a fresh SPOT_START_EQUITY budget")
    args = ap.parse_args()

    ex = make_exchange(args.live)
    state = load_state()
    if args.reset:
        if state["positions"]:
            sys.exit("Close the open positions before --reset.")
        state = {"positions": {}, "day": None, "day_start_equity": None, "symbols": [], "symbols_day": None}
        log.info("Reset: new budget of %.2f USDT starts now.", config.SPOT_START_EQUITY)
    tf_sec = ex.parse_timeframe(config.TIMEFRAME)
    if USE_ST:
        log.info("Strategy: Supertrend(%d, %g) long only, stop -%.1f ATR, sell on down-flip or after %dh | "
                 "%s candles, risk %.1f%%, max %d positions",
                 config.SPOT_ST_PERIOD, config.SPOT_ST_MULT, config.SPOT_ST_STOP_ATR, MAX_HOURS,
                 config.TIMEFRAME, config.RISK_PER_TRADE * 100, config.MAX_OPEN_POSITIONS)
    else:
        log.info("Strategy: dip-buying RSI%d < %d, target +%.1f ATR, stop -%.1f ATR, max %dh, BTC filter %s | "
                 "%s candles, risk %.1f%%, max %d positions",
                 config.DIP_RSI_PERIOD, config.DIP_RSI_ENTRY, config.DIP_TARGET_ATR, config.DIP_STOP_ATR,
                 config.DIP_MAX_HOURS, "on" if config.BTC_FILTER else "off", config.TIMEFRAME,
                 config.RISK_PER_TRADE * 100, config.MAX_OPEN_POSITIONS)

    last_candle = None
    while True:
        try:
            manage_positions(ex, state)
            candle = int((time.time() - 5) // tf_sec)   # 5s grace so Binance has closed the candle
            if candle != last_candle:
                candle_step(ex, state)
                last_candle = candle
                log.info("Next entry check at %s, exits checked every %ds",
                         datetime.fromtimestamp((candle + 1) * tf_sec + 5).strftime("%H:%M:%S"),
                         config.EXIT_CHECK_SECONDS)
            save_state(state)
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
            log.warning("Network problem, will retry: %s", e)
        except ccxt.BaseError as e:
            log.error("Exchange error: %s", e)
        if args.once:
            break
        to_candle = tf_sec - (time.time() % tf_sec) + 5
        time.sleep(max(1, min(config.EXIT_CHECK_SECONDS, to_candle)))


if __name__ == "__main__":
    main()
