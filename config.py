"""Central settings. Backtest and paper trader both read from here,
so the strategy you backtest is the same one you paper trade."""

# Market
# "AUTO" = the TOP_N most-traded USDT pairs on Binance (re-picked every day),
# or give your own list, e.g. ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
SYMBOLS = "AUTO"
TOP_N = 20
QUOTE = "USDT"
# Never trade stablecoins, fiat or leveraged tokens
EXCLUDE_BASES = ["USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USD1", "USDE",
                 "RLUSD", "U", "XUSD", "EUR", "GBP", "TRY", "BRL", "AEUR", "EURI", "PAXG", "WBTC", "WBETH"]
TIMEFRAME = "1h"            # 1m, 5m, 15m, 1h, 4h, 1d  (15m live test ended: backtest -30%/yr)

# Risk
SPOT_START_EQUITY = 500     # spot bot trades as if it had only this much USDT (the testnet balance can be
                            # larger); its equity = this + its own profit/loss. Re-start with --reset
RISK_PER_TRADE = 0.01       # 1% of account equity lost if the stop-loss is hit
MAX_OPEN_POSITIONS = 5      # at most 5 coins held at once -> at most ~5% total at risk
MAX_POSITION_PCT = 0.95     # never put more than 95% of cash into one position
FEE_RATE = 0.001            # Binance spot taker fee 0.1%
MAX_DAILY_LOSS = 0.03       # paper/live trader stops for the day after -3%

# Spot bot strategy: "supertrend" (below) or "dip" (the RSI dip-buying rules after it)
#   supertrend: Supertrend(14, 3.5) on 1h, LONG ONLY (spot cannot short)
#     BUY  when the Supertrend line flips up on a closed candle
#     SELL when it is pointing down again, at the 2 x ATR stop-loss (on Binance), or after 7 days
#     Backtest Dec 2024-Dec 2026 (backtest/supertrend_spot_test.py, 20 spot coins, 0.3% round
#     trip, 1% risk): +45% / -6%, max drawdown 135%, 11 of 25 months positive. Weak: experiment only.
#     The BTC filter is not used (it made the backtest worse: +131% / -117%).
SPOT_STRATEGY = "supertrend"
SPOT_ST_PERIOD = 14
SPOT_ST_MULT = 3.5
SPOT_ST_STOP_ATR = 2.0
SPOT_ST_MAX_HOURS = 168

# Strategy "dip": dip-buying, optionally with a BTC market filter
#   BUY  when RSI(14) < 30 on a closed candle (AND, if BTC_FILTER, BTC is above its 200-candle EMA)
#   SELL at +1.5 ATR (take-profit), -3 ATR (stop-loss on Binance), or after 48 hours
# Backtest Dec 2024-Dec 2026: won 63-70% of trades, but about -1%/year after fees.
DIP_RSI_PERIOD = 14
DIP_RSI_ENTRY = 30
DIP_TARGET_ATR = 1.5
DIP_STOP_ATR = 3.0
DIP_MAX_HOURS = 48
BTC_FILTER = True           # only buy dips while BTC is above its 200-candle EMA
BTC_FILTER_EMA = 200
EXIT_CHECK_SECONDS = 60     # how often the bot checks stop / take-profit / time limit
MIN_TARGET_PCT = 0.005      # skip if take-profit is < 0.5% away (fees are 0.2% per round trip)
MAX_STOP_PCT = 0.15         # skip if stop-loss would be > 15% away (broken / wild market)

# Old strategy: EMA crossover + RSI filter (still used by backtest/compare.py and optimize.py)
FAST_EMA = 20
SLOW_EMA = 50
RSI_PERIOD = 14
RSI_MAX_ENTRY = 70          # don't buy when overbought
ATR_PERIOD = 14
STOP_ATR_MULT = 2.0         # stop-loss  = entry - 2 * ATR
TARGET_ATR_MULT = 3.0       # take-profit = entry + 3 * ATR

# Backtest
STARTING_CASH = 10_000
BACKTEST_DAYS = 365

# ---------------------------------------------------------------------------
# FUTURES paper bot (execution/futures_paper_trader.py) - LOCAL simulation on Binance public prices
#   Supertrend(14, 3.5) on 1h candles, long AND short:
#   LONG  when the Supertrend line flips green (close above it), SHORT when it flips red
#   EXIT  when it flips back (and may reverse straight away), stop-loss 2 x ATR on the exchange,
#         close after 7 days at the latest
# Backtest Dec 2024-Dec 2026 (backtest/monthly4_test.py, 49 coins, fees + funding, 1% risk):
#   14/3.5: +21% / +76%, max drawdown 75%, worst month -33%, only 12 of 25 months positive.
#   (10/3 was +26% / +31% with a 187% drawdown.) Setting picked after seeing both years ->
#   experiment only. Risk is cut to 0.25% per trade.
FUT_TOP_N = 50                  # most-traded crypto perpetuals (no stock/gold contracts)
FUT_MIN_QUOTE_VOLUME = 20e6     # skip coins with < 20M USDT daily volume
FUT_TIMEFRAME = "1h"
FUT_ST_PERIOD = 14
FUT_ST_MULT = 3.5
FUT_STOP_ATR = 2.0
FUT_MAX_HOURS = 168
FUT_RISK_PER_TRADE = 0.0025     # 0.25% of equity lost if the stop is hit
FUT_MAX_OPEN_POSITIONS = 5
FUT_LEVERAGE = 3                # isolated margin; low so the stop is hit long before liquidation
FUT_MAX_DAILY_LOSS = 0.03       # no new trades for the rest of the day after -3%
FUT_START_EQUITY = 500             # paper account size in USDT
