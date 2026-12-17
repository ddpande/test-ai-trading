# Crypto Trading Agent (Binance + backtrader)

A starter trading bot. It trades the **20 most-traded USDT coins on Binance** (re-picked daily, stablecoins excluded) on **1h candles**, long only. It risks **1% of equity per trade**, with **at most 5 coins held at once**. Set `SYMBOLS`, `TOP_N` and `MAX_OPEN_POSITIONS` in `config.py`.

**Strategy (`SPOT_STRATEGY = "supertrend"`, 1h, long only):** buy when a coin's Supertrend(14, 3.5) line flips up,
sell when it points down again. Stop-loss = 2×ATR below entry (placed on Binance), and it sells after 7 days at the latest.
Backtest Dec 2024 - Dec 2026 (`backtest/supertrend_spot_test.py`, 0.3% round trip, 1% risk): +45% / -6%,
max drawdown 135%, 11 of 25 months positive - weak, treat it as an experiment.

The old **dip-buying** strategy is still there (`SPOT_STRATEGY = "dip"`): buy when RSI(14) < 30 while BTC is above
its 200-candle EMA, take-profit 1.5×ATR, stop 3×ATR, sell after 48 hours. It won 63–70% of trades but lost about 1% a year after fees.
Exits are checked every minute. Change any of these in `config.py`.

**Budget:** the spot bot trades as if it had **500 USDT** (`SPOT_START_EQUITY`), even if the testnet account holds more.
Its equity = 500 + its own profit/loss. Start a fresh budget with `python execution/paper_trader.py --reset`.

Research scripts: `backtest/compare.py`, `backtest/optimize.py`, `backtest/test_strategies.py`, `backtest/test_highwin.py`.

## Setup
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env   # then put your TESTNET keys in .env
```

## Step 1 — Backtest
```powershell
python backtest/run_backtest.py            # downloads 1 year of data, runs the test
python backtest/run_backtest.py --verbose  # print every trade
python backtest/run_backtest.py --plot     # chart
```
Compare the strategy against buy & hold, and look at max drawdown. Tune `config.py` carefully, because heavy tuning overfits the past.

## Step 2 — Paper trade (Binance Spot Testnet, fake money)
1. Go to https://testnet.binance.vision, log in with GitHub and generate an HMAC key.
2. Put the key and secret in `.env` as `BINANCE_TESTNET_API_KEY` / `BINANCE_TESTNET_API_SECRET`.
3. Run:
```powershell
python execution/paper_trader.py --once   # single check, to test the connection
python execution/paper_trader.py          # runs continuously
```
Logs are written to `logs/trader.log` and the position state to `logs/state.json`.
Run it for several weeks and compare the results with the backtest.

## Monitoring dashboard
```powershell
python dashboard/app.py    # then open http://127.0.0.1:8050
```
It shows equity, open positions, trades, signals for each coin and the bot log. It is read-only, needs no API keys, and refreshes every 15 seconds.

## Step 3 — Real money (only after paper trading works)
Set `USE_TESTNET=false` and add real keys. Use **Spot trading permission only, no withdrawals, and an IP whitelist**.
Then run `python execution/paper_trader.py --live`. It asks you to type a confirmation.
Start with a small amount.

## Layout
```
config.py               all settings (symbol, timeframe, risk, strategy params)
data/fetch.py           download candles from Binance
strategy/ema_rsi.py     strategy for backtrader
strategy/signals.py     same rules in pandas, for the live/paper trader
risk/position.py        1%-risk position sizing
backtest/run_backtest.py
execution/paper_trader.py
```

This is educational software, not financial advice. Past performance does not predict future results.

## Futures paper bot (experiment): Supertrend 14/3.5, 1h, long + short

`execution/futures_paper_trader.py` is a **local paper trader**: it reads Binance's public futures prices
(no account, no API keys) and simulates every order on this PC. It cannot place real orders.

- LONG when the Supertrend(14, 3.5) line flips green, SHORT when it flips red; exit when it flips back
  (it may reverse at once), or after 7 days.
- Stop-loss 2 x ATR(14), checked every minute against 1-minute candles (a gap fills at the worse price).
- Costs as in the backtest: 0.05% fee + 0.05% slippage per side; real funding rates every 8h.
- 500 USDT paper account, 0.25% risk per trade, 3x margin, max 5 positions, no new trades after -3% in a day.
- Coins: the 50 most-traded crypto perpetuals (no stock or gold contracts), re-picked daily.
- The stop is only watched while the bot runs.

Backtest Dec 2024 - Dec 2026 (`backtest/monthly4_test.py`, with fees and funding, 1% risk):
+21% / +76%, max drawdown 75%, worst month -33%, and only 12 of 25 months positive.
The setting was chosen after seeing both years - treat it as an experiment, not a proven strategy.

    python execution/futures_paper_trader.py --once   # one check
    python execution/futures_paper_trader.py          # run continuously
    python execution/futures_paper_trader.py --reset  # start a fresh paper account

Monitor it at http://127.0.0.1:8050/futures (log: `logs/futures_trader.log`, state: `logs/futures_state.json`).
