"""Backtrader version of the strategy.

Rules (long only, spot):
  ENTRY  fast EMA crosses above slow EMA and RSI < RSI_MAX_ENTRY
  STOP   entry - STOP_ATR_MULT * ATR      (sized so hitting it loses 1% of equity)
  TARGET entry + TARGET_ATR_MULT * ATR
  EXIT   also exit early if fast EMA crosses back below slow EMA
"""
import backtrader as bt

import config
from risk.position import position_size


class EmaRsiStrategy(bt.Strategy):
    params = dict(
        fast=config.FAST_EMA,
        slow=config.SLOW_EMA,
        rsi_period=config.RSI_PERIOD,
        rsi_max=config.RSI_MAX_ENTRY,
        atr_period=config.ATR_PERIOD,
        stop_mult=config.STOP_ATR_MULT,
        target_mult=config.TARGET_ATR_MULT,
        risk_pct=config.RISK_PER_TRADE,
        max_pos_pct=config.MAX_POSITION_PCT,
        trend_period=0,     # >0: only buy when price is above this EMA (e.g. 200)
        trail_mult=0.0,     # >0: trailing stop of trail_mult*ATR instead of fixed stop + target
        verbose=False,
    )

    def __init__(self):
        fast = bt.ind.EMA(period=self.p.fast)
        slow = bt.ind.EMA(period=self.p.slow)
        self.trend = bt.ind.EMA(period=self.p.trend_period) if self.p.trend_period else None
        self.cross = bt.ind.CrossOver(fast, slow)
        self.rsi = bt.ind.RSI(period=self.p.rsi_period)
        self.atr = bt.ind.ATR(period=self.p.atr_period)
        self.bracket = []

    def log(self, msg):
        if self.p.verbose:
            print(f"{self.data.datetime.datetime(0)}  {msg}")

    def notify_order(self, order):
        if order.status == order.Completed:
            side = "BUY " if order.isbuy() else "SELL"
            self.log(f"{side} {order.executed.size:.5f} @ {order.executed.price:.2f}")
        if not order.alive() and order in self.bracket:
            self.bracket.remove(order)

    def notify_trade(self, trade):
        if trade.isclosed:
            self.log(f"TRADE CLOSED  PnL after fees: {trade.pnlcomm:.2f}")

    def next(self):
        if self.bracket and not self.position:
            return  # entry order still pending

        if not self.position:
            trend_ok = self.trend is None or self.data.close[0] > self.trend[0]
            if self.cross[0] > 0 and self.rsi[0] < self.p.rsi_max and trend_ok:
                entry = self.data.close[0]
                stop_dist = (self.p.trail_mult or self.p.stop_mult) * self.atr[0]
                stop = entry - stop_dist
                target = entry + self.p.target_mult * self.atr[0]
                size = position_size(self.broker.getvalue(), self.broker.getcash(),
                                     entry, stop, self.p.risk_pct, self.p.max_pos_pct)
                if size > 0 and self.p.trail_mult:
                    # stop follows the price up, stays stop_dist below the highest close; no target
                    orders = self.buy_bracket(
                        size=size, exectype=bt.Order.Market,
                        stopprice=stop, stopexec=bt.Order.StopTrail,
                        stopargs=dict(trailamount=stop_dist), limitexec=None)
                    self.bracket = [o for o in orders if o is not None]  # no take-profit order
                elif size > 0:
                    self.bracket = list(self.buy_bracket(
                        size=size, exectype=bt.Order.Market,
                        stopprice=stop, limitprice=target))
                    self.log(f"SIGNAL entry~{entry:.2f} stop {stop:.2f} target {target:.2f}")
        elif self.cross[0] < 0:
            for o in list(self.bracket):
                self.cancel(o)
            self.close()
            self.log("EXIT on bearish crossover")
