"""Hourly Solana Trading Bot Sprint -- paper-only bars-replay/v1 entry.

Strategy (deterministic, stdlib only, no network, no keys, no real orders:
this only answers the make.fun replay harness on stdin/stdout):

- Every 12 hourly bars (first decision once 12 bars of history exist),
  score each of the 7 symbols by volatility-normalised momentum:
  0.45 * z(4h log return) + 0.55 * z(12h log return), where z divides
  by trailing hourly volatility * sqrt(lookback).
- Hold up to 4 symbols scoring above +0.1, each targeted at 24.5% of
  equity (just under the 25% weight cap); the rest stays in cash, so
  exposure scales with how many symbols are actually trending up.
- If nothing clears the bar, take small 6% probe positions in the two
  least-bad symbols instead of sitting fully in cash (keeps the bot
  trading and catches reversals early).
- Hourly stop: exit a position whose close is 3.5% below its entry
  reference price, checked between rebalances.
- Rebalances sell first and buy on the next bar, because a sell's
  proceeds never fund a buy in the same reply.

Chosen from rolling 72h windows of the dev dataset plus a mirrored
(uptrend) stress of the same windows: 12-bar rebalancing with an
absolute-momentum filter beat equal-weight buy-and-hold in most
downtrend windows while keeping meaningful upside exposure, and the
stop kept drawdowns in single digits. Paper money only.
"""

import json
import math
import sys

REBALANCE_EVERY = 12
FIRST_DECISION_BARS = 12
MAX_HOLDINGS = 4
SCORE_THRESHOLD = 0.1
TARGET_WEIGHT = 0.245
PROBE_WEIGHT = 0.06
STOP_LOSS = 0.035
MAX_SLIPPAGE_BPS = 500
MIN_TRADE_USD = 25.0


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}  # float prices
        self.last_close_int = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}  # symbol -> qty (int, qty_scale units)
        self.entry_ref = {}  # symbol -> float price when bought
        self.pending_buys = None  # target weights to buy next bar
        self.order_counter = 0
        self.first_age = max(0, FIRST_DECISION_BARS - self.warmup)

    # --- accounting helpers -------------------------------------------------
    def value_units(self, symbol, qty):
        price = self.last_close_int.get(symbol)
        if not price or not qty:
            return 0
        m = self.meta[symbol]
        return qty * price * 10 ** self.quote_scale // 10 ** (m["qty_scale"] + m["price_scale"])

    def qty_for_value(self, symbol, value_units):
        price = self.last_close_int.get(symbol)
        if not price:
            return 0
        m = self.meta[symbol]
        return value_units * 10 ** (m["qty_scale"] + m["price_scale"]) // (
            price * 10 ** self.quote_scale
        )

    def next_id(self):
        self.order_counter += 1
        return "o%d" % self.order_counter

    def buy_order(self, symbol, notional_units):
        return {
            "side": "buy",
            "client_id": self.next_id(),
            "symbol": symbol,
            "notional_quote_units": str(int(notional_units)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def sell_order(self, symbol, qty):
        return {
            "side": "sell",
            "client_id": self.next_id(),
            "symbol": symbol,
            "qty": str(int(qty)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    # --- signal -------------------------------------------------------------
    def scores(self):
        out = {}
        for symbol in self.symbols:
            closes = self.closes[symbol]
            if len(closes) <= 12:
                continue
            logp = [math.log(c) for c in closes]
            rets = [logp[i] - logp[i - 1] for i in range(max(1, len(logp) - 24), len(logp))]
            mean = sum(rets) / len(rets)
            vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or 0.01
            score = 0.0
            for lookback, weight in ((4, 0.45), (12, 0.55)):
                score += weight * (logp[-1] - logp[-1 - lookback]) / (vol * math.sqrt(lookback))
            out[symbol] = score
        return out

    def target_weights(self):
        scores = self.scores()
        if not scores:
            return {}
        ranked = sorted(scores, key=lambda s: (-scores[s], s))
        chosen = [s for s in ranked if scores[s] > SCORE_THRESHOLD][:MAX_HOLDINGS]
        if chosen:
            return {s: TARGET_WEIGHT for s in chosen}
        return {s: PROBE_WEIGHT for s in ranked[:2]}

    # --- order construction ---------------------------------------------------
    def rebalance_orders(self, target):
        """Sells now; buys now only if nothing was sold, else next bar."""
        min_units = int(MIN_TRADE_USD * 10 ** self.quote_scale)
        sells = []
        for symbol, qty in sorted(self.positions.items()):
            current = self.value_units(symbol, qty)
            want = int(target.get(symbol, 0.0) * self.equity)
            if current - want > min_units:
                sell_qty = qty if want == 0 else min(qty, self.qty_for_value(symbol, current - want))
                if sell_qty > 0:
                    sells.append(self.sell_order(symbol, sell_qty))
                    if want == 0:
                        self.entry_ref.pop(symbol, None)
        if sells:
            self.pending_buys = target
            return sells
        return self.buy_orders(target)

    def buy_orders(self, target):
        min_units = int(MIN_TRADE_USD * 10 ** self.quote_scale)
        min_notional = int(self.hello["fees"]["min_notional_quote_units"])
        weight_cap = self.hello["caps"]["max_weight_bps"] * self.equity // 10000
        cash_left = int(self.cash * 0.995)
        orders = []
        for symbol in sorted(target, key=lambda s: -target[s]):
            current = self.value_units(symbol, self.positions.get(symbol, 0))
            want = int(target[symbol] * self.equity)
            room = weight_cap - current
            amount = min(want - current, room, cash_left)
            if amount > max(min_units, min_notional):
                orders.append(self.buy_order(symbol, amount))
                cash_left -= amount
                if symbol not in self.positions and self.closes[symbol]:
                    self.entry_ref[symbol] = self.closes[symbol][-1]
        return orders

    def stop_orders(self):
        orders = []
        for symbol, qty in sorted(self.positions.items()):
            ref = self.entry_ref.get(symbol)
            closes = self.closes[symbol]
            if ref and closes and closes[-1] < ref * (1.0 - STOP_LOSS):
                orders.append(self.sell_order(symbol, qty))
                self.entry_ref.pop(symbol, None)
        return orders

    # --- harness loop ---------------------------------------------------------
    def on_batch(self, batch):
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol in self.meta:
                self.last_close_int[symbol] = int(bar["c"])
                self.closes[symbol].append(int(bar["c"]) / 10 ** self.meta[symbol]["price_scale"])
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: int(p["qty"]) for p in account["positions"] if int(p["qty"]) > 0
        }
        seq = batch["seq"]
        if seq < self.warmup:
            return []
        age = seq - self.warmup
        if self.pending_buys is not None:
            target, self.pending_buys = self.pending_buys, None
            return self.buy_orders(target)
        if age >= self.first_age and (age - self.first_age) % REBALANCE_EVERY == 0:
            return self.rebalance_orders(self.target_weights())
        return self.stop_orders()


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.on_batch(msg)
            sys.stdout.write(
                json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders}) + "\n"
            )
            sys.stdout.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
