from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class PaperRiskConfig:
    target_notional_usd: float = 1000.0
    max_notional_usd: float = 3000.0
    allocated_capital_usd: float = 3000.0
    min_edge_margin: float = 0.22
    exit_threshold: float = 0.30
    min_hold_ticks: int = 80
    stop_loss_bps: float = 15.0
    max_session_loss_pct: float = 0.02


class LivePaperTrader:
    """
    Notional-normalized paper-trading execution & risk manager with:
      - Dynamic clip sizing (target_notional_usd / mid_price) capped at max_notional_usd
      - Directional probability margin filter: |P(Up) - P(Down)| >= min_edge_margin and max > P(Flat)
      - Hard per-trade stop-loss (-15 bps)
      - Session drawdown circuit breaker (-2.0% of allocated capital)
    """

    def __init__(self, config: PaperRiskConfig = PaperRiskConfig()):
        self.cfg = config
        self.inventory: float = 0.0
        self.cash: float = 0.0
        self.avg_entry_price: float = 0.0
        self.last_entry_t: int = -config.min_hold_ticks
        self.circuit_breaker_active: bool = False

    def _flatten(self, bid_p_1: float, ask_p_1: float) -> str:
        if self.inventory > 0.0:
            self.cash += self.inventory * bid_p_1
            self.inventory = 0.0
            self.avg_entry_price = 0.0
            return "SELL"
        if self.inventory < 0.0:
            self.cash -= abs(self.inventory) * ask_p_1
            self.inventory = 0.0
            self.avg_entry_price = 0.0
            return "BUY"
        return "HOLD"

    def step(
        self,
        tick_idx: int,
        bid_p_1: float,
        ask_p_1: float,
        p_down: float,
        p_flat: float,
        p_up: float,
    ) -> Dict[str, Any]:
        mid_price = 0.5 * (bid_p_1 + ask_p_1)
        signal = "HOLD"

        # 1. Check session drawdown circuit breaker before any new entry
        cur_equity = self.cash + self.inventory * mid_price
        max_loss_usd = -abs(self.cfg.max_session_loss_pct) * self.cfg.allocated_capital_usd
        if not self.circuit_breaker_active and cur_equity <= max_loss_usd:
            self.circuit_breaker_active = True
            if self.inventory != 0.0:
                signal = self._flatten(bid_p_1, ask_p_1)

        if self.circuit_breaker_active:
            if self.inventory != 0.0:
                signal = self._flatten(bid_p_1, ask_p_1)
            cumulative_pnl = self.cash + self.inventory * mid_price
            return {
                "signal": signal,
                "inventory": round(float(self.inventory), 4),
                "notional_usd": round(abs(float(self.inventory)) * mid_price, 2),
                "cumulative_pnl": float(cumulative_pnl),
                "circuit_breaker_active": True,
            }

        # 2. Check hard per-trade stop-loss (-15 bps)
        stop_triggered = False
        if self.inventory != 0.0 and self.avg_entry_price > 0.0:
            unrealized_bps = (
                ((mid_price - self.avg_entry_price) / self.avg_entry_price) * 1e4
                if self.inventory > 0.0
                else ((self.avg_entry_price - mid_price) / self.avg_entry_price) * 1e4
            )
            if unrealized_bps <= -abs(self.cfg.stop_loss_bps):
                signal = self._flatten(bid_p_1, ask_p_1)
                stop_triggered = True

        # 3. Directional signal evaluation with probability margin filter
        if not stop_triggered and mid_price > 0.0:
            clip_qty = round(self.cfg.target_notional_usd / mid_price, 4)
            edge_ok = (abs(p_up - p_down) >= self.cfg.min_edge_margin) and (
                max(p_up, p_down) > p_flat
            )
            can_close = (tick_idx - self.last_entry_t) >= self.cfg.min_hold_ticks

            if self.inventory == 0.0:
                if edge_ok and clip_qty > 0.0 and (clip_qty * mid_price <= self.cfg.max_notional_usd + 1e-6):
                    if p_up > p_down:
                        self.inventory = clip_qty
                        self.cash -= ask_p_1 * clip_qty
                        self.avg_entry_price = ask_p_1
                        self.last_entry_t = tick_idx
                        signal = "BUY"
                    else:
                        self.inventory = -clip_qty
                        self.cash += bid_p_1 * clip_qty
                        self.avg_entry_price = bid_p_1
                        self.last_entry_t = tick_idx
                        signal = "SELL"
            elif self.inventory > 0.0:
                if can_close and ((edge_ok and p_down > p_up) or p_up < self.cfg.exit_threshold):
                    signal = self._flatten(bid_p_1, ask_p_1)
                elif (
                    edge_ok
                    and p_up > p_down
                    and (abs(self.inventory + clip_qty) * mid_price <= self.cfg.max_notional_usd + 1e-6)
                ):
                    prev_inv = self.inventory
                    new_inv = round(prev_inv + clip_qty, 4)
                    self.avg_entry_price = (prev_inv * self.avg_entry_price + clip_qty * ask_p_1) / new_inv
                    self.inventory = new_inv
                    self.cash -= ask_p_1 * clip_qty
                    signal = "BUY"
            else:  # self.inventory < 0.0
                if can_close and ((edge_ok and p_up > p_down) or p_down < self.cfg.exit_threshold):
                    signal = self._flatten(bid_p_1, ask_p_1)
                elif (
                    edge_ok
                    and p_down > p_up
                    and (abs(self.inventory - clip_qty) * mid_price <= self.cfg.max_notional_usd + 1e-6)
                ):
                    prev_abs = abs(self.inventory)
                    new_inv = round(self.inventory - clip_qty, 4)
                    self.avg_entry_price = (prev_abs * self.avg_entry_price + clip_qty * bid_p_1) / abs(new_inv)
                    self.inventory = new_inv
                    self.cash += bid_p_1 * clip_qty
                    signal = "SELL"

        # 4. Re-check session drawdown circuit breaker after MTM update
        cumulative_pnl = self.cash + self.inventory * mid_price
        if not self.circuit_breaker_active and cumulative_pnl <= max_loss_usd:
            self.circuit_breaker_active = True
            if self.inventory != 0.0:
                signal = self._flatten(bid_p_1, ask_p_1)
                cumulative_pnl = self.cash

        return {
            "signal": signal,
            "inventory": round(float(self.inventory), 4),
            "notional_usd": round(abs(float(self.inventory)) * mid_price, 2),
            "cumulative_pnl": float(cumulative_pnl),
            "circuit_breaker_active": bool(self.circuit_breaker_active),
        }
