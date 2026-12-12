from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class ExecutionConfig:
    entry_threshold: float = 0.55
    exit_threshold: float = 0.45
    max_inventory: int = 100
    lot_size: int = 10
    taker_fee_bps: float = 0.05
    maker_fee_bps: float = 0.0
    latency_ms: float = 0.0
    min_hold_ticks: int = 80
    execution_mode: str = "queue_aware_limit"  # "queue_aware_limit", "passive_limit", or "taker"
    limit_ttl_ticks: int = 100
    stop_loss_bps: float = 0.0
    min_edge_margin: float = 0.0
    target_notional_usd: float = 0.0
    max_notional_usd: float = 0.0
    allocated_capital_usd: float = 3000.0
    max_session_loss_pct: float = 0.0


class LOBExecutionSimulator:
    """
    Event-driven Limit Order Book execution simulator supporting:
      - "taker": immediate spread crossing at ask_p_1 / bid_p_1
      - "passive_limit": naive touch fill when opposing quote or mid crosses limit price
      - "queue_aware_limit": FIFO queue-position fill requiring depleted_volume >= initial_queue_ahead
    """

    def __init__(self, config: ExecutionConfig = ExecutionConfig()):
        if config.execution_mode not in ("taker", "passive_limit", "queue_aware_limit"):
            raise ValueError(
                f"Invalid execution_mode '{config.execution_mode}'. "
                "Must be 'taker', 'passive_limit', or 'queue_aware_limit'."
            )
        self.cfg = config

    def _compute_1s_sharpe(self, timestamps: np.ndarray, equity_curve: np.ndarray) -> float:
        if len(timestamps) < 2:
            return 0.0
        sec_bins = np.floor(timestamps - timestamps[0]).astype(np.int64)
        total_secs = int(sec_bins[-1]) + 1
        if total_secs < 2:
            return 0.0

        sec_equity = np.full(total_secs, np.nan, dtype=np.float64)
        for idx, b in enumerate(sec_bins):
            sec_equity[b] = equity_curve[idx]

        if np.isnan(sec_equity[0]):
            sec_equity[0] = 0.0
        for s in range(1, total_secs):
            if np.isnan(sec_equity[s]):
                sec_equity[s] = sec_equity[s - 1]

        sec_returns = np.diff(sec_equity)
        std = float(np.std(sec_returns))
        if std <= 1e-12:
            return 0.0
        mean = float(np.mean(sec_returns))
        annualization = np.sqrt(252.0 * 6.5 * 3600.0)
        return float((mean / std) * annualization)

    def run(
        self,
        timestamps: np.ndarray,
        bid_p_1: np.ndarray,
        ask_p_1: np.ndarray,
        probs: np.ndarray,
        bid_v_1: Optional[np.ndarray] = None,
        ask_v_1: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Simulates order execution over aligned test ticks.
        probs shape: (N, 3) -> [P(Down), P(Stationary), P(Up)].
        """
        n = len(timestamps)
        assert len(bid_p_1) == n and len(ask_p_1) == n and len(probs) == n
        if bid_v_1 is None:
            bid_v_1 = np.ones(n, dtype=np.float64)
        if ask_v_1 is None:
            ask_v_1 = np.ones(n, dtype=np.float64)

        cash = 0.0
        inventory = 0
        avg_entry_price = 0.0
        entry_tick: Optional[int] = None
        total_fees = 0.0
        num_trades = 0
        closed_trades = 0
        winning_trades = 0
        orders_posted = 0
        orders_filled = 0

        equity_curve = np.zeros(n, dtype=np.float64)
        pending_taker: Optional[Tuple[int, int]] = None
        pending_limit: Optional[Dict[str, Any]] = None

        latency_sec = self.cfg.latency_ms / 1000.0
        lot = self.cfg.lot_size
        taker_fee_rate = self.cfg.taker_fee_bps * 1e-4
        maker_fee_rate = self.cfg.maker_fee_bps * 1e-4

        def execute_fill(tick_i: int, side: int, fill_price: float, fee_rate: float) -> None:
            nonlocal cash, inventory, avg_entry_price, entry_tick, total_fees
            nonlocal num_trades, closed_trades, winning_trades

            qty = side * lot
            if inventory + qty > self.cfg.max_inventory or inventory + qty < -self.cfg.max_inventory:
                return

            fee = fee_rate * fill_price * lot
            total_fees += fee
            num_trades += 1

            prev_inv = inventory
            new_inv = prev_inv + qty
            if prev_inv != 0 and (prev_inv * side < 0):
                closed_qty = min(abs(prev_inv), lot)
                realized = (
                    (fill_price - avg_entry_price) * closed_qty
                    if prev_inv > 0
                    else (avg_entry_price - fill_price) * closed_qty
                ) - fee
                closed_trades += 1
                if realized > 0.0:
                    winning_trades += 1

            if new_inv == 0:
                avg_entry_price = 0.0
                entry_tick = None
            elif prev_inv == 0:
                avg_entry_price = fill_price
                entry_tick = tick_i
            elif prev_inv * new_inv > 0 and abs(new_inv) > abs(prev_inv):
                avg_entry_price = (
                    abs(prev_inv) * avg_entry_price + lot * fill_price
                ) / abs(new_inv)
            elif prev_inv * new_inv < 0:
                avg_entry_price = fill_price
                entry_tick = tick_i

            cash -= qty * fill_price + fee
            inventory = new_inv

        for i in range(n):
            mid_i = 0.5 * (float(bid_p_1[i]) + float(ask_p_1[i]))
            cur_equity = cash + inventory * mid_i
            if (
                self.cfg.max_session_loss_pct > 0.0
                and cur_equity <= -abs(self.cfg.max_session_loss_pct) * self.cfg.allocated_capital_usd
            ):
                if inventory != 0:
                    rem_qty = abs(inventory)
                    flat_p = float(bid_p_1[i] if inventory > 0 else ask_p_1[i])
                    fee = taker_fee_rate * flat_p * rem_qty
                    cash += (rem_qty * flat_p - fee) if inventory > 0 else -(rem_qty * flat_p + fee)
                    total_fees += fee
                    num_trades += 1
                    inventory = 0
                equity_curve[i:] = cash
                break

            # 1a. Execute pending taker order scheduled for tick i
            if pending_taker is not None and pending_taker[0] == i:
                side = pending_taker[1]
                fill_p = float(ask_p_1[i] if side > 0 else bid_p_1[i])
                execute_fill(i, side, fill_p, taker_fee_rate)
                orders_filled += 1
                pending_taker = None

            # 1b. Evaluate pending passive / queue-aware limit order
            if pending_limit is not None:
                post_idx = pending_limit["post_idx"]
                expire_idx = pending_limit["expire_idx"]
                side = pending_limit["side"]
                limit_price = pending_limit["limit_price"]

                if i > post_idx:
                    filled = False
                    if self.cfg.execution_mode == "passive_limit":
                        filled = (
                            (float(ask_p_1[i]) <= limit_price or mid_i <= limit_price)
                            if side > 0
                            else (float(bid_p_1[i]) >= limit_price or mid_i >= limit_price)
                        )
                    else:  # queue_aware_limit
                        if side > 0:
                            if float(ask_p_1[i]) <= limit_price or float(bid_p_1[i]) < limit_price:
                                pending_limit["depleted"] = pending_limit["queue_ahead"]
                            elif float(bid_p_1[i]) == limit_price:
                                cur_v = float(bid_v_1[i])
                                if cur_v < pending_limit["prev_vol"]:
                                    pending_limit["depleted"] += pending_limit["prev_vol"] - cur_v
                                pending_limit["prev_vol"] = cur_v
                        else:
                            if float(bid_p_1[i]) >= limit_price or float(ask_p_1[i]) > limit_price:
                                pending_limit["depleted"] = pending_limit["queue_ahead"]
                            elif float(ask_p_1[i]) == limit_price:
                                cur_v = float(ask_v_1[i])
                                if cur_v < pending_limit["prev_vol"]:
                                    pending_limit["depleted"] += pending_limit["prev_vol"] - cur_v
                                pending_limit["prev_vol"] = cur_v

                        filled = pending_limit["depleted"] >= pending_limit["queue_ahead"]

                    if filled:
                        execute_fill(i, side, limit_price, maker_fee_rate)
                        orders_filled += 1
                        pending_limit = None
                    elif i >= expire_idx:
                        pending_limit = None

            # 2. Evaluate new signal only if no order is currently in-flight
            if pending_taker is None and pending_limit is None and i < n - 1:
                p_down = float(probs[i, 0])
                p_flat = float(probs[i, 1])
                p_up = float(probs[i, 2])
                side = 0
                edge_ok = (abs(p_up - p_down) >= self.cfg.min_edge_margin) and (
                    self.cfg.min_edge_margin == 0.0 or max(p_up, p_down) > p_flat
                )

                hold_elapsed = (i - entry_tick) if entry_tick is not None else 0
                can_close = hold_elapsed >= self.cfg.min_hold_ticks
                if not can_close and self.cfg.stop_loss_bps > 0.0 and inventory != 0:
                    unrealized_bps = (
                        ((mid_i - avg_entry_price) / avg_entry_price) * 1e4
                        if inventory > 0
                        else ((avg_entry_price - mid_i) / avg_entry_price) * 1e4
                    )
                    if unrealized_bps <= -self.cfg.stop_loss_bps:
                        can_close = True

                if inventory == 0:
                    if edge_ok and p_up > self.cfg.entry_threshold and p_up > p_down:
                        side = 1
                    elif edge_ok and p_down > self.cfg.entry_threshold and p_down > p_up:
                        side = -1
                elif inventory > 0:
                    if can_close and (p_down > self.cfg.entry_threshold or p_up < self.cfg.exit_threshold):
                        side = -1
                    elif (
                        p_up > self.cfg.entry_threshold
                        and inventory + lot <= self.cfg.max_inventory
                    ):
                        side = 1
                else:
                    if can_close and (p_up > self.cfg.entry_threshold or p_down < self.cfg.exit_threshold):
                        side = 1
                    elif (
                        p_down > self.cfg.entry_threshold
                        and inventory - lot >= -self.cfg.max_inventory
                    ):
                        side = -1

                if side != 0:
                    target_time = timestamps[i] + latency_sec
                    exec_idx = int(np.searchsorted(timestamps, target_time, side="left"))

                    if self.cfg.execution_mode == "taker":
                        orders_posted += 1
                        if exec_idx == i:
                            fill_p = float(ask_p_1[i] if side > 0 else bid_p_1[i])
                            execute_fill(i, side, fill_p, taker_fee_rate)
                            orders_filled += 1
                        elif exec_idx < n:
                            pending_taker = (exec_idx, side)
                        else:
                            orders_posted -= 1
                    else:  # passive_limit or queue_aware_limit
                        if exec_idx < n - 1:
                            limit_price = float(bid_p_1[exec_idx] if side > 0 else ask_p_1[exec_idx])
                            init_q = float(bid_v_1[exec_idx] if side > 0 else ask_v_1[exec_idx])
                            expire_idx = min(n - 1, exec_idx + self.cfg.limit_ttl_ticks)
                            pending_limit = {
                                "post_idx": exec_idx,
                                "expire_idx": expire_idx,
                                "side": side,
                                "limit_price": limit_price,
                                "queue_ahead": init_q,
                                "depleted": 0.0,
                                "prev_vol": init_q,
                            }
                            orders_posted += 1

            # 3. Force-flatten any remaining open inventory at the final tick
            if i == n - 1 and inventory != 0:
                rem_qty = abs(inventory)
                if inventory > 0:
                    flat_price = float(bid_p_1[i])
                    fee = taker_fee_rate * flat_price * rem_qty
                    realized = (flat_price - avg_entry_price) * rem_qty - fee
                    cash += rem_qty * flat_price - fee
                else:
                    flat_price = float(ask_p_1[i])
                    fee = taker_fee_rate * flat_price * rem_qty
                    realized = (avg_entry_price - flat_price) * rem_qty - fee
                    cash -= rem_qty * flat_price + fee

                total_fees += fee
                num_trades += 1
                closed_trades += 1
                if realized > 0.0:
                    winning_trades += 1
                inventory = 0
                avg_entry_price = 0.0
                entry_tick = None

            equity_curve[i] = cash + inventory * mid_i

        net_pnl = float(cash)
        gross_pnl = float(net_pnl + total_fees)
        win_rate = float(winning_trades / closed_trades) if closed_trades > 0 else 0.0
        fill_rate = float(orders_filled / orders_posted) if orders_posted > 0 else 0.0

        peaks = np.maximum.accumulate(np.insert(equity_curve, 0, 0.0))[1:]
        max_drawdown = float(np.max(peaks - equity_curve)) if n > 0 else 0.0
        sharpe_ratio = self._compute_1s_sharpe(timestamps, equity_curve)

        return {
            "net_pnl": net_pnl,
            "gross_pnl": gross_pnl,
            "total_fees": float(total_fees),
            "num_trades": int(num_trades),
            "orders_posted": int(orders_posted),
            "orders_filled": int(orders_filled),
            "fill_rate": fill_rate,
            "win_rate": win_rate,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe_ratio,
            "equity_curve": equity_curve,
        }
