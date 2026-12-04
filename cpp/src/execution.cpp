#include "quantedge/execution.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace quantedge {
namespace {
constexpr double kPriceScale = 10'000.0;  // fixed-point ticks (1e-4)
constexpr double kNotionalBps = 10'000.0;
}  // namespace

std::int64_t ExecutionSimulator::to_ticks(double price) {
    const auto ticks = static_cast<std::int64_t>(std::llround(price * kPriceScale));
    if (ticks < 0 || ticks > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("price outside matching-engine range");
    }
    return ticks;
}

ExecutionSimulator::ExecutionSimulator(ExecutionConfig config) : config_(config) {
    if (config_.commission_bps < 0.0) config_.commission_bps = 0.0;
    if (config_.max_position_units < 1) config_.max_position_units = 1;
    if (config_.liquidity_fraction <= 0.0) config_.liquidity_fraction = 1.0;
    cash_ = config_.initial_capital;
    equity_ = cash_;
}

int ExecutionSimulator::execute(int delta_units, const Event& event) {
    if (delta_units == 0) return 0;
    last_fill_price_ = 0.0;
    last_order_notional_ = 0.0;
    last_order_filled_ = 0;
    const int requested = delta_units;
    const int lower = -config_.max_position_units - position_;
    const int upper = config_.max_position_units - position_;
    delta_units = std::clamp(delta_units, lower, upper);
    if (delta_units == 0) {
        ++rejected_orders_;
        return 0;
    }
    if (delta_units != requested) ++clipped_orders_;

    const bool buy = delta_units > 0;
    const int quantity = std::abs(delta_units);
    const double book_price = buy ? event.ask_price : event.bid_price;
    const double displayed = buy ? event.ask_size : event.bid_size;
    const auto lp_quantity = static_cast<std::uint32_t>(
        std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::llround(displayed * config_.liquidity_fraction)),
            1, std::numeric_limits<std::uint32_t>::max()));

    const std::uint64_t lp_id = static_cast<std::uint64_t>(next_id_++);
    const Order_Id lp_order_id(lp_id);
    const auto lp_result = book_.addLimitOrder(
        lp_order_id, buy ? Side::Sell : Side::Buy,
        Price(static_cast<std::int32_t>(to_ticks(book_price))), Quantity(lp_quantity));
    if (lp_result.result != AddResult::Ok) {
        throw std::runtime_error("failed to insert simulated liquidity");
    }

    ++orders_;
    requested_units_ += quantity;
    const std::uint64_t strategy_id = static_cast<std::uint64_t>(next_id_++);
    const auto result = book_.addMarketOrder(
        Order_Id(strategy_id), buy ? Side::Buy : Side::Sell, Quantity(quantity));

    int filled = 0;
    for (const auto& trade : result.trades) {
        const auto trade_quantity = static_cast<std::int64_t>(trade.getQuantity().value());
        const double price = static_cast<double>(trade.getPrice().value()) / kPriceScale;
        const double notional = static_cast<double>(trade_quantity) * price;
        const double fee = notional * config_.commission_bps / kNotionalBps;

        filled += static_cast<int>(trade_quantity);
        volume_ += trade_quantity;
        fill_notional_ += notional;
        last_order_notional_ += notional;
        ++fill_events_;
        fees_ += fee;
        cash_ += buy ? -notional : notional;
        cash_ -= fee;
        const double mid = 0.5 * (event.bid_price + event.ask_price);
        if (mid > 0.0) {
            const double slippage_bps =
                (buy ? (price - mid) : (mid - price)) / mid * 10'000.0;
            slippage_weighted_ += slippage_bps * static_cast<double>(trade_quantity);
            max_slippage_bps_ = std::max(max_slippage_bps_, slippage_bps);
        }
        on_fill(buy, trade_quantity, price, fee);
    }
    last_order_filled_ = filled;
    if (last_order_filled_ > 0) {
        last_fill_price_ = last_order_notional_ /
                           static_cast<double>(last_order_filled_);
    }

    // Remaining top-of-book liquidity is cancelled; the strategy order never
    // rests because it is a market order.
    (void)book_.cancelOrder(lp_order_id);
    assert(book_.empty() && "execution book should be empty after the order");

    if (filled == 0) {
        ++rejected_orders_;
    } else if (filled < quantity) {
        ++partial_fills_;
    }
    max_position_seen_ = std::max(max_position_seen_, std::abs(position_));
    return buy ? filled : -filled;
}

void ExecutionSimulator::on_fill(bool buy, std::int64_t quantity, double price,
                                 double fee) {
    const std::int64_t signed_quantity = buy ? quantity : -quantity;
    const std::int64_t old_position = position_;

    if (old_position != 0 && ((old_position > 0) != (signed_quantity > 0))) {
        const std::int64_t closing = std::min<std::int64_t>(
            std::abs(signed_quantity), std::abs(old_position));
        const double direction = old_position > 0 ? 1.0 : -1.0;
        const double gross = (price - entry_avg_) * direction *
                             static_cast<double>(closing);
        const double entry_fee_alloc =
            std::abs(old_position) > 0
                ? entry_fee_ * static_cast<double>(closing) /
                      static_cast<double>(std::abs(old_position))
                : 0.0;
        const double exit_fee_alloc =
            std::abs(signed_quantity) > 0
                ? fee * static_cast<double>(closing) /
                      static_cast<double>(std::abs(signed_quantity))
                : 0.0;
        const double net = gross - entry_fee_alloc - exit_fee_alloc;
        trade_return_sum_ +=
            entry_avg_ > 0.0 ? net / (entry_avg_ * static_cast<double>(closing)) : 0.0;
        ++closed_;
        if (net > 0.0) ++wins_;
        entry_fee_ -= entry_fee_alloc;
        position_ = static_cast<int>(old_position - direction * closing);

        const std::int64_t remainder = std::abs(signed_quantity) - closing;
        if (remainder > 0) {
            position_ = static_cast<int>((signed_quantity > 0 ? 1 : -1) * remainder);
            entry_avg_ = price;
            entry_fee_ = fee - exit_fee_alloc;
        } else if (position_ == 0) {
            entry_avg_ = 0.0;
            entry_fee_ = 0.0;
        }
        return;
    }

    if (old_position == 0) {
        position_ = static_cast<int>(signed_quantity);
        entry_avg_ = price;
        entry_fee_ = fee;
        return;
    }

    const auto old_units = static_cast<double>(std::abs(old_position));
    const auto added_units = static_cast<double>(std::abs(signed_quantity));
    entry_avg_ =
        (entry_avg_ * old_units + price * added_units) / (old_units + added_units);
    entry_fee_ += fee;
    position_ = static_cast<int>(old_position + signed_quantity);
}

void ExecutionSimulator::update_equity(double mid) {
    last_mid_ = mid;
    if (!marked_) {
        marked_ = true;
        first_mid_ = mid;
        peak_ = cash_ + static_cast<double>(position_) * mid;
    }
    equity_ = cash_ + static_cast<double>(position_) * mid;
    peak_ = std::max(peak_, equity_);
    if (peak_ > 0.0) {
        max_drawdown_ = std::min(max_drawdown_, equity_ / peak_ - 1.0);
    }
}

void ExecutionSimulator::mark(double mid) { update_equity(mid); }

void ExecutionSimulator::finalize(double mid) { update_equity(mid); }

ExecutionStats ExecutionSimulator::stats() const {
    ExecutionStats out;
    out.total_return = equity_ / config_.initial_capital - 1.0;
    out.final_equity = equity_;
    out.max_drawdown = max_drawdown_;
    out.win_rate = closed_ > 0 ? static_cast<double>(wins_) / closed_ : 0.0;
    out.avg_trade_return = closed_ > 0 ? trade_return_sum_ / closed_ : 0.0;
    out.fees = fees_;
    out.fill_rate = requested_units_ > 0
                        ? static_cast<double>(volume_) /
                              static_cast<double>(requested_units_)
                        : 0.0;
    out.avg_fill_price = volume_ > 0 ? fill_notional_ / static_cast<double>(volume_) : 0.0;
    out.avg_slippage_bps =
        volume_ > 0 ? slippage_weighted_ / static_cast<double>(volume_) : 0.0;
    out.max_slippage_bps = max_slippage_bps_;
    out.orders = orders_;
    out.fills = fill_events_;
    out.partial_fills = partial_fills_;
    out.rejected_orders = rejected_orders_;
    out.clipped_orders = clipped_orders_;
    out.requested_units = requested_units_;
    out.unfilled_units = std::max<std::int64_t>(0, requested_units_ - volume_);
    out.volume = volume_;
    out.trades = orders_;
    out.closed_trades = closed_;
    out.wins = wins_;
    out.max_position = max_position_seen_;
    out.position = position_;
    out.buy_hold_return = first_mid_ > 0.0 ? last_mid_ / first_mid_ - 1.0 : 0.0;
    return out;
}

}  // namespace quantedge
