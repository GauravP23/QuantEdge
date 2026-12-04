#pragma once

#include <cstdint>

#include "quantedge/matching/Order_Book.hpp"
#include "quantedge/types.hpp"

namespace quantedge {

struct ExecutionConfig {
    double commission_bps = 0.5;
    double initial_capital = 100'000.0;
    int max_position_units = 500;
    // Fraction of displayed top-of-book size made available to our order.
    double liquidity_fraction = 10.0;
};

struct ExecutionStats {
    double total_return = 0.0;
    double buy_hold_return = 0.0;
    double final_equity = 0.0;
    double max_drawdown = 0.0;
    double win_rate = 0.0;
    double avg_trade_return = 0.0;
    double fees = 0.0;
    double fill_rate = 0.0;
    double avg_fill_price = 0.0;
    double avg_slippage_bps = 0.0;
    double max_slippage_bps = 0.0;
    std::int64_t orders = 0;
    std::int64_t fills = 0;
    std::int64_t partial_fills = 0;
    std::int64_t rejected_orders = 0;
    std::int64_t clipped_orders = 0;
    std::int64_t requested_units = 0;
    std::int64_t unfilled_units = 0;
    std::int64_t volume = 0;
    std::int64_t trades = 0;
    std::int64_t closed_trades = 0;
    std::int64_t wins = 0;
    int max_position = 0;
    int position = 0;
};

/// Executes signed unit deltas against a price-time-priority matching engine.
///
/// For each order, synthetic top-of-book liquidity is inserted as a resting
/// limit order, the strategy market order is matched, and remaining liquidity is
/// cancelled. This exercises real book matching, partial fills and queue logic
/// without pretending the replay data contains individual market participants.
class ExecutionSimulator {
public:
    explicit ExecutionSimulator(ExecutionConfig config = {});

    /// Move position by delta_units (+buy / -sell). Returns filled units signed.
    int execute(int delta_units, const Event& event);

    void mark(double mid);
    void finalize(double mid);
    ExecutionStats stats() const;

    int position() const { return position_; }
    double equity() const { return equity_; }
    double cash() const { return cash_; }
    double last_fill_price() const { return last_fill_price_; }

private:
    struct FillResult {
        int signed_units = 0;
        double notional = 0.0;
        std::int64_t fill_events = 0;
        double last_price = 0.0;
    };

    void on_fill(bool buy, std::int64_t quantity, double price, double fee);
    void update_equity(double mid);
    static std::int64_t to_ticks(double price);

    ExecutionConfig config_;
    Order_Book book_;
    std::int64_t next_id_ = 1;
    int position_ = 0;
    int max_position_seen_ = 0;
    double cash_ = 0.0;
    double equity_ = 0.0;
    double peak_ = 0.0;
    double max_drawdown_ = 0.0;
    double first_mid_ = 0.0;
    double last_mid_ = 0.0;
    double entry_avg_ = 0.0;
    double entry_fee_ = 0.0;
    double trade_return_sum_ = 0.0;
    double fees_ = 0.0;
    double fill_notional_ = 0.0;
    double slippage_weighted_ = 0.0;
    double max_slippage_bps_ = 0.0;
    double last_fill_price_ = 0.0;
    double last_order_notional_ = 0.0;
    std::int64_t last_order_filled_ = 0;
    std::int64_t orders_ = 0;
    std::int64_t fill_events_ = 0;
    std::int64_t partial_fills_ = 0;
    std::int64_t rejected_orders_ = 0;
    std::int64_t clipped_orders_ = 0;
    std::int64_t requested_units_ = 0;
    std::int64_t volume_ = 0;
    std::int64_t closed_ = 0;
    std::int64_t wins_ = 0;
    bool marked_ = false;
};

}  // namespace quantedge
