#include <gtest/gtest.h>

#include "quantedge/execution.hpp"

using quantedge::Event;
using quantedge::ExecutionConfig;
using quantedge::ExecutionSimulator;

namespace {
Event make_event(double bid, double ask, double bid_size = 100.0,
                 double ask_size = 100.0) {
    Event event;
    event.bid_price = bid;
    event.ask_price = ask;
    event.bid_size = bid_size;
    event.ask_size = ask_size;
    event.last_price = 0.5 * (bid + ask);
    event.volume = 100;
    event.label = 0;
    return event;
}
}  // namespace

TEST(ExecutionSimulator, MarketBuyFillsAtAsk) {
    ExecutionConfig config;
    config.commission_bps = 0.0;
    config.max_position_units = 100;
    ExecutionSimulator execution(config);
    const auto event = make_event(99.99, 100.01);
    execution.mark(100.0);
    const int filled = execution.execute(10, event);
    execution.mark(100.0);
    EXPECT_EQ(filled, 10);
    EXPECT_EQ(execution.position(), 10);
    EXPECT_NEAR(execution.cash(), 100'000.0 - 10.0 * 100.01, 1e-6);
    const auto stats = execution.stats();
    EXPECT_EQ(stats.orders, 1);
    EXPECT_EQ(stats.fills, 1);
    EXPECT_EQ(stats.volume, 10);
    EXPECT_EQ(stats.partial_fills, 0);
    EXPECT_EQ(stats.fees, 0.0);
    EXPECT_EQ(stats.requested_units, 10);
    EXPECT_EQ(stats.unfilled_units, 0);
    EXPECT_DOUBLE_EQ(stats.fill_rate, 1.0);
    EXPECT_NEAR(stats.avg_fill_price, 100.01, 1e-6);
    EXPECT_NEAR(stats.avg_slippage_bps, 1.0, 1e-6);
}

TEST(ExecutionSimulator, PartialFillRetriesThroughMatchingEngine) {
    ExecutionConfig config;
    config.commission_bps = 0.0;
    config.max_position_units = 100;
    config.liquidity_fraction = 1.0;
    ExecutionSimulator execution(config);
    execution.mark(100.0);
    const auto thin = make_event(99.99, 100.01, 100.0, 4.0);
    EXPECT_EQ(execution.execute(10, thin), 4);
    EXPECT_EQ(execution.position(), 4);
    const auto partial = execution.stats();
    EXPECT_EQ(partial.partial_fills, 1);
    EXPECT_EQ(partial.requested_units, 10);
    EXPECT_EQ(partial.unfilled_units, 6);
    EXPECT_DOUBLE_EQ(partial.fill_rate, 0.4);
    EXPECT_NEAR(partial.avg_fill_price, 100.01, 1e-6);
    EXPECT_NEAR(partial.avg_slippage_bps, 1.0, 1e-6);

    const auto full = make_event(99.99, 100.01);
    EXPECT_EQ(execution.execute(6, full), 6);
    EXPECT_EQ(execution.position(), 10);
    execution.mark(100.0);
    EXPECT_GT(execution.stats().final_equity, 0.0);
}

TEST(ExecutionSimulator, RiskClipsOversizedOrder) {
    ExecutionConfig config;
    config.commission_bps = 0.0;
    config.max_position_units = 5;
    ExecutionSimulator execution(config);
    execution.mark(100.0);
    const auto event = make_event(99.99, 100.01);
    EXPECT_EQ(execution.execute(20, event), 5);
    EXPECT_EQ(execution.position(), 5);
    EXPECT_EQ(execution.stats().clipped_orders, 1);
    EXPECT_EQ(execution.execute(5, event), 0);
    EXPECT_EQ(execution.stats().rejected_orders, 1);
}

TEST(ExecutionSimulator, RoundTripAndPnL) {
    ExecutionConfig config;
    config.commission_bps = 0.0;
    config.max_position_units = 100;
    ExecutionSimulator execution(config);
    execution.mark(100.0);
    execution.execute(10, make_event(99.99, 100.01));

    execution.mark(102.0);
    const double marked = execution.equity();
    EXPECT_GT(marked, 100'000.0);

    execution.execute(-10, make_event(101.99, 102.01));
    execution.mark(102.0);
    const auto stats = execution.stats();
    EXPECT_EQ(stats.closed_trades, 1);
    EXPECT_GT(stats.win_rate, 0.5);
    EXPECT_GT(stats.total_return, 0.0);
    EXPECT_GT(stats.buy_hold_return, 0.0);
}

TEST(ExecutionSimulator, CommissionReducesPnl) {
    ExecutionConfig config;
    config.commission_bps = 10.0;
    config.max_position_units = 100;
    ExecutionSimulator execution(config);
    execution.mark(100.0);
    execution.execute(10, make_event(99.99, 100.01));
    execution.execute(-10, make_event(100.01, 100.03));
    execution.mark(100.02);
    const auto stats = execution.stats();
    EXPECT_GT(stats.fees, 0.0);
    EXPECT_LT(stats.total_return, 0.0001);
}
