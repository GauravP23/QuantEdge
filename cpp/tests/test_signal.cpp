#include <gtest/gtest.h>

#include <vector>

#include "quantedge/metrics.hpp"
#include "quantedge/signal.hpp"

using quantedge::ClassificationMetrics;
using quantedge::RiskConfig;
using quantedge::SignalEngine;

TEST(SignalEngine, ThresholdsAndSpreadFilter) {
    RiskConfig config;
    config.long_threshold = 0.6;
    config.short_threshold = 0.4;
    config.max_spread_bps = 5.0;
    config.min_hold_events = 0;
    SignalEngine engine(config);
    EXPECT_EQ(engine.update(0.70, 1.0), 1);
    EXPECT_EQ(engine.update(0.30, 1.0), -1);
    EXPECT_EQ(engine.update(0.50, 1.0), 0);
    EXPECT_EQ(engine.update(0.90, 9.0), 0);  // spread filter
}

TEST(SignalEngine, NoShortMode) {
    RiskConfig config;
    config.allow_short = false;
    config.min_hold_events = 0;
    SignalEngine engine(config);
    EXPECT_EQ(engine.update(0.20, 1.0), 0);
    EXPECT_EQ(engine.update(0.80, 1.0), 1);
}

TEST(SignalEngine, MinHoldSuppressesChurn) {
    RiskConfig config;
    config.min_hold_events = 3;
    config.lot_size = 5;
    SignalEngine engine(config);
    EXPECT_EQ(engine.update(0.80, 1.0), 1);
    EXPECT_EQ(engine.target_units(), 5);
    EXPECT_EQ(engine.update(0.20, 1.0), 1);  // held
    EXPECT_EQ(engine.update(0.20, 1.0), 1);  // held
    EXPECT_EQ(engine.update(0.20, 1.0), 1);  // held
    EXPECT_EQ(engine.update(0.20, 1.0), -1); // hold elapsed
    EXPECT_EQ(engine.target_units(), -5);
    const auto stats = engine.stats();
    EXPECT_EQ(stats.long_signals, 4);
    EXPECT_EQ(stats.short_signals, 1);
    EXPECT_EQ(stats.transitions, 2);
}

TEST(SignalEngine, TargetUnitsRespectLotSize) {
    RiskConfig config;
    config.lot_size = 25;
    config.max_position_units = 50;
    config.min_hold_events = 0;
    SignalEngine engine(config);
    engine.update(0.80, 1.0);
    EXPECT_EQ(engine.target_units(), 25);
    engine.update(0.20, 1.0);
    EXPECT_EQ(engine.target_units(), -25);
}

TEST(ClassificationMetrics, KnownConfusionMatrix) {
    ClassificationMetrics metrics;
    metrics.add(1, 1);
    metrics.add(1, 0);
    metrics.add(0, 1);
    metrics.add(0, 0);
    EXPECT_DOUBLE_EQ(metrics.accuracy(), 0.5);
    EXPECT_DOUBLE_EQ(metrics.precision(), 0.5);
    EXPECT_DOUBLE_EQ(metrics.recall(), 0.5);
    EXPECT_DOUBLE_EQ(metrics.f1(), 0.5);
}

TEST(LatencyStats, Percentiles) {
    std::vector<std::int64_t> values;
    for (int i = 1; i <= 100; ++i) values.push_back(i);
    const auto stats = quantedge::summarize_latency(values);
    EXPECT_EQ(stats.count, 100);
    EXPECT_DOUBLE_EQ(stats.p50_ns, 50.5);
    EXPECT_DOUBLE_EQ(stats.p90_ns, 90.1);
    EXPECT_DOUBLE_EQ(stats.p99_ns, 99.01);
    EXPECT_DOUBLE_EQ(stats.min_ns, 1.0);
    EXPECT_DOUBLE_EQ(stats.max_ns, 100.0);
}
