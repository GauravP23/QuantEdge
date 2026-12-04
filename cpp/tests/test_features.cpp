#include <gtest/gtest.h>

#include <cmath>

#include "quantedge/features.hpp"

using quantedge::Event;
using quantedge::FeatureExtractor;

namespace {

Event make_event(double mid, double half_spread = 0.005, double size = 50.0,
                 double volume = 100.0) {
    Event event;
    event.bid_price = mid - half_spread;
    event.ask_price = mid + half_spread;
    event.bid_size = size;
    event.ask_size = size;
    event.last_price = mid;
    event.volume = volume;
    event.label = 0;
    return event;
}

}  // namespace

TEST(FeatureExtractor, WarmupAndConstantPrices) {
    FeatureExtractor extractor;
    for (int i = 0; i < 20; ++i) {
        const auto features = extractor.update(make_event(100.0));
        EXPECT_FALSE(features.valid);
    }
    const auto features = extractor.update(make_event(100.0));
    ASSERT_TRUE(features.valid);
    EXPECT_NEAR(features.values[0], 1.0, 1e-5);       // spread bps
    EXPECT_NEAR(features.values[1], 0.0, 1e-6);       // imbalance
    EXPECT_NEAR(features.values[2], 0.0, 1e-5);       // ret 1
    EXPECT_NEAR(features.values[3], 0.0, 1e-5);       // ret 5
    EXPECT_NEAR(features.values[4], 0.0, 1e-5);       // ret 20
    EXPECT_NEAR(features.values[5], 0.0, 1e-5);       // vol
    EXPECT_NEAR(features.values[6], std::log(2.0), 1e-5);  // volume / trailing mean
    EXPECT_NEAR(features.values[7], std::log1p(100.0), 1e-5);
}

TEST(FeatureExtractor, ReturnsUseOnlyTrailingPrices) {
    FeatureExtractor extractor;
    for (int i = 0; i < 21; ++i) {
        extractor.update(make_event(100.0 + i * 0.01));
    }
    // Re-run and inspect the 21st event (index 20).
    FeatureExtractor second;
    quantedge::FeatureVector features;
    for (int i = 0; i < 21; ++i) {
        features = second.update(make_event(100.0 + i * 0.01));
    }
    ASSERT_TRUE(features.valid);
    EXPECT_NEAR(features.values[2], (100.20 / 100.19 - 1.0) * 10'000.0, 1e-2);
    EXPECT_NEAR(features.values[3], (100.20 / 100.15 - 1.0) * 10'000.0, 1e-2);
    EXPECT_NEAR(features.values[4], (100.20 / 100.00 - 1.0) * 10'000.0, 1e-2);
}

TEST(FeatureExtractor, ResetClearsState) {
    FeatureExtractor extractor;
    for (int i = 0; i < 21; ++i) extractor.update(make_event(100.0 + i * 0.01));
    extractor.reset();
    EXPECT_EQ(extractor.seen(), 0);
    const auto features = extractor.update(make_event(100.0));
    EXPECT_FALSE(features.valid);
}

TEST(FeatureExtractor, ImbalanceSign) {
    FeatureExtractor extractor;
    quantedge::FeatureVector features;
    for (int i = 0; i < 21; ++i) {
        auto event = make_event(100.0);
        event.bid_size = 80.0;
        event.ask_size = 20.0;
        features = extractor.update(event);
    }
    ASSERT_TRUE(features.valid);
    EXPECT_NEAR(features.values[1], 0.6, 1e-6);
}
