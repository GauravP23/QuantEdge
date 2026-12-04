#pragma once

#include <array>
#include <cstdint>

namespace quantedge {

constexpr int kFeatureCount = 8;
constexpr int kFeatureWarmup = 20;

inline constexpr std::array<const char*, kFeatureCount> kFeatureNames = {
    "spread_bps", "imbalance", "ret_1_bps", "ret_5_bps",
    "ret_20_bps", "vol_20_bps", "volume_ratio", "depth_log"};

struct Event {
    std::int64_t timestamp_ns = 0;
    double bid_price = 0.0;
    double ask_price = 0.0;
    double bid_size = 0.0;
    double ask_size = 0.0;
    double last_price = 0.0;
    double volume = 0.0;
    int label = -1;
};

struct FeatureVector {
    std::array<float, kFeatureCount> values{};
    double mid = 0.0;
    double spread_bps = 0.0;
    bool valid = false;
};

}  // namespace quantedge
