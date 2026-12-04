#pragma once

#include <array>

#include "quantedge/types.hpp"

namespace quantedge {

/// Incremental, allocation-free feature extractor.
///
/// Mirrors ``quantedge/features.py`` exactly:
///   spread_bps, imbalance, 1/5/20-event mid returns (bps), 20-event return
///   volatility (bps, population std), volume ratio, log depth.
///
/// Only trailing state is retained; future bars are never touched.
class FeatureExtractor {
public:
    FeatureVector update(const Event& event);
    void reset();

    std::int64_t seen() const { return seen_; }

private:
    std::int64_t seen_ = 0;
    double prev_mid_ = 0.0;

    static constexpr int kMidCapacity = 21;
    std::array<double, kMidCapacity> mid_ring_{};

    static constexpr int kWindow = 20;
    std::array<double, kWindow> ret_ring_{};
    int ret_pos_ = 0;
    int ret_count_ = 0;
    double ret_sum_ = 0.0;
    double ret_sumsq_ = 0.0;

    std::array<double, kWindow> volume_ring_{};
    int volume_pos_ = 0;
    int volume_count_ = 0;
    double volume_sum_ = 0.0;
};

}  // namespace quantedge
