#include "quantedge/features.hpp"

#include <algorithm>
#include <cmath>

namespace quantedge {
namespace {
constexpr double kBps = 10'000.0;
}

void FeatureExtractor::reset() {
    seen_ = 0;
    prev_mid_ = 0.0;
    mid_ring_.fill(0.0);
    ret_ring_.fill(0.0);
    ret_pos_ = 0;
    ret_count_ = 0;
    ret_sum_ = 0.0;
    ret_sumsq_ = 0.0;
    volume_ring_.fill(0.0);
    volume_pos_ = 0;
    volume_count_ = 0;
    volume_sum_ = 0.0;
}

FeatureVector FeatureExtractor::update(const Event& event) {
    FeatureVector out;
    const double mid = 0.5 * (event.bid_price + event.ask_price);
    out.mid = mid;
    const double spread = event.ask_price - event.bid_price;
    out.spread_bps = mid > 0.0 ? spread / mid * kBps : 0.0;

    mid_ring_[static_cast<std::size_t>(seen_ % kMidCapacity)] = mid;

    if (seen_ >= 1 && prev_mid_ > 0.0) {
        const double ret_bps = (mid / prev_mid_ - 1.0) * kBps;
        if (ret_count_ == kWindow) {
            const double old = ret_ring_[static_cast<std::size_t>(ret_pos_)];
            ret_sum_ -= old;
            ret_sumsq_ -= old * old;
        } else {
            ++ret_count_;
        }
        ret_ring_[static_cast<std::size_t>(ret_pos_)] = ret_bps;
        ret_pos_ = (ret_pos_ + 1) % kWindow;
        ret_sum_ += ret_bps;
        ret_sumsq_ += ret_bps * ret_bps;
    }

    if (volume_count_ == kWindow) {
        volume_sum_ -= volume_ring_[static_cast<std::size_t>(volume_pos_)];
    } else {
        ++volume_count_;
    }
    volume_ring_[static_cast<std::size_t>(volume_pos_)] = event.volume;
    volume_pos_ = (volume_pos_ + 1) % kWindow;
    volume_sum_ += event.volume;
    prev_mid_ = mid;

    if (seen_ < kFeatureWarmup) {
        ++seen_;
        return out;
    }

    const double ret1 = (mid / mid_ring_[static_cast<std::size_t>((seen_ - 1) % kMidCapacity)] - 1.0) * kBps;
    const double ret5 = (mid / mid_ring_[static_cast<std::size_t>((seen_ - 5) % kMidCapacity)] - 1.0) * kBps;
    const double ret20 = (mid / mid_ring_[static_cast<std::size_t>((seen_ - 20) % kMidCapacity)] - 1.0) * kBps;
    const double ret_mean = ret_sum_ / kWindow;
    const double variance = std::max(ret_sumsq_ / kWindow - ret_mean * ret_mean, 0.0);
    const double vol = std::sqrt(variance);
    const double volume_mean = volume_sum_ / static_cast<double>(kWindow);
    const double volume_ratio = std::log1p(event.volume / std::max(volume_mean, 1e-12));
    const double depth = std::log1p(event.bid_size + event.ask_size);
    const double denom = std::max(event.bid_size + event.ask_size, 1e-12);
    const double imbalance = (event.bid_size - event.ask_size) / denom;

    out.values = {
        static_cast<float>(out.spread_bps),
        static_cast<float>(imbalance),
        static_cast<float>(ret1),
        static_cast<float>(ret5),
        static_cast<float>(ret20),
        static_cast<float>(vol),
        static_cast<float>(volume_ratio),
        static_cast<float>(depth),
    };
    out.valid = true;
    ++seen_;
    return out;
}

}  // namespace quantedge
