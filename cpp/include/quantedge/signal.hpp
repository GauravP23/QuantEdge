#pragma once

#include <cstdint>

namespace quantedge {

struct RiskConfig {
    double long_threshold = 0.60;
    double short_threshold = 0.40;
    double max_spread_bps = 6.0;
    int min_hold_events = 20;
    int lot_size = 500;
    int max_position_units = 500;
    bool allow_short = true;
};

struct SignalStats {
    std::int64_t long_signals = 0;
    std::int64_t short_signals = 0;
    std::int64_t flat_signals = 0;
    std::int64_t transitions = 0;
};

/// Converts a probability into a target position, applying spread and holding
/// filters. This class decides *what* it wants; execution decides what actually
/// fills in the matching engine.
class SignalEngine {
public:
    explicit SignalEngine(RiskConfig config = {});

    /// Returns the target state: +1 long, 0 flat, -1 short.
    int update(double p_up, double spread_bps);

    int target_state() const { return state_; }
    int target_units() const { return state_ * config_.lot_size; }
    int lot_size() const { return config_.lot_size; }
    int max_position_units() const { return config_.max_position_units; }
    SignalStats stats() const;

private:
    RiskConfig config_;
    int state_ = 0;
    std::int64_t bars_since_change_ = 0;
    SignalStats stats_;
};

}  // namespace quantedge
