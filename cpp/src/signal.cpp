#include "quantedge/signal.hpp"

namespace quantedge {

SignalEngine::SignalEngine(RiskConfig config) : config_(config) {
    if (config_.lot_size < 1) config_.lot_size = 1;
    if (config_.max_position_units < config_.lot_size) {
        config_.max_position_units = config_.lot_size;
    }
}

int SignalEngine::update(double p_up, double spread_bps) {
    int desired = 0;
    if (spread_bps <= config_.max_spread_bps) {
        if (p_up >= config_.long_threshold) {
            desired = 1;
        } else if (p_up <= config_.short_threshold && config_.allow_short) {
            desired = -1;
        }
    }

    // Entry from flat is always allowed; exits/flips respect the holding period
    // so the model's noisy per-event probabilities do not churn the book.
    if (state_ != 0 && desired != state_ &&
        bars_since_change_ < config_.min_hold_events) {
        desired = state_;
    }

    if (desired == 1) {
        ++stats_.long_signals;
    } else if (desired == -1) {
        ++stats_.short_signals;
    } else {
        ++stats_.flat_signals;
    }
    if (desired != state_) {
        ++stats_.transitions;
        state_ = desired;
        bars_since_change_ = 0;
    } else {
        ++bars_since_change_;
    }
    return state_;
}

SignalStats SignalEngine::stats() const { return stats_; }

}  // namespace quantedge
