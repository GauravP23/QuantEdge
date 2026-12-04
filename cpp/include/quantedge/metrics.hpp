#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace quantedge {

struct ClassificationMetrics {
    std::int64_t rows = 0;
    std::int64_t correct = 0;
    std::int64_t tp = 0;
    std::int64_t fp = 0;
    std::int64_t fn = 0;
    std::int64_t tn = 0;

    void add(int label, int prediction) {
        ++rows;
        if (label == prediction) ++correct;
        if (label == 1 && prediction == 1) ++tp;
        else if (label == 0 && prediction == 1) ++fp;
        else if (label == 1 && prediction == 0) ++fn;
        else ++tn;
    }

    double accuracy() const { return rows ? static_cast<double>(correct) / rows : 0.0; }
    double precision() const {
        const auto denom = tp + fp;
        return denom ? static_cast<double>(tp) / denom : 0.0;
    }
    double recall() const {
        const auto denom = tp + fn;
        return denom ? static_cast<double>(tp) / denom : 0.0;
    }
    double f1() const {
        const double p = precision();
        const double r = recall();
        return (p + r) > 0.0 ? 2.0 * p * r / (p + r) : 0.0;
    }
};

struct LatencyStats {
    std::int64_t count = 0;
    double mean_ns = 0.0;
    double min_ns = 0.0;
    double p50_ns = 0.0;
    double p90_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double p999_ns = 0.0;
    double max_ns = 0.0;
};

inline double percentile_sorted(const std::vector<std::int64_t>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double rank = q * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(rank));
    const auto hi = static_cast<std::size_t>(std::ceil(rank));
    const double weight = rank - static_cast<double>(lo);
    return static_cast<double>(sorted[lo]) * (1.0 - weight) +
           static_cast<double>(sorted[hi]) * weight;
}

inline LatencyStats summarize_latency(std::vector<std::int64_t> values) {
    LatencyStats out;
    out.count = static_cast<std::int64_t>(values.size());
    if (values.empty()) return out;
    double sum = 0.0;
    for (const auto value : values) sum += static_cast<double>(value);
    out.mean_ns = sum / static_cast<double>(values.size());
    std::sort(values.begin(), values.end());
    out.min_ns = static_cast<double>(values.front());
    out.max_ns = static_cast<double>(values.back());
    out.p50_ns = percentile_sorted(values, 0.50);
    out.p90_ns = percentile_sorted(values, 0.90);
    out.p95_ns = percentile_sorted(values, 0.95);
    out.p99_ns = percentile_sorted(values, 0.99);
    out.p999_ns = percentile_sorted(values, 0.999);
    return out;
}

}  // namespace quantedge
