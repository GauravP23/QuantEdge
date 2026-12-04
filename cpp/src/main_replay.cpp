// QuantEdge event replay:
// features -> ONNX inference -> signal/risk -> matching-engine execution -> P&L.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "quantedge/csv.hpp"
#include "quantedge/execution.hpp"
#include "quantedge/features.hpp"
#include "quantedge/metrics.hpp"
#include "quantedge/onnx_model.hpp"
#include "quantedge/signal.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               Clock::now().time_since_epoch())
        .count();
}

std::string argument(int argc, char** argv, const std::string& name,
                     const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

double double_argument(int argc, char** argv, const std::string& name, double fallback) {
    const std::string value = argument(argc, argv, name);
    return value.empty() ? fallback : std::stod(value);
}

double peak_rss_mb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream stream(line.substr(6));
            double kb = 0.0;
            stream >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

void write_latency(std::ostream& out, const char* name,
                   const quantedge::LatencyStats& stats) {
    out << "    \"" << name << "\": {\"count\": " << stats.count
        << ", \"mean_ns\": " << stats.mean_ns << ", \"min_ns\": " << stats.min_ns
        << ", \"p50_ns\": " << stats.p50_ns << ", \"p90_ns\": " << stats.p90_ns
        << ", \"p95_ns\": " << stats.p95_ns << ", \"p99_ns\": " << stats.p99_ns
        << ", \"p999_ns\": " << stats.p999_ns << ", \"max_ns\": " << stats.max_ns
        << "}";
}

struct Args {
    std::string data;
    std::string model;
    std::string out;
    std::string predictions;
    std::size_t limit = 0;
    std::size_t eval_start = 0;
    int runs = 3;
    int warmup_runs = 1;
    quantedge::RiskConfig signal;
    quantedge::ExecutionConfig execution;
};

struct PredictionRow {
    std::int64_t timestamp_ns;
    double mid;
    double p_up;
    int target_state;
    int target_units;
    int position;
    double equity;
    int fill_units;
    double fill_price;
    int label;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args;
        args.data = argument(argc, argv, "--data");
        args.model = argument(argc, argv, "--model");
        args.out = argument(argc, argv, "--out");
        args.predictions = argument(argc, argv, "--predictions-out");
        args.limit = std::stoull(argument(argc, argv, "--limit", "0"));
        args.eval_start = std::stoull(argument(argc, argv, "--eval-start", "0"));
        args.runs = std::stoi(argument(argc, argv, "--runs", "3"));
        args.warmup_runs = std::stoi(argument(argc, argv, "--warmup-runs", "1"));

        args.signal.long_threshold = double_argument(argc, argv, "--long-threshold", 0.60);
        args.signal.short_threshold = double_argument(argc, argv, "--short-threshold", 0.40);
        args.signal.max_spread_bps = double_argument(argc, argv, "--max-spread-bps", 6.0);
        args.signal.min_hold_events = std::stoi(argument(argc, argv, "--min-hold", "20"));
        args.signal.lot_size = std::stoi(argument(argc, argv, "--lot-size", "500"));
        args.signal.max_position_units =
            std::stoi(argument(argc, argv, "--max-position", "500"));
        args.signal.allow_short = argument(argc, argv, "--allow-short", "true") != "false";

        args.execution.commission_bps =
            double_argument(argc, argv, "--commission-bps", 0.5);
        args.execution.max_position_units = args.signal.max_position_units;
        args.execution.liquidity_fraction =
            double_argument(argc, argv, "--liquidity-fraction", 10.0);

        if (args.data.empty() || args.model.empty()) {
            std::cerr << "usage: quantedge_replay --data FILE --model FILE "
                         "[--out FILE] [--runs N] [--warmup-runs N] [--eval-start N]\n";
            return 2;
        }
        if (args.runs < 1 || args.warmup_runs < 0) {
            throw std::runtime_error("runs must be >= 1 and warmup-runs >= 0");
        }

        const auto events = quantedge::load_events(args.data, args.limit);
        if (args.eval_start >= events.size()) {
            throw std::runtime_error("eval-start is beyond the data");
        }
        quantedge::OnnxModel model(args.model, 1);

        std::vector<std::int64_t> feature_latency;
        std::vector<std::int64_t> inference_latency;
        std::vector<std::int64_t> signal_latency;
        std::vector<std::int64_t> execution_latency;
        std::vector<std::int64_t> total_latency;
        const std::size_t estimated = (events.size() - args.eval_start) *
                                      static_cast<std::size_t>(args.runs);
        feature_latency.reserve(estimated);
        inference_latency.reserve(estimated);
        signal_latency.reserve(estimated);
        execution_latency.reserve(estimated / 4 + 1);
        total_latency.reserve(estimated);

        quantedge::ClassificationMetrics classification;
        quantedge::ExecutionStats execution_stats;
        quantedge::SignalStats signal_stats;
        std::vector<PredictionRow> prediction_rows;
        std::size_t evaluated_events = 0;
        double wall_seconds = 0.0;
        double cpu_seconds = 0.0;
        double last_mid = 0.0;

        const int total_runs = args.warmup_runs + args.runs;
        for (int run = 0; run < total_runs; ++run) {
            const bool measured = run >= args.warmup_runs;
            quantedge::FeatureExtractor extractor;
            quantedge::SignalEngine signals(args.signal);
            quantedge::ExecutionSimulator execution(args.execution);
            quantedge::ClassificationMetrics run_metrics;
            std::vector<PredictionRow> run_predictions;
            std::size_t run_evaluated = 0;
            bool have_mid = false;

            rusage before_usage{};
            if (measured) getrusage(RUSAGE_SELF, &before_usage);
            const auto wall_start = Clock::now();

            for (std::size_t row = 0; row < events.size(); ++row) {
                const auto& event = events[row];
                if (row < args.eval_start) {
                    extractor.update(event);
                    continue;
                }
                const auto t0 = now_ns();
                const auto features = extractor.update(event);
                const auto t1 = now_ns();
                if (!features.valid) continue;

                const double probability = model.predict(features.values.data());
                const auto t2 = now_ns();

                const int target_state = signals.update(probability, features.spread_bps);
                const auto t3 = now_ns();
                const int target_units = signals.target_units();
                const int delta = target_units - execution.position();
                int filled = 0;
                double fill_price = 0.0;
                auto order_end = t3;
                if (delta != 0) {
                    const auto order_start = now_ns();
                    filled = execution.execute(delta, event);
                    order_end = now_ns();
                    if (filled != 0) {
                        fill_price = execution.last_fill_price();
                    }
                }
                execution.mark(features.mid);
                last_mid = features.mid;
                have_mid = true;

                if (measured) {
                    feature_latency.push_back(t1 - t0);
                    inference_latency.push_back(t2 - t1);
                    signal_latency.push_back(t3 - t2);
                    total_latency.push_back(order_end - t0);
                    if (delta != 0) execution_latency.push_back(order_end - t3);
                    if (event.label >= 0) {
                        run_metrics.add(event.label, probability >= 0.5 ? 1 : 0);
                    }
                    if (run == total_runs - 1) {
                        run_predictions.push_back(
                            {event.timestamp_ns, features.mid, probability, target_state,
                             target_units, execution.position(), execution.equity(),
                             filled, fill_price, event.label});
                    }
                    ++run_evaluated;
                }
            }
            if (have_mid) execution.finalize(last_mid);

            const auto wall_end = Clock::now();
            if (measured) {
                rusage after_usage{};
                getrusage(RUSAGE_SELF, &after_usage);
                wall_seconds +=
                    std::chrono::duration<double>(wall_end - wall_start).count();
                cpu_seconds +=
                    (after_usage.ru_utime.tv_sec - before_usage.ru_utime.tv_sec) +
                    (after_usage.ru_utime.tv_usec - before_usage.ru_utime.tv_usec) / 1e6 +
                    (after_usage.ru_stime.tv_sec - before_usage.ru_stime.tv_sec) +
                    (after_usage.ru_stime.tv_usec - before_usage.ru_stime.tv_usec) / 1e6;
                classification = run_metrics;
                execution_stats = execution.stats();
                signal_stats = signals.stats();
                evaluated_events = run_evaluated;
                if (run == total_runs - 1) prediction_rows = std::move(run_predictions);
            }
        }
        if (evaluated_events == 0) throw std::runtime_error("no valid evaluation events");

        const auto feature_stats = quantedge::summarize_latency(feature_latency);
        const auto inference_stats = quantedge::summarize_latency(inference_latency);
        const auto signal_stats_latency = quantedge::summarize_latency(signal_latency);
        const auto execution_stats_latency =
            quantedge::summarize_latency(execution_latency);
        const auto total_stats = quantedge::summarize_latency(total_latency);
        const double throughput =
            wall_seconds > 0.0
                ? static_cast<double>(evaluated_events) * args.runs / wall_seconds
                : 0.0;
        const double utilization =
            wall_seconds > 0.0 ? 100.0 * cpu_seconds / wall_seconds : 0.0;

        std::ostringstream json;
        json << std::setprecision(8);
        json << "{\n";
        json << "  \"engine\": \"cpp\",\n";
        json << "  \"pipeline\": \"features->onnx->signal->risk->matching\",\n";
        json << "  \"model\": \"" << quantedge::json_escape(args.model) << "\",\n";
        json << "  \"data\": \"" << quantedge::json_escape(args.data) << "\",\n";
        json << "  \"rows_loaded\": " << events.size() << ",\n";
        json << "  \"eval_start\": " << args.eval_start << ",\n";
        json << "  \"evaluated_events\": " << evaluated_events << ",\n";
        json << "  \"measured_runs\": " << args.runs << ",\n";
        json << "  \"warmup_runs\": " << args.warmup_runs << ",\n";
        json << "  \"input_features\": " << model.input_size() << ",\n";
        json << "  \"model_size_bytes\": "
             << std::filesystem::file_size(args.model) << ",\n";
        json << "  \"matching_engine\": \"price-time-priority\",\n";
        json << "  \"risk\": {\"long_threshold\": " << args.signal.long_threshold
             << ", \"short_threshold\": " << args.signal.short_threshold
             << ", \"max_spread_bps\": " << args.signal.max_spread_bps
             << ", \"min_hold_events\": " << args.signal.min_hold_events
             << ", \"lot_size\": " << args.signal.lot_size
             << ", \"max_position_units\": " << args.signal.max_position_units
             << ", \"commission_bps\": " << args.execution.commission_bps << "},\n";
        json << "  \"accuracy\": " << classification.accuracy() << ",\n";
        json << "  \"precision\": " << classification.precision() << ",\n";
        json << "  \"recall\": " << classification.recall() << ",\n";
        json << "  \"f1\": " << classification.f1() << ",\n";
        json << "  \"labelled_events\": " << classification.rows << ",\n";
        json << "  \"confusion\": {\"tp\": " << classification.tp
             << ", \"fp\": " << classification.fp << ", \"fn\": " << classification.fn
             << ", \"tn\": " << classification.tn << "},\n";
        json << "  \"signal_counts\": {\"long\": " << signal_stats.long_signals
             << ", \"short\": " << signal_stats.short_signals
             << ", \"flat\": " << signal_stats.flat_signals
             << ", \"transitions\": " << signal_stats.transitions << "},\n";
        json << "  \"pnl\": {\"total_return\": " << execution_stats.total_return
             << ", \"buy_hold_return\": " << execution_stats.buy_hold_return
             << ", \"final_equity\": " << execution_stats.final_equity
             << ", \"max_drawdown\": " << execution_stats.max_drawdown
             << ", \"win_rate\": " << execution_stats.win_rate
             << ", \"avg_trade_return\": " << execution_stats.avg_trade_return
             << ", \"fees\": " << execution_stats.fees
             << ", \"trades\": " << execution_stats.trades
             << ", \"closed_trades\": " << execution_stats.closed_trades
             << ", \"wins\": " << execution_stats.wins << "},\n";
        json << "  \"execution\": {\"orders\": " << execution_stats.orders
             << ", \"fills\": " << execution_stats.fills
             << ", \"partial_fills\": " << execution_stats.partial_fills
             << ", \"rejected_orders\": " << execution_stats.rejected_orders
             << ", \"clipped_orders\": " << execution_stats.clipped_orders
             << ", \"requested_units\": " << execution_stats.requested_units
             << ", \"unfilled_units\": " << execution_stats.unfilled_units
             << ", \"fill_rate\": " << execution_stats.fill_rate
             << ", \"avg_fill_price\": " << execution_stats.avg_fill_price
             << ", \"avg_slippage_bps\": " << execution_stats.avg_slippage_bps
             << ", \"max_slippage_bps\": " << execution_stats.max_slippage_bps
             << ", \"volume\": " << execution_stats.volume
             << ", \"max_position\": " << execution_stats.max_position
             << ", \"position\": " << execution_stats.position << "},\n";
        json << "  \"latency_ns\": {\n";
        write_latency(json, "feature", feature_stats);
        json << ",\n";
        write_latency(json, "inference", inference_stats);
        json << ",\n";
        write_latency(json, "signal", signal_stats_latency);
        json << ",\n";
        write_latency(json, "execution", execution_stats_latency);
        json << ",\n";
        write_latency(json, "total", total_stats);
        json << "\n  },\n";
        json << "  \"throughput_events_per_sec\": " << throughput << ",\n";
        json << "  \"cpu\": {\"wall_seconds\": " << wall_seconds
             << ", \"cpu_seconds\": " << cpu_seconds
             << ", \"utilization_percent\": " << utilization
             << ", \"peak_rss_mb\": " << peak_rss_mb() << "},\n";
        json << "  \"onnxruntime_version\": \""
             << quantedge::json_escape(Ort::GetVersionString()) << "\"\n";
        json << "}\n";

        const std::string document = json.str();
        if (!args.out.empty()) {
            std::ofstream out(args.out);
            if (!out) throw std::runtime_error("cannot open output file: " + args.out);
            out << document;
        }
        if (!args.predictions.empty()) {
            std::ofstream out(args.predictions);
            if (!out) throw std::runtime_error("cannot open predictions file");
            out << "timestamp_ns,mid,p_up,target_state,target_units,position,equity,"
                   "fill_units,fill_price,label\n";
            out << std::setprecision(8);
            for (const auto& row : prediction_rows) {
                out << row.timestamp_ns << ',' << row.mid << ',' << row.p_up << ','
                    << row.target_state << ',' << row.target_units << ','
                    << row.position << ',' << row.equity << ',' << row.fill_units << ','
                    << row.fill_price << ',' << row.label << '\n';
            }
        }
        std::cout << document;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
