// Dump feature vectors for parity checks against the Python implementation.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "quantedge/csv.hpp"
#include "quantedge/features.hpp"

namespace {
std::string argument(int argc, char** argv, const std::string& name, const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string data = argument(argc, argv, "--data");
        const std::string out = argument(argc, argv, "--out");
        const std::string limit_arg = argument(argc, argv, "--limit", "0");
        if (data.empty()) {
            std::cerr << "usage: quantedge_features --data FILE [--out FILE] [--limit N]\n";
            return 2;
        }
        const auto events = quantedge::load_events(data, std::stoull(limit_arg));
        quantedge::FeatureExtractor extractor;
        std::ostream* output = &std::cout;
        std::ofstream file;
        if (!out.empty()) {
            file.open(out);
            if (!file) throw std::runtime_error("cannot open output file: " + out);
            output = &file;
        }
        *output << "timestamp_ns";
        for (const char* name : quantedge::kFeatureNames) *output << ',' << name;
        *output << '\n';
        *output << std::setprecision(10);
        for (const auto& event : events) {
            const auto features = extractor.update(event);
            if (!features.valid) continue;
            *output << event.timestamp_ns;
            for (const float value : features.values) *output << ',' << value;
            *output << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
