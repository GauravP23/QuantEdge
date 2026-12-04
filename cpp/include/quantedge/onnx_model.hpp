#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace quantedge {

/// Thin single-event ONNX Runtime wrapper.
///
/// The input buffer is allocated once and reused, avoiding per-event heap
/// traffic in the hot path. Only the probability output is requested.
class OnnxModel {
public:
    explicit OnnxModel(const std::string& path, int threads = 1);

    double predict(const float* features);
    std::size_t input_size() const { return input_size_; }
    const std::string& output_name() const { return output_name_; }

private:
    Ort::Env env_;
    Ort::SessionOptions options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;
    std::string input_name_;
    std::string output_name_;
    std::size_t input_size_ = 0;
    std::array<int64_t, 2> input_shape_{1, 0};
    std::vector<float> input_buffer_;
};

}  // namespace quantedge
