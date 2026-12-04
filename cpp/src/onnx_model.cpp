#include "quantedge/onnx_model.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace quantedge {

OnnxModel::OnnxModel(const std::string& path, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "quantedge"),
      options_(),
      session_(nullptr),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    options_.SetIntraOpNumThreads(threads);
    options_.SetInterOpNumThreads(1);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, path.c_str(), options_);
    if (session_.GetInputCount() != 1) {
        throw std::runtime_error("model must have exactly one input");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session_.GetInputNameAllocated(0, allocator);
    input_name_ = input_name.get();
    const auto input_shape =
        session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    input_size_ = input_shape.size() == 2 && input_shape[1] > 0
                      ? static_cast<std::size_t>(input_shape[1])
                      : 8;
    input_shape_ = {1, static_cast<int64_t>(input_size_)};
    input_buffer_.assign(input_size_, 0.0F);

    // skl2onnx emits [label, probabilities]; select the probability tensor.
    bool found = false;
    for (std::size_t i = 0; i < session_.GetOutputCount(); ++i) {
        auto name = session_.GetOutputNameAllocated(i, allocator);
        const auto shape = session_.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        const std::string candidate = name.get();
        const bool looks_like_probabilities =
            shape.size() == 2 && (shape[1] == 2 || shape[1] == -1);
        if (looks_like_probabilities || candidate.find("prob") != std::string::npos) {
            output_name_ = candidate;
            found = true;
            break;
        }
    }
    if (!found) {
        auto name = session_.GetOutputNameAllocated(0, allocator);
        output_name_ = name.get();
    }
}

double OnnxModel::predict(const float* features) {
    std::memcpy(input_buffer_.data(), features, input_size_ * sizeof(float));
    auto tensor = Ort::Value::CreateTensor<float>(
        memory_info_, input_buffer_.data(), input_buffer_.size(),
        input_shape_.data(), input_shape_.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1,
                                output_names, 1);
    if (outputs.empty() || !outputs[0].IsTensor()) {
        throw std::runtime_error("model returned no tensor output");
    }
    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    const std::size_t elements = info.GetElementCount();
    const float* data = outputs[0].GetTensorData<float>();
    const std::size_t index =
        (shape.size() == 2 && shape[1] == 2) ? 1 : 0;
    if (index >= elements) throw std::runtime_error("probability output too small");
    return std::clamp(static_cast<double>(data[index]), 0.0, 1.0);
}

}  // namespace quantedge
