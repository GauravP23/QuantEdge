#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>

#include "quantedge/onnx_model.hpp"
#include "quantedge/types.hpp"

namespace {
std::string model_path(const char* name) {
    return std::string(QUANTEDGE_SOURCE_DIR) + "/models/" + name;
}
}  // namespace

TEST(OnnxModel, LoadsAndScoresProbabilities) {
    const auto path = model_path("quantedge_fp32.onnx");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "trained model not found at " << path;
    }
    quantedge::OnnxModel model(path);
    EXPECT_EQ(model.input_size(), quantedge::kFeatureCount);
    std::array<float, quantedge::kFeatureCount> features{};
    features[1] = 0.5F;  // strong positive imbalance
    const double first = model.predict(features.data());
    const double second = model.predict(features.data());
    EXPECT_GE(first, 0.0);
    EXPECT_LE(first, 1.0);
    EXPECT_DOUBLE_EQ(first, second);
    EXPECT_TRUE(std::isfinite(first));
}
