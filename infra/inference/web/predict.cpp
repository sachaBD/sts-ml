#include "infra/inference/web/predict.hpp"
#include <emscripten.h>
#include <stdexcept>

namespace stsrl::infra {
namespace {
EM_ASYNC_JS(int, predict_js, (const float* data, int count, int width, int actions, float* output), {
    try {
        // Growing the WASM heap across await invalidates its old typed-array views.
        const tokens = HEAPF32.slice(data / 4, data / 4 + count * width);
        const result = await Module['predictTokens'](tokens, count, width, actions);
        HEAPF32.set(result, output / 4);
        return 1;
    } catch (error) {
        console.error('ONNX inference:', error);
        return 0;
    }
});
}  // namespace

std::vector<Prediction> web_predict(std::span<const Tokens> requests, int width) {
    std::vector<Prediction> predictions;
    predictions.reserve(requests.size());
    for (const auto& tokens : requests) {
        std::vector<float> output(tokens.actions + 1);
        if (!predict_js(tokens.data.data(), tokens.count, width, tokens.actions, output.data()))
            throw std::runtime_error{"browser inference failed (see console)"};
        predictions.push_back({output.front(), {output.begin() + 1, output.end()}});
    }
    return predictions;
}
}  // namespace stsrl::infra
