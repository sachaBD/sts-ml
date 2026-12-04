// Dynamic ONNX Runtime sessions on the CPU or CUDA: any batch and token count, one intra-op thread per lane.
#include "infra/inference/backend.hpp"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace stsrl::infra {
namespace {
// B*T*T attention cells per call: one unusually long row must not pad a whole batch to its length.
constexpr std::size_t attention_cells = 2048 * 64 * 64;

class DynamicBackend final : public Backend {
public:
    DynamicBackend(const std::filesystem::path& onnx, int lanes, int batch, bool cuda)
        : lanes_{lanes}, batch_{batch}, cuda_{cuda} {
        if (lanes < 1 || batch < 1) throw std::invalid_argument{"dynamic backend: positive lanes and batch required"};
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cuda_) {
            OrtCUDAProviderOptions provider;
            provider.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            options.AppendExecutionProvider_CUDA(provider);
        }
        session_ = Ort::Session{env_, onnx.c_str(), options};
        const auto type = session_.GetInputTypeInfo(0);
        const auto shape = type.GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 3 || shape[2] <= 0) throw std::invalid_argument{"dynamic backend: input must be [batch, tokens, width]"};
        width_ = int(shape[2]);
        for (std::size_t i = 0; i < session_.GetOutputCount(); ++i) {
            const std::string name{session_.GetOutputNameAllocated(i, Ort::AllocatorWithDefaultOptions{}).get()};
            if (name == "thinking") thinking_ = add_output("thinking");
            if (name == "outcome") outcome_ = add_output("outcome");
        }
    }

    std::string name() const override { return cuda_ ? "cuda" : "cpu"; }
    int width() const override { return width_; }
    int max_batch() const override { return batch_; }
    int lanes() const override { return lanes_; }
    bool accepts(const Tokens&) const override { return true; }
    void prepare(const Tokens&, std::vector<std::uint16_t>& packed) const override { packed.clear(); }

    std::vector<Prediction> evaluate(std::span<const Input> inputs) override {
        // Shortest first, then chunk so no chunk exceeds the attention budget; CUDA chunks also share a token bucket.
        std::vector<std::size_t> order(inputs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](auto a, auto b) { return inputs[a].tokens->count < inputs[b].tokens->count; });
        std::vector<Prediction> out(inputs.size());
        for (std::size_t at = 0; at < order.size();) {
            std::vector<const Tokens*> chunk;
            const int shortest = inputs[order[at]].tokens->count;
            const int bucket = shortest <= 48 ? 48 : shortest <= 96 ? 96 : shortest <= 128 ? 128 : shortest;
            for (std::size_t i = at; i < order.size(); ++i) {
                const std::size_t n = inputs[order[i]].tokens->count;
                if (!chunk.empty() && ((cuda_ && n > std::size_t(bucket)) || (chunk.size() + 1) * n * n > attention_cells))
                    break;
                chunk.push_back(inputs[order[i]].tokens);
            }
            auto predictions = run(chunk);
            for (std::size_t i = 0; i < chunk.size(); ++i) out[order[at + i]] = std::move(predictions[i]);
            at += chunk.size();
        }
        return out;
    }

private:
    std::size_t add_output(const char* name) {
        outputs_.push_back(name);
        return outputs_.size() - 1;
    }

    struct Readout {
        const float* data = nullptr;
        std::size_t width = 0;

        std::vector<float> row(std::size_t i) const {
            if (!width) return {};
            return {data + i * width, data + (i + 1) * width};
        }
    };

    Readout readout(const std::vector<Ort::Value>& values, std::optional<std::size_t> index, std::size_t batch) const {
        if (!index) return {};
        const auto& value = values[*index];
        const auto type = value.GetTensorTypeAndShapeInfo();
        const auto dims = type.GetShape();
        if (type.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            dims.size() != 2 || dims[0] != std::int64_t(batch) || dims[1] < 0)
            throw std::invalid_argument{std::string{outputs_[*index]} + " must be float32 [batch, width]"};
        return {value.GetTensorData<float>(), std::size_t(dims[1])};
    }

    std::vector<Prediction> run(std::span<const Tokens* const> rows) {
        int longest = 0;
        for (const auto* t : rows) longest = std::max(longest, t->count);
        std::vector<float> input(rows.size() * longest * width_, 0.f);  // all-zero token = padding
        for (std::size_t b = 0; b < rows.size(); ++b)
            std::copy(rows[b]->data.begin(), rows[b]->data.end(), input.begin() + b * longest * width_);
        const std::array<std::int64_t, 3> shape{std::int64_t(rows.size()), longest, width_};
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape.data(), shape.size());
        constexpr std::array<const char*, 1> inputs{"tokens"};
        auto result = session_.Run(Ort::RunOptions{nullptr}, inputs.data(), &tensor, 1, outputs_.data(), outputs_.size());
        const float* value = result[0].GetTensorData<float>();
        const float* logits = result[1].GetTensorData<float>();
        const auto thinking = readout(result, thinking_, rows.size());
        const auto outcome = readout(result, outcome_, rows.size());
        std::vector<Prediction> out;
        out.reserve(rows.size());
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const float* row = logits + b * longest;
            out.push_back({value[b], {row + rows[b]->count - rows[b]->actions, row + rows[b]->count},
                           thinking.row(b), outcome.row(b)});
        }
        return out;
    }

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "infra-cpu"};
    Ort::Session session_{nullptr};  // Run is safe to call concurrently, so lanes share it
    const int lanes_, batch_;
    const bool cuda_;
    int width_ = 0;
    std::vector<const char*> outputs_{"value", "logits"};
    std::optional<std::size_t> thinking_, outcome_;
};
}  // namespace

std::unique_ptr<Backend> cpu_backend(const std::filesystem::path& onnx, int lanes, int batch) {
    return std::make_unique<DynamicBackend>(onnx, lanes, batch, false);
}

std::unique_ptr<Backend> cuda_backend(const std::filesystem::path& onnx, int lanes, int batch) {
    return std::make_unique<DynamicBackend>(onnx, lanes, batch, true);
}
}  // namespace stsrl::infra
