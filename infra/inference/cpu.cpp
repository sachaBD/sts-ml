// Dynamic ONNX Runtime sessions: CPU EP, or TensorRT dynamic profiles (+ CUDA EP) with lazy shrinking CUDA EP fallback outside the profile.
#include "infra/inference/backend.hpp"
#include "infra/inference/tensorrt.hpp"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace stsrl::infra {
namespace {
// B*T*T attention cells per call: one unusually long row must not pad a whole batch to its length.
constexpr std::size_t attention_cells = 2048 * 64 * 64;

void append_cuda(Ort::SessionOptions& options) {
    const auto& api = Ort::GetApi();
    OrtCUDAProviderOptionsV2* cuda = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
    const std::array<const char*, 2> keys{"cudnn_conv_algo_search", "arena_extend_strategy"};
    const std::array<const char*, 2> values{"HEURISTIC", "kSameAsRequested"};
    try {
        Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, keys.data(), values.data(), keys.size()));
        options.AppendExecutionProvider_CUDA_V2(*cuda);
    } catch (...) { api.ReleaseCUDAProviderOptions(cuda); throw; }
    api.ReleaseCUDAProviderOptions(cuda);
}

void append_tensorrt_and_cuda(Ort::SessionOptions& options, const std::filesystem::path& onnx,
                              int batch, int width, int min_tokens, int max_tokens) {
    const auto cache = (onnx.parent_path() / "tensorrt").string(), timing = detail::timing_cache();
    std::filesystem::create_directories(cache);
    const int opt_batch = std::min(batch, 256);
    const int opt_tokens = std::clamp(80, min_tokens, max_tokens);
    const auto profile = [width](int b, int t) {
        return "tokens:" + std::to_string(b) + "x" + std::to_string(t) + "x" + std::to_string(width);
    };
    const auto min_shape = profile(1, min_tokens);
    const auto opt_shape = profile(opt_batch, opt_tokens);
    const auto max_shape = profile(batch, max_tokens);

    const auto& api = Ort::GetApi();
    OrtTensorRTProviderOptionsV2* trt = nullptr;
    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&trt));
    const std::array<const char*, 9> trt_keys{
        "trt_fp16_enable", "trt_engine_cache_enable", "trt_engine_cache_path",
        "trt_timing_cache_enable", "trt_timing_cache_path", "trt_builder_optimization_level",
        "trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes"};
    const std::array<const char*, 9> trt_values{
        "1", "1", cache.c_str(), "1", timing.c_str(), "3",
        min_shape.c_str(), opt_shape.c_str(), max_shape.c_str()};
    try {
        Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(trt, trt_keys.data(), trt_values.data(), trt_keys.size()));
        options.AppendExecutionProvider_TensorRT_V2(*trt);
    } catch (...) { api.ReleaseTensorRTProviderOptions(trt); throw; }
    api.ReleaseTensorRTProviderOptions(trt);

    append_cuda(options);
}

class DynamicBackend final : public Backend {
public:
    DynamicBackend(const std::filesystem::path& onnx, int lanes, int batch, bool cuda,
                   int profile_width = 0, int min_tokens = 2, int max_tokens = 256)
        : onnx_{onnx}, lanes_{lanes}, batch_{batch}, cuda_{cuda}, min_tokens_{min_tokens}, max_tokens_{max_tokens} {
        if (lanes < 1 || batch < 1) throw std::invalid_argument{"dynamic backend: positive lanes and batch required"};
        if (cuda_ && (profile_width < 1 || min_tokens < 1 || min_tokens > max_tokens))
            throw std::invalid_argument{"dynamic backend: invalid CUDA profile bounds"};
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cuda_) {
            options.DisableMemPattern();
            append_tensorrt_and_cuda(options, onnx_, batch_, profile_width, min_tokens_, max_tokens_);
        }
        session_ = Ort::Session{env_, onnx_.c_str(), options};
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
            const bool in_profile = !cuda_ || (shortest >= min_tokens_ && shortest <= max_tokens_);
            const int bucket = shortest <= 48 ? 48 : shortest <= 96 ? 96 : shortest <= 128 ? 128 : shortest;
            for (std::size_t i = at; i < order.size(); ++i) {
                const int count = inputs[order[i]].tokens->count;
                const std::size_t n = std::size_t(count);
                const bool row_in_profile = !cuda_ || (count >= min_tokens_ && count <= max_tokens_);
                if (!chunk.empty() && (row_in_profile != in_profile
                    || (cuda_ && (chunk.size() >= std::size_t(batch_) || count > bucket))
                    || (chunk.size() + 1) * n * n > attention_cells))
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
    Ort::Session& cuda_fallback() {
        std::lock_guard lock{fallback_mutex_};
        if (!fallback_) {
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(1);
            options.SetInterOpNumThreads(1);
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            options.DisableMemPattern();
            append_cuda(options);
            fallback_ = Ort::Session{env_, onnx_.c_str(), options};
        }
        return fallback_;
    }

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
        const bool use_fallback = cuda_ && (longest < min_tokens_ || longest > max_tokens_);
        auto& session = use_fallback ? cuda_fallback() : session_;
        Ort::RunOptions run_options;
        if (use_fallback) run_options.AddConfigEntry("memory.enable_memory_arena_shrinkage", "gpu:0");
        auto result = session.Run(run_options, inputs.data(), &tensor, 1, outputs_.data(), outputs_.size());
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

    const std::filesystem::path onnx_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "infra-cpu"};
    Ort::Session session_{nullptr};  // Run is safe to call concurrently, so lanes share it
    std::mutex fallback_mutex_;
    Ort::Session fallback_{nullptr};  // lazily initialized shrinking CUDA session for rare out-of-profile token lengths
    const int lanes_, batch_;
    const bool cuda_;
    const int min_tokens_, max_tokens_;
    int width_ = 0;
    std::vector<const char*> outputs_{"value", "logits"};
    std::optional<std::size_t> thinking_, outcome_;
};
}  // namespace

std::unique_ptr<Backend> cpu_backend(const std::filesystem::path& onnx, int lanes, int batch) {
    return std::make_unique<DynamicBackend>(onnx, lanes, batch, false);
}

std::unique_ptr<Backend> cuda_backend(const std::filesystem::path& onnx, int lanes, int batch,
                                      int width, int min_tokens, int max_tokens) {
    return std::make_unique<DynamicBackend>(onnx, lanes, batch, true, width, min_tokens, max_tokens);
}
}  // namespace stsrl::infra
