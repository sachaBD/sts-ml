// One persistent simulator session per fight; one shared network per process.
#include "apps/voi_combat/session.hpp"
#include "agents/combat/nn/network.hpp"
#include <algorithm>
#include <future>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using namespace stsrl;
using Json = nlohmann::json;
using Session = voi_combat::Session;

struct Request {
    std::size_t index;
    const infra::Tokens* tokens;
};

void evaluate(infra::Backend& backend, const std::vector<Request>& requests,
              std::vector<infra::Prediction>& predictions, std::map<int, std::size_t>& histogram) {
    const auto capacity = std::size_t(backend.max_batch());
    for (std::size_t begin = 0; begin < requests.size(); begin += capacity) {
        const auto count = std::min(capacity, requests.size() - begin);
        std::vector<std::vector<std::uint16_t>> packed(count);
        std::vector<infra::Input> inputs;
        inputs.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* tokens = requests[begin + i].tokens;
            backend.prepare(*tokens, packed[i]);
            inputs.push_back({tokens, packed[i]});
        }
        auto answers = backend.evaluate(inputs);
        if (answers.size() != count) throw std::runtime_error{"incorrect inference response count"};
        for (std::size_t i = 0; i < count; ++i)
            predictions[requests[begin + i].index] = std::move(answers[i]);
        ++histogram[int(count)];
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument{"usage: voi_batch_bridge MODEL_DIR"};
    auto network = nn::load_network(argv[1]);
    auto& backends = network.backends;
    std::vector<std::map<int, std::size_t>> histograms(backends.size());
    std::map<std::size_t, std::unique_ptr<Session>> sessions;
    for (std::string line; std::getline(std::cin, line);) {
        const auto wave = Json::parse(line);
        if (!wave.is_array()) throw std::invalid_argument{"expected an array of fight commands"};
        std::vector<std::vector<Request>> groups(backends.size());
        std::vector<int> routed(wave.size(), -1);
        std::set<std::size_t> ids;
        for (std::size_t i = 0; i < wave.size(); ++i) {
            const auto& row = wave[i];
            const auto id = row.at("id").get<std::size_t>();
            if (!ids.insert(id).second) throw std::invalid_argument{"duplicate fight command in a wave"};
            if (row.contains("start")) {
                if (!sessions.emplace(id, std::make_unique<Session>(row.at("start"), network.encoding,
                                                                   Session::Predict{}, false)).second)
                    throw std::invalid_argument{"fight already active"};
                sessions.at(id)->begin(nullptr);
            } else {
                sessions.at(id)->begin(row.at("command"));
            }
            if (const auto* tokens = sessions.at(id)->pending()) {
                const auto backend = std::ranges::find_if(backends, [&](const auto& b) { return b->accepts(*tokens); });
                if (backend == backends.end()) throw std::logic_error{"no backend accepts input"};
                routed[i] = int(backend - backends.begin());
                groups[routed[i]].push_back({i, tokens});
            }
        }
        std::vector<infra::Prediction> predictions(wave.size());
        std::vector<std::future<void>> work;
        for (std::size_t i = 0; i < groups.size(); ++i)
            if (!groups[i].empty()) work.push_back(std::async(std::launch::async, [&, i] {
                evaluate(*backends[i], groups[i], predictions, histograms[i]);
            }));
        for (auto& task : work) task.get();
        auto results = Json::array();
        for (std::size_t i = 0; i < wave.size(); ++i) {
            const auto id = wave[i].at("id").get<std::size_t>();
            const int backend = routed[i];
            auto result = sessions.at(id)->finish(backend >= 0 ? &predictions[i] : nullptr,
                                                 backend >= 0 && std::size_t(backend + 1) != backends.size());
            if (result.contains("win")) sessions.erase(id);
            results.push_back(std::move(result));
        }
        std::cout << results.dump() << std::endl;
    }
    for (std::size_t i = 0; i < backends.size(); ++i)
        std::cerr << "inference_batches " << backends[i]->name() << ' ' << Json(histograms[i]).dump() << '\n';
} catch (const std::exception& e) {
    std::cerr << "voi_batch_bridge: " << e.what() << '\n';
    return 1;
}
