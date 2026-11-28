#pragma once
#include "agents/combat/nn/tokens.hpp"
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <utility>

namespace stsrl::voi_combat {
class Session {
public:
    using Json = nlohmann::json;
    // The flag identifies a GPU request for benchmark accounting.
    using Predict = std::function<std::pair<infra::Prediction, bool>(const infra::Tokens&)>;

    Session(const Json& start, nn::Encoding encoding, Predict predict, bool trace);
    ~Session();

    Json root();
    Json run(const Json& command);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace stsrl::voi_combat
