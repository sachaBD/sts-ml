#pragma once
#include "infra/inference/backend.hpp"

namespace stsrl::infra {
// The host installs Module.predictTokens before the first inference.
std::vector<Prediction> web_predict(std::span<const Tokens> requests, int width);
}  // namespace stsrl::infra
