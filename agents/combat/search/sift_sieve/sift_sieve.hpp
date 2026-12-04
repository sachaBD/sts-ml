#pragma once
#include "agents/combat/search/search.hpp"

namespace stsrl::search {
struct PolicyChoice {
    std::size_t index;
    std::vector<float> probabilities;
};
PolicyChoice choose_policy(std::span<const float> logits, RootChoice, std::mt19937_64&);
SearchFactory sift_sieve(RootChoice);
}  // namespace stsrl::search
