#pragma once
// A search never calls the network itself: it asks for evaluations. Whoever drives it decides how to answer, so one GPU can serve many searches at once (infra/workers), or a test can answer one search inline.
#include "combat/BattleContext.h"
#include "sim/search/Action.h"
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

namespace stsrl::search {
using sts::search::Action;
using WinProbability = float;

enum class RootChoice { sample, argmax };

// The search owns what a Query views until it is evaluated; logits answer its actions in the same order.
struct Query {
    const sts::BattleContext& state;
    std::span<const Action> actions;
};

struct Evaluation {
    WinProbability value;
    std::vector<float> logits;
    // Win-bin probability masses, ordered by increasing HP fraction; borrowed for evaluated().
    std::span<const float> winning_hp_bins{};
    struct RolloutHp {
        double mix = 0;
        int winning_hp = 0;  // zero on defeat or timeout
    } rollout_hp{};
};

struct Result {
    Action action;
    std::vector<Action> actions;
    std::vector<float> policy;
    float value;  // backed-up search objective
};

class CombatSearch {
public:
    virtual ~CombatSearch() = default;
    // Queries that can be answered together; empty once the search is done.
    virtual std::span<const Query> pending() const = 0;
    virtual void evaluated(std::span<const Evaluation>) = 0;  // one per pending query, in order
    virtual Result result() const = 0;
};

// A fresh search for one decision with the given simulation budget. It draws all its randomness from `random`, so
// the caller decides reproducibility.
using SearchFactory =
    std::function<std::unique_ptr<CombatSearch>(const sts::BattleContext&, int simulations, std::mt19937_64& random)>;

template<class F>
concept Evaluator = std::is_invocable_r_v<Evaluation, F&, const Query&>;

Result run(CombatSearch& search, Evaluator auto&& evaluate) {
    for (auto queries = search.pending(); !queries.empty(); queries = search.pending()) {
        std::vector<Evaluation> evaluations;
        for (const auto& query : queries) evaluations.push_back(evaluate(query));
        search.evaluated(evaluations);
    }
    return search.result();
}
}  // namespace stsrl::search
