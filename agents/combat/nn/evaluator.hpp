#pragma once
// The network as a search evaluator. Asynchronous by design: a query goes out as tokens, and the prediction that
// comes back (from whoever runs inference, e.g. infra's batched backends) is read as the search's evaluation.
#include "agents/combat/nn/tokens.hpp"
#include "agents/combat/search/search.hpp"
#include "infra/inference/backend.hpp"

namespace stsrl::nn {
class NetworkEvaluator {
public:
    explicit NetworkEvaluator(Encoding encoding) : encoding_{encoding} {}
    infra::Tokens request(const search::Query& query) const { return encode(query.state, query.actions, encoding_); }
    static search::Evaluation answer(const infra::Prediction& prediction) {
        search::Evaluation result{prediction.value, prediction.logits};
        constexpr int losses = layout::outcome::loss_bins, wins = layout::outcome::win_bins;
        if (prediction.outcome.size() == losses + wins) {
            double hp = 0;
            for (int i = 0; i < wins; ++i)
                hp += prediction.outcome[losses + i] * ((i + 0.5) / wins);
            result.winning_hp_fraction = float(hp);
        }
        return result;
    }

private:
    Encoding encoding_;
};
}  // namespace stsrl::nn
