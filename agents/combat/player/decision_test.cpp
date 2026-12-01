#include "agents/combat/player/decision.hpp"
#include "agents/combat/player/fake_network.hpp"
#include "agents/combat/nn/tokens.hpp"
#include "agents/combat/search/config.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/scenarios/jaw_worm.hpp"
#include <algorithm>
#include <gtest/gtest.h>

using namespace stsrl::player;
using namespace stsrl::nn;
using stsrl::combat::legal_actions;

namespace {
const stsrl::search::SearchConfig config{.sims = 8, .particles = 2, .gumbel_scale = 1, .rollout_mix = 0.5};

struct Counts {
    std::size_t sent = 0, reused = 0;
};

// As nn_play decides, given the previous decision's answers; collects what reaches the network.
stsrl::search::Result decide(const Fight& fight, Answers& answers, std::vector<std::vector<float>>& sent,
                             Counts* counts = nullptr) {
    const stsrl::nn::NetworkEvaluator network{Encoding::entity};
    auto random = fight.decision_random();
    Decision decision{config.factory()(fight.state(), config.sims, random), network, std::move(answers)};
    for (auto requests = decision.pending(); !requests.empty(); requests = decision.pending()) {
        std::vector<stsrl::infra::Prediction> predictions;
        for (const auto& request : requests) {
            sent.push_back(request.data);
            predictions.push_back(fake_network(request));
        }
        decision.evaluated(predictions);
    }
    if (counts) *counts = {decision.sent(), decision.reused()};
    answers = std::move(decision).answers();
    return decision.result();
}

stsrl::search::Result decide(const Fight& fight) {
    Answers none;
    std::vector<std::vector<float>> sent;
    return decide(fight, none, sent);
}

const std::vector<std::uint64_t> seeds{1, 2, 3};
}  // namespace

TEST(Fight, AutoPlaysForcedMovesAndStopsOnlyAtARealChoice) {
    for (const auto seed : seeds) {
        auto start = stsrl::scenarios::jaw_worm(seed);
        if (seed == 1) start.player.energy = 0;  // begins with a forced End Turn
        int observed = 0;
        Fight fight{start, seed, [&](const auto& state, auto action, bool forced) {
            const auto actions = legal_actions(state);
            EXPECT_NE(std::ranges::find(actions, action), actions.end());
            EXPECT_EQ(forced, actions.size() == 1);
            ++observed;
        }};
        std::mt19937_64 random{seed};
        for (;;) {
            EXPECT_EQ(observed, fight.steps());
            ASSERT_TRUE(fight.over() || legal_actions(fight.state()).size() > 1);
            if (fight.over()) break;
            const auto actions = legal_actions(fight.state());
            fight.play(actions[random() % actions.size()]);
        }
    }
}

TEST(Fight, TheDecisionAfterEndTurnFollowsChance) {
    for (const auto seed : seeds) {
        Fight fight{stsrl::scenarios::jaw_worm(seed), seed};
        EXPECT_TRUE(fight.after_chance()) << "the opening hand is drawn";
        std::mt19937_64 random{seed};
        while (!fight.over()) {
            const auto actions = legal_actions(fight.state());
            const auto action = actions[random() % actions.size()];
            fight.play(action);
            if (action.getActionType() == sts::search::ActionType::END_TURN && !fight.over())
                EXPECT_TRUE(fight.after_chance()) << "seed " << seed;
        }
    }
}

// Played with the previous decision's answers, replayed without them.
TEST(Decision, DependsOnlyOnTheFightStartAndTheMovesSoFar) {
    for (const auto seed : seeds) {
        Fight played{stsrl::scenarios::jaw_worm(seed), seed};
        Answers answers;
        std::vector<std::vector<float>> sent;
        std::vector<sts::search::Action> moves;
        std::vector<stsrl::search::Result> results;
        while (!played.over()) {
            results.push_back(decide(played, answers, sent));
            moves.push_back(results.back().action);
            played.play(moves.back());
        }
        for (std::size_t k = 0; k < results.size(); ++k) {
            Fight replay{stsrl::scenarios::jaw_worm(seed), seed};
            for (std::size_t i = 0; i < k; ++i) replay.play(moves[i]);
            const auto r = decide(replay);
            EXPECT_EQ(r.action, results[k].action) << "seed " << seed << " decision " << k;
            EXPECT_EQ(r.policy, results[k].policy) << "seed " << seed << " decision " << k;
            EXPECT_EQ(r.value, results[k].value) << "seed " << seed << " decision " << k;
        }
    }
}

TEST(Decision, NeverResendsARequestThePreviousDecisionSent) {
    int reused = 0;
    for (const auto seed : seeds) {
        Fight fight{stsrl::scenarios::jaw_worm(seed), seed};
        Answers answers;
        std::vector<std::vector<float>> previous;
        while (!fight.over()) {
            std::vector<std::vector<float>> sent, fresh;
            Counts counts;
            const auto r = decide(fight, answers, sent, &counts);
            Answers none;
            decide(fight, none, fresh);
            EXPECT_EQ(counts.sent, sent.size()) << "seed " << seed;
            EXPECT_EQ(counts.sent + counts.reused, fresh.size()) << "seed " << seed;
            for (const auto& request : sent) EXPECT_EQ(std::ranges::count(previous, request), 0) << "seed " << seed;
            reused += int(fresh.size() - sent.size());
            previous = std::move(sent);
            fight.play(r.action);
        }
    }
    EXPECT_GT(reused, 0);
}

TEST(NetworkEvaluator, HpExpectationWeightsOnlyVictoryBins) {
    constexpr int losses = layout::outcome::loss_bins, wins = layout::outcome::win_bins;
    stsrl::infra::Prediction prediction{0.5f, {}};
    EXPECT_FALSE(NetworkEvaluator::answer(prediction).winning_hp_fraction);
    prediction.outcome.resize(losses + wins);
    prediction.outcome.front() = 0.5f;
    prediction.outcome[losses] = 0.125f;
    prediction.outcome.back() = 0.375f;
    const auto hp = NetworkEvaluator::answer(prediction).winning_hp_fraction;
    ASSERT_TRUE(hp);
    EXPECT_FLOAT_EQ(*hp, (0.125 * 0.5 + 0.375 * (wins - 0.5)) / wins);
}
