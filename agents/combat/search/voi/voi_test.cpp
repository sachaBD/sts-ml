#include "agents/combat/search/voi/voi.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/scenarios/jaw_worm.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>

using namespace stsrl::search;

namespace {
voi::Settings settings(double price) {
    return {.price = price, .shortlist = 4,
            .model = {.prior_scale = .02, .shared_sd = .1, .nn_sd = .1, .world_sd = .06, .action_sd = .07}};
}

int enemy_hp(const sts::BattleContext& state) {
    int hp = 0;
    for (int i = 0; i < state.monsters.monsterCount; ++i) hp += std::max(0, state.monsters.arr[i].curHp);
    return hp;
}

// Every state is an even fight; the first legal action leads by one logit.
Evaluation even(const Query& q) {
    Evaluation answer{.5f, std::vector<float>(q.actions.size(), 0.f)};
    answer.logits.front() = 1;
    return answer;
}
}  // namespace

TEST(VoiSearch, WithoutProbesItPlaysAndTargetsTheNetworkPolicy) {
    const auto state = stsrl::scenarios::jaw_worm(7);
    std::mt19937_64 random{1};
    int evaluations = 0;
    const auto result = run(*voi::factory(settings(1))(state, 64, random), [&](const Query& q) {
        ++evaluations;
        return even(q);
    });
    EXPECT_EQ(evaluations, 1);
    EXPECT_EQ(result.action, result.actions.front());
    const double rest = 1 / (std::exp(1.) + double(result.policy.size() - 1));
    EXPECT_NEAR(result.policy.front(), std::exp(1.) * rest, 1e-6);
    for (std::size_t i = 1; i < result.policy.size(); ++i) EXPECT_NEAR(result.policy[i], rest, 1e-6);
}

TEST(VoiSearch, SamplingFollowsThePolicyIncludingActionsOutsideTheShortlist) {
    const auto state = stsrl::scenarios::jaw_worm(7);
    auto config = settings(1);
    config.shortlist = 1;
    std::mt19937_64 random{1};
    const auto greedy = run(*voi::factory(config)(state, 0, random), even);
    ASSERT_GT(greedy.actions.size(), 1);
    config.root_choice = RootChoice::sample;
    const auto factory = voi::factory(config);
    constexpr int draws = 512;
    int leading = 0;
    for (int i = 0; i < draws; ++i) {
        const auto sampled = run(*factory(state, 0, random), even);
        ASSERT_EQ(sampled.policy, greedy.policy);
        leading += sampled.action == greedy.action;
    }
    EXPECT_NEAR(double(leading) / draws, greedy.policy.front(), .10);
}

TEST(VoiSearch, ProbesStayWithinTheCap) {
    const auto state = stsrl::scenarios::jaw_worm(7);
    for (const int cap : {0, 1, 5}) {
        std::mt19937_64 random{1};
        int evaluations = 0;
        run(*voi::factory(settings(0))(state, cap, random), [&](const Query& q) {
            ++evaluations;
            auto answer = even(q);
            answer.value = float(1 - enemy_hp(q.state) / 100.);
            return answer;
        });
        EXPECT_LE(evaluations, cap + 1);
    }
}

TEST(VoiSearch, EvidenceOverturnsThePrior) {
    const auto state = stsrl::scenarios::jaw_worm(7);
    // The network prefers a move that deals no damage, but values every state by the damage dealt so far.
    auto evaluate = [&](const Query& q) {
        Evaluation answer{float(std::clamp(.5 + .02 * (enemy_hp(state) - enemy_hp(q.state)), 0., 1.)),
                          std::vector<float>(q.actions.size(), 0.f)};
        if (enemy_hp(q.state) == enemy_hp(state)) {
            for (std::size_t i = 0; i < q.actions.size(); ++i) {
                auto next = q.state;
                q.actions[i].execute(next);
                if (enemy_hp(next) == enemy_hp(q.state)) {
                    answer.logits[i] = 1;
                    break;
                }
            }
        }
        return answer;
    };
    std::mt19937_64 random{1};
    const auto result = run(*voi::factory(settings(1e-4))(state, 64, random), evaluate);
    auto next = state;
    result.action.execute(next);
    EXPECT_LT(enemy_hp(next), enemy_hp(state));
    const auto chosen = std::ranges::find(result.actions, result.action) - result.actions.begin();
    EXPECT_EQ(std::ranges::max_element(result.policy) - result.policy.begin(), chosen);
}
