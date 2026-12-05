#include "agents/search/voi/deterministic_backup.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {

TEST(DeterministicBackup, WorkedExample) {
    const DeterministicTree tree({
        {Choice{{1}}, BackupEvaluation{.70, {0}}},
        {Choice{{2, 3}}, BackupEvaluation{.60, {1, 0}}},
        {Leaf{}, BackupEvaluation{.59, {}}},
        {Leaf{}, std::nullopt},
    });
    const auto result = infer(tree, {.noise = {.10, .10}, .absolute_tolerance = 2e-4});
    ASSERT_EQ(result.status, InferenceStatus::converged) << result.evaluations;
    ASSERT_TRUE(result.estimates);
    const auto& posterior = *result.estimates;
    constexpr std::array expected{NodeEstimate{.640406, .114543}, NodeEstimate{.640406, .114543},
                                  NodeEstimate{.616885, .119325}, NodeEstimate{.473388, .195172}};
    ASSERT_EQ(posterior.size(), expected.size());
    for (NodeId id = 0; id < posterior.size(); ++id) {
        SCOPED_TRACE(id);
        EXPECT_NEAR(posterior[id].mean, expected[id].mean, 2e-4);
        EXPECT_NEAR(posterior[id].sd, expected[id].sd, 2e-4);
    }
}

TEST(DeterministicBackup, SwappingChildrenAndLogitsSwapsTheirPosteriors) {
    const DeterministicTree first({
        {Choice{{1, 2}}, BackupEvaluation{.65, {1.5, -.2}}},
        {Leaf{}, BackupEvaluation{.55, {}}},
        {Leaf{}, std::nullopt},
    });
    const DeterministicTree swapped({
        {Choice{{1, 2}}, BackupEvaluation{.65, {-.2, 1.5}}},
        {Leaf{}, std::nullopt},
        {Leaf{}, BackupEvaluation{.55, {}}},
    });
    const InferenceSettings settings{.noise = {.10, .10}, .absolute_tolerance = 2e-4};
    const auto a = infer(first, settings);
    const auto b = infer(swapped, settings);
    ASSERT_TRUE(a.estimates) << a.evaluations;
    ASSERT_TRUE(b.estimates) << b.evaluations;
    const std::array<NodeId, 3> permutation{0, 2, 1};
    for (NodeId id = 0; id < permutation.size(); ++id) {
        EXPECT_NEAR((*a.estimates)[id].mean, (*b.estimates)[permutation[id]].mean, 4e-4);
        EXPECT_NEAR((*a.estimates)[id].sd, (*b.estimates)[permutation[id]].sd, 4e-4);
    }
}

TEST(DeterministicBackup, EvidenceReachesRootLeavesAndMiddleNodes) {
    std::vector<BackupNode> nodes{
        {Choice{{1}}, BackupEvaluation{.65, {0}}},
        {Choice{{2, 3}}, BackupEvaluation{.60, {.4, 0}}},
        {Choice{{4, 5}}, BackupEvaluation{.57, {0, 0}}},
        {Leaf{}, std::nullopt},
        {Leaf{}, std::nullopt},
        {Leaf{}, std::nullopt},
    };
    const InferenceSettings settings{.noise = {.10, .10}, .absolute_tolerance = 1e-3};
    const auto base = infer(DeterministicTree(nodes), settings);
    ASSERT_TRUE(base.estimates) << base.evaluations;
    nodes[4].evaluation = BackupEvaluation{.85, {}};
    const auto with_leaf = infer(DeterministicTree(nodes), settings);
    ASSERT_TRUE(with_leaf.estimates) << with_leaf.evaluations;
    EXPECT_GT((*with_leaf.estimates)[0].mean, (*base.estimates)[0].mean + .01);
    EXPECT_GT((*with_leaf.estimates)[2].mean, (*base.estimates)[2].mean + .01);

    nodes[0].evaluation->value = .85;
    const auto with_root = infer(DeterministicTree(nodes), settings);
    ASSERT_TRUE(with_root.estimates) << with_root.evaluations;
    EXPECT_GT((*with_root.estimates)[2].mean, (*with_leaf.estimates)[2].mean + .01);
    EXPECT_GT((*with_root.estimates)[4].mean, (*with_leaf.estimates)[4].mean + .01);
}

TEST(DeterministicBackup, ExpandingAnUnevaluatedLeafDoesNotChangeExistingPosteriors) {
    const std::vector<BackupNode> unexpanded{
        {Choice{{1, 2}}, BackupEvaluation{.63, {1, 0}}},
        {Leaf{}, BackupEvaluation{.57, {}}},
        {Leaf{}, std::nullopt},
    };
    auto expanded = unexpanded;
    expanded[2].shape = Choice{{3, 4}};
    expanded.resize(5);
    const InferenceSettings settings{.noise = {.10, .10}, .absolute_tolerance = 1e-3};
    const auto before = infer(DeterministicTree(unexpanded), settings);
    const auto after = infer(DeterministicTree(expanded), settings);
    ASSERT_TRUE(before.estimates) << before.evaluations;
    ASSERT_TRUE(after.estimates) << after.evaluations;
    for (NodeId id = 0; id < unexpanded.size(); ++id) {
        EXPECT_NEAR((*before.estimates)[id].mean, (*after.estimates)[id].mean, 2e-3);
        EXPECT_NEAR((*before.estimates)[id].sd, (*after.estimates)[id].sd, 2e-3);
    }
}

TEST(DeterministicBackup, FailsExplicitlyWhenIntegrationBudgetIsExhausted) {
    const DeterministicTree tree({{Leaf{}, BackupEvaluation{.5, {}}}});
    const auto result = infer(tree, {.noise = {.10, .10}, .absolute_tolerance = 1e-8, .max_evaluations = 8});
    EXPECT_FALSE(result.estimates);
    EXPECT_EQ(result.status, InferenceStatus::evaluation_budget_exhausted);
    EXPECT_EQ(result.evaluations, 8);
}

TEST(DeterministicBackup, BacksUpByShapeInAnyNodeOrder) {
    const DeterministicTree tree({
        {Choice{{2}}, std::nullopt},
        {Leaf{}, std::nullopt},
        {Choice{{3, 1}}, std::nullopt},
        {Choice{{4}}, std::nullopt},
        {Leaf{}, std::nullopt},
    });
    EXPECT_EQ((std::vector<NodeId>{tree.leaf_nodes().begin(), tree.leaf_nodes().end()}),
              (std::vector<NodeId>{1, 4}));
    for (const auto proposed : {std::array{.25, .75}, std::array{.75, .25}}) {
        const auto values = backup_values(tree, proposed);
        EXPECT_EQ(values[0], values[2]);
        EXPECT_EQ(values[2], std::max(values[1], values[3]));
        EXPECT_EQ(values[3], values[4]);
        EXPECT_EQ(values[1], proposed[0]);
        EXPECT_EQ(values[4], proposed[1]);
    }
}

TEST(DeterministicBackup, IndependentForcedObservationsFactorize) {
    const DeterministicTree tree({
        {Choice{{1}}, BackupEvaluation{.60, {0}}},
        {Leaf{}, BackupEvaluation{.50, {}}},
    });
    const DeterministicTree parent({{Leaf{}, BackupEvaluation{.60, {}}}});
    const DeterministicTree child({{Leaf{}, BackupEvaluation{.50, {}}}});
    const MaxBackupNoise noise{0, .10};
    for (double proposed : {.40, .50, .65}) {
        const std::array values{proposed};
        EXPECT_NEAR(log_likelihood(tree, values, noise),
                    log_likelihood(parent, values, noise) + log_likelihood(child, values, noise), 1e-12);
    }
}

TEST(DeterministicBackup, MatchingForcedObservationsSharpenLikelihood) {
    const DeterministicTree two({
        {Choice{{1}}, BackupEvaluation{.50, {0}}},
        {Leaf{}, BackupEvaluation{.50, {}}},
    });
    const DeterministicTree one({{Leaf{}, BackupEvaluation{.50, {}}}});
    for (const MaxBackupNoise noise : {MaxBackupNoise{0, .10}, MaxBackupNoise{.20, .10}}) {
        const auto peak_drop = [&](const DeterministicTree& tree, double proposed) {
            return log_likelihood(tree, std::array{.50}, noise) -
                   log_likelihood(tree, std::array{proposed}, noise);
        };
        EXPECT_GT(peak_drop(two, .65), peak_drop(one, .65));
        EXPECT_NEAR(peak_drop(two, .35), peak_drop(two, .65), 1e-12);
    }
}

TEST(DeterministicBackup, UnevaluatedLeafChangesLikelihoodOnlyThroughObservedMax) {
    const DeterministicTree tree({
        {Choice{{1, 2}}, BackupEvaluation{.60, {0, 0}}},
        {Leaf{}, BackupEvaluation{.60, {}}},
        {Leaf{}, std::nullopt},
    });
    for (const MaxBackupNoise noise : {MaxBackupNoise{0, .10}, MaxBackupNoise{.10, .10}}) {
        const double base = log_likelihood(tree, std::array{.60, .30}, noise);
        EXPECT_DOUBLE_EQ(log_likelihood(tree, std::array{.60, .40}, noise), base);
        EXPECT_LT(log_likelihood(tree, std::array{.60, .80}, noise), base);
    }
}

TEST(DeterministicBackup, RejectsInvalidTopologyAndEvaluations) {
    EXPECT_THROW(DeterministicTree({}), std::invalid_argument);
    EXPECT_THROW(DeterministicTree({BackupNode{Choice{{}}, std::nullopt}}), std::invalid_argument);
    EXPECT_THROW(DeterministicTree({{Choice{{1, 2, 3}}, std::nullopt}, {}, {}, {}}), std::invalid_argument);
    EXPECT_THROW(DeterministicTree({{Choice{{1}}, std::nullopt}, {Leaf{}, BackupEvaluation{.5, {}}}}),
                 std::invalid_argument);
    EXPECT_THROW(DeterministicTree({{Choice{{1}}, BackupEvaluation{.5, {}}}, {}}), std::invalid_argument);
    EXPECT_THROW(DeterministicTree({{Choice{{1}}, std::nullopt}, {Choice{{0}}, std::nullopt}}),
                 std::invalid_argument);
    EXPECT_THROW(DeterministicTree({BackupNode{}, BackupNode{}}), std::invalid_argument);
    const DeterministicTree leaf({BackupNode{}});
    EXPECT_THROW(backup_values(leaf, std::array<double, 0>{}), std::invalid_argument);
    EXPECT_THROW(backup_values(leaf, std::array{-.25}), std::invalid_argument);
    EXPECT_THROW(log_likelihood(leaf, std::array{.5}, {.1, 0}), std::invalid_argument);
    EXPECT_DOUBLE_EQ(log_likelihood(leaf, std::array{.5}, {.1, .1}), 0);
}

TEST(DeterministicBackup, BackupsAreMonotoneOnThirtyTwoNodes) {
    std::vector<BackupNode> nodes(32);
    nodes[0] = {Choice{{1}}, BackupEvaluation{.90, {0}}};
    for (NodeId id = 1; id < 16; ++id) {
        nodes[id].shape = Choice{{2 * id, 2 * id + 1}};
        if (id < 8) nodes[id].evaluation = BackupEvaluation{.90, {0, 0}};
    }
    const DeterministicTree tree(std::move(nodes));
    std::array<double, 16> proposed{};
    for (std::size_t i = 0; i < proposed.size(); ++i) proposed[i] = (i + 1.) / (proposed.size() + 1);
    const auto before = backup_values(tree, proposed);
    ASSERT_EQ(before.size(), 32);
    proposed.back() = 1.;
    const auto after = backup_values(tree, proposed);
    for (NodeId id = 0; id < before.size(); ++id) EXPECT_GE(after[id], before[id]);
    EXPECT_GT(after[0], before[0]);
    EXPECT_EQ(after[2], before[2]);
    EXPECT_EQ(after[0], after[1]);
    EXPECT_EQ(after[0], *std::ranges::max_element(proposed));
    EXPECT_TRUE(std::isfinite(log_likelihood(tree, proposed, {.10, .10})));
}

TEST(DeterministicBackup, InfersSameValueThroughoutThirtyTwoNodeForcedChain) {
    std::vector<BackupNode> nodes(32);
    for (NodeId id = 0; id + 1 < nodes.size(); ++id) nodes[id].shape = Choice{{id + 1}};
    const InferenceSettings settings{.noise = {.04, .10}};
    const auto prior = infer(DeterministicTree(nodes), settings);
    ASSERT_TRUE(prior.estimates);
    ASSERT_EQ(prior.estimates->size(), 32);
    for (const auto& estimate : *prior.estimates) {
        EXPECT_NEAR(estimate.mean, .5, 1e-12);
        EXPECT_NEAR(estimate.sd, std::sqrt(1. / 12), 1e-12);
    }

    for (NodeId id = 0; id < 8; ++id) nodes[id].evaluation = BackupEvaluation{.65, {0}};
    const auto posterior = infer(DeterministicTree(std::move(nodes)), settings);
    ASSERT_TRUE(posterior.estimates);
    ASSERT_EQ(posterior.estimates->size(), 32);
    for (const auto& estimate : *posterior.estimates) {
        EXPECT_NEAR(estimate.mean, .65, settings.absolute_tolerance);
        EXPECT_EQ(estimate.mean, posterior.estimates->front().mean);
        EXPECT_EQ(estimate.sd, posterior.estimates->front().sd);
        EXPECT_LT(estimate.sd, prior.estimates->front().sd);
    }
}

}  // namespace
}  // namespace stsrl::search::voi
