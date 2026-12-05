#include "agents/search/voi/deterministic_backup.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {

struct Moments {
    double mean;
    double sd;
};

std::vector<Moments> two_leaf_test_posterior(const DeterministicTree& tree, NodeId fork) {
    constexpr int cells = 96;
    const auto& logits = tree.nodes()[fork].evaluation->logits;
    std::vector<double> sums(tree.nodes().size()), squares(tree.nodes().size());
    double total = 0;
    for (int i = 0; i < cells; ++i) {
        for (int j = 0; j < cells; ++j) {
            const std::array proposed{(i + .5) / cells, (j + .5) / cells};
            const auto values = backup_values(tree, proposed);
            const double gap = proposed[0] - proposed[1];
            const double z = (gap - .10 * (logits[0] - logits[1])) / .20;
            // The uniform average conditional on the gap has interval width 1-|gap|.
            const double log_prior = -.5 * z * z - std::log1p(-std::abs(gap));
            const double weight = std::exp(log_likelihood(tree, proposed, {.10, .10}) + log_prior);
            total += weight;
            for (NodeId id = 0; id < values.size(); ++id) {
                sums[id] += weight * values[id];
                squares[id] += weight * values[id] * values[id];
            }
        }
    }
    std::vector<Moments> result;
    for (NodeId id = 0; id < sums.size(); ++id) {
        const double mean = sums[id] / total;
        result.push_back({mean, std::sqrt(squares[id] / total - mean * mean)});
    }
    return result;
}

TEST(DeterministicBackup, WorkedExample) {
    const DeterministicTree tree({
        {Choice{{1}}, BackupEvaluation{.70, {0}}},
        {Choice{{2, 3}}, BackupEvaluation{.60, {1, 0}}},
        {Leaf{}, BackupEvaluation{.59, {}}},
        {Leaf{}, std::nullopt},
    });
    const auto posterior = two_leaf_test_posterior(tree, 1);
    constexpr std::array expected{Moments{.640406, .114543}, Moments{.640406, .114543},
                                  Moments{.616885, .119325}, Moments{.473388, .195172}};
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
    const auto a = two_leaf_test_posterior(first, 0);
    const auto b = two_leaf_test_posterior(swapped, 0);
    const std::array<NodeId, 3> permutation{0, 2, 1};
    for (NodeId id = 0; id < a.size(); ++id) {
        EXPECT_NEAR(a[id].mean, b[permutation[id]].mean, 1e-12);
        EXPECT_NEAR(a[id].sd, b[permutation[id]].sd, 1e-12);
    }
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

}  // namespace
}  // namespace stsrl::search::voi
