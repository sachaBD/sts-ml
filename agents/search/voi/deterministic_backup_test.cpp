#include "agents/search/voi/deterministic_backup.hpp"

#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {

const LogLeafPrior uniform_prior = [](const auto&, auto) { return 0.; };

struct Moments {
    double mean;
    double sd;
};

std::vector<Moments> two_leaf_test_posterior(const DeterministicTree& tree, const LogLeafPrior& prior) {
    constexpr int value_cells = 96;
    constexpr int offset_cells = 48;
    constexpr MaxBackupNoise noise{.10, .10};
    std::vector<double> sums(tree.nodes().size()), squares(tree.nodes().size());
    double total = 0;
    for (int i = 0; i < value_cells; ++i) {
        for (int j = 0; j < value_cells; ++j) {
            const std::array proposed{(i + .5) / value_cells, (j + .5) / value_cells};
            const auto values = backup_values(tree, proposed);
            double weight = 0;
            // At +/- 6 prior SDs the omitted shared-offset tail is negligible for these examples.
            for (int k = 0; k < offset_cells; ++k) {
                const double b = .6 * (2 * (k + .5) / offset_cells - 1);
                weight += std::exp(log_weight(tree, proposed, b, prior, noise));
            }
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
        {Choice{{1, 2}}, BackupEvaluation{.60, {0, 0}}},
        {Leaf{}, BackupEvaluation{.59, {}}},
        {Leaf{}, BackupEvaluation{.90, {}}},
    });
    const auto result = two_leaf_test_posterior(tree, uniform_prior);
    EXPECT_NEAR(result[0].mean, .748309, 2e-4);
    EXPECT_NEAR(result[0].sd, .113973, 2e-4);
    EXPECT_NEAR(result[1].mean, .578642, 2e-4);
    EXPECT_NEAR(result[2].mean, .745795, 2e-4);
}

TEST(DeterministicBackup, WorkedExampleWithUnevaluatedLeaf) {
    const auto prior_at_fork = [](NodeId fork) -> LogLeafPrior {
        return [fork](const DeterministicTree& tree, std::span<const double> leaves) {
            const auto& logits = tree.nodes()[fork].evaluation->logits;
            const double gap = leaves[0] - leaves[1];
            const double z = (gap - .10 * (logits[0] - logits[1])) / .20;
            // Uniform average given the gap has interval width 1-|gap|.
            return -.5 * z * z - std::log1p(-std::abs(gap));
        };
    };
    const DeterministicTree lower({
        {Choice{{1, 2}}, BackupEvaluation{.60, {1, 0}}},
        {Leaf{}, BackupEvaluation{.59, {}}},
        {Leaf{}, std::nullopt},
    });
    const DeterministicTree full({
        {Choice{{1}}, BackupEvaluation{.70, {0}}},
        {Choice{{2, 3}}, BackupEvaluation{.60, {1, 0}}},
        {Leaf{}, BackupEvaluation{.59, {}}},
        {Leaf{}, std::nullopt},
    });
    const auto before = two_leaf_test_posterior(lower, prior_at_fork(0));
    const auto after = two_leaf_test_posterior(full, prior_at_fork(1));
    constexpr std::array expected_before{Moments{.608875, .121479}, Moments{.590105, .122411},
                                         Moments{.437092, .195456}};
    constexpr std::array expected_after{Moments{.640406, .114543}, Moments{.640406, .114543},
                                        Moments{.616885, .119325}, Moments{.473388, .195172}};
    for (NodeId id = 0; id < before.size(); ++id) {
        SCOPED_TRACE(id);
        EXPECT_NEAR(before[id].mean, expected_before[id].mean, 2e-4);
        EXPECT_NEAR(before[id].sd, expected_before[id].sd, 2e-4);
    }
    for (NodeId id = 0; id < after.size(); ++id) {
        SCOPED_TRACE(id);
        EXPECT_NEAR(after[id].mean, expected_after[id].mean, 2e-4);
        EXPECT_NEAR(after[id].sd, expected_after[id].sd, 2e-4);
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
    EXPECT_EQ(backup_values(tree, std::array{.25, .75}), (std::vector{.75, .25, .75, .75, .75}));
    EXPECT_THROW(backup_values(tree, std::array{.75}), std::invalid_argument);
    EXPECT_THROW(backup_values(tree, std::array{-.25, .75}), std::invalid_argument);
}

TEST(DeterministicBackup, ForcedMoveCopiesValueButAddsOwnObservation) {
    const DeterministicTree tree({
        {Choice{{1}}, BackupEvaluation{.60, {0}}},
        {Leaf{}, BackupEvaluation{.50, {}}},
    });
    const DeterministicTree leaf_only({{Leaf{}, BackupEvaluation{.50, {}}}});
    const std::array proposed{.50};
    const MaxBackupNoise noise{.10, .10};
    EXPECT_EQ(backup_values(tree, proposed), (std::vector{.50, .50}));
    EXPECT_NEAR(log_weight(tree, proposed, 0., uniform_prior, noise) -
                    log_weight(leaf_only, proposed, 0., uniform_prior, noise),
                -.5 - std::log(.10 * std::sqrt(2 * std::numbers::pi)), 1e-12);
}

TEST(DeterministicBackup, ScoresSharedOffsetAndEachObservationExactlyOnce) {
    const DeterministicTree tree({
        {Choice{{1}}, BackupEvaluation{.70, {0}}},
        {Choice{{2, 3}}, BackupEvaluation{.60, {1, 0}}},
        {Leaf{}, BackupEvaluation{.59, {}}},
        {Leaf{}, std::nullopt},
    });
    const std::array proposed{.60, .70};
    const LogLeafPrior prior = [](const auto& t, auto leaves) {
        const auto& logits = t.nodes()[1].evaluation->logits;
        return (logits[0] - logits[1]) * (leaves[0] - leaves[1]);
    };
    const MaxBackupNoise noise{.10, .10};
    const double base = log_weight(tree, proposed, 0., uniform_prior, noise);
    const double offset = log_weight(tree, proposed, .10, uniform_prior, noise);
    // Standardized residuals are (0, -1, -.1) at b=0, and (-1, -2, -1.1) at b=.1.
    // The shared error itself adds one standardized residual of +1 in the second case.
    EXPECT_NEAR(offset - base, -.5 * (1. + 4. + 1.21 + 1. - 1. - .01), 1e-12);
    EXPECT_NEAR(log_weight(tree, proposed, 0., prior, noise) - base, -.10, 1e-12);
}

TEST(DeterministicBackup, UnevaluatedLeafAffectsOnlyThePriorAndMax) {
    const DeterministicTree tree({
        {Choice{{1, 2}}, BackupEvaluation{.60, {0, 0}}},
        {Leaf{}, BackupEvaluation{.60, {}}},
        {Leaf{}, std::nullopt},
    });
    const MaxBackupNoise noise{0., .10};
    const double base = log_weight(tree, std::array{.60, .30}, 0., uniform_prior, noise);
    EXPECT_DOUBLE_EQ(log_weight(tree, std::array{.60, .40}, 0., uniform_prior, noise), base);
    EXPECT_NEAR(log_weight(tree, std::array{.60, .80}, 0., uniform_prior, noise) - base, -2., 1e-12);
    const double impossible = log_weight(tree, std::array{.60, .30}, .10, uniform_prior, noise);
    EXPECT_TRUE(std::isinf(impossible) && impossible < 0);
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
}

TEST(DeterministicBackup, BacksUpAndScoresThirtyTwoNodes) {
    std::vector<BackupNode> nodes(32);
    nodes[0] = {Choice{{1}}, BackupEvaluation{.90, {0}}};
    for (NodeId id = 1; id < 16; ++id) {
        nodes[id].shape = Choice{{2 * id, 2 * id + 1}};
        if (id < 8) nodes[id].evaluation = BackupEvaluation{.90, {0, 0}};
    }
    const DeterministicTree tree(std::move(nodes));
    std::array<double, 16> proposed{};
    for (std::size_t i = 0; i < proposed.size(); ++i) proposed[i] = (i + 1.) / 16;
    const auto values = backup_values(tree, proposed);
    ASSERT_EQ(values.size(), 32);
    EXPECT_DOUBLE_EQ(values[0], 1.);
    EXPECT_DOUBLE_EQ(values[2], .5);
    EXPECT_DOUBLE_EQ(values[5], .5);
    EXPECT_DOUBLE_EQ(values[20], 5. / 16);
    EXPECT_TRUE(std::isfinite(log_weight(tree, proposed, .02, uniform_prior, {.10, .10})));

    proposed.fill(.90);
    const double zero_error_log_density = -std::log(.10 * std::sqrt(2 * std::numbers::pi));
    EXPECT_NEAR(log_weight(tree, proposed, 0., uniform_prior, {.10, .10}),
                9 * zero_error_log_density, 1e-12);
}

}  // namespace
}  // namespace stsrl::search::voi
