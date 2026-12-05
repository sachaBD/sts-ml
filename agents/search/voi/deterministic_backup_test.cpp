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
        // A test prior: reward a signed gap in the direction of the policy logits.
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
    // One forced move to a full binary tree. Only the upper eight nodes are evaluated.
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

    // Giving every leaf the observed value makes every node residual zero at b=0.
    proposed.fill(.90);
    const double zero_error_log_density = -std::log(.10 * std::sqrt(2 * std::numbers::pi));
    EXPECT_NEAR(log_weight(tree, proposed, 0., uniform_prior, {.10, .10}),
                9 * zero_error_log_density, 1e-12);
}

}  // namespace
}  // namespace stsrl::search::voi
