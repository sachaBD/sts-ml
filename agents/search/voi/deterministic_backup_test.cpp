#include "agents/search/voi/deterministic_backup.hpp"

#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <stdexcept>

namespace stsrl::search::voi {
namespace {

TEST(DeterministicBackup, MatchesFourNodeReferenceWithSharedAndDriftingError) {
    const std::array tree{
        BackupNode{{1}, BackupEvaluation{.70, {0}}},
        BackupNode{{2, 3}, BackupEvaluation{.60, {1, 0}}},
        BackupNode{{}, BackupEvaluation{.59, {}}},
        BackupNode{},
    };
    for (const double rho : {0., .60, 1.}) {
        SCOPED_TRACE(rho);
        const DeterministicBackupSettings settings{.noise = {.10, .10}, .persistence = rho,
                                                    .value_cells = 160, .offset_cells = 61};
        const auto exact = bayesian_forced_root_backup({.70, .60, {.59, std::nullopt}},
                                                       settings.noise, {.10, .20}, rho, 512);
        const auto actual = deterministic_bayesian_backup(tree, settings);
        const std::array expected{exact.root_and_fork, exact.root_and_fork, exact.leaves[0], exact.leaves[1]};
        for (std::size_t i = 0; i < tree.size(); ++i) {
            SCOPED_TRACE(i);
            EXPECT_NEAR(actual[i].mean, expected[i].mean, 3e-4);
            EXPECT_NEAR(actual[i].sd, expected[i].sd, 3e-4);
        }
    }
}

TEST(DeterministicBackup, MatchingForcedValuesShareTheSamePosterior) {
    const std::array tree{
        BackupNode{{2}, BackupEvaluation{.46, {10}}},
        BackupNode{{}, BackupEvaluation{.54, {}}},
        BackupNode{{1}, BackupEvaluation{.50, {40}}},
    };
    const auto result = deterministic_bayesian_backup(tree, {.noise = {.07, .06}, .offset_cells = 61});
    for (auto moments : result) {
        EXPECT_NEAR(moments.mean, .50, 1e-12);
        // Averaging three readings shrinks the local noise, not the shared offset.
        EXPECT_NEAR(moments.sd, std::sqrt(.07 * .07 + .06 * .06 / 3), 2e-4);
    }
}

TEST(DeterministicBackup, DeepEvidenceUpdatesAnUnobservedSibling) {
    std::array tree{
        BackupNode{{1, 2}, BackupEvaluation{.65, {0, 0}}},
        BackupNode{{3, 4}, BackupEvaluation{.58, {0, 0}}},
        BackupNode{},
        BackupNode{},
        BackupNode{},
    };
    const DeterministicBackupSettings settings{.noise = {0., .09}};
    const auto before = deterministic_bayesian_backup(tree, settings);
    tree[3].evaluation = BackupEvaluation{.93, {}};
    const auto after = deterministic_bayesian_backup(tree, settings);
    EXPECT_GT(after[0].mean, before[0].mean + .05);
    EXPECT_GT(after[1].mean, before[1].mean + .05);
    EXPECT_GT(std::abs(after[2].mean - before[2].mean), .01);
    EXPECT_GE(after[0].mean, after[1].mean);
    EXPECT_GE(after[1].mean, after[4].mean);
}

TEST(DeterministicBackup, RejectsInvalidTopologyAndEvaluationMask) {
    const DeterministicBackupSettings settings{.noise = {.10, .10}};
    std::array tree{BackupNode{{1}, std::nullopt}, BackupNode{{}, BackupEvaluation{.5, {}}}, BackupNode{}};
    EXPECT_THROW(deterministic_bayesian_backup(tree, settings), std::invalid_argument);
    tree[0].evaluation = BackupEvaluation{.5, {0}};
    EXPECT_THROW(deterministic_bayesian_backup(tree, settings), std::invalid_argument);  // orphan
    tree[0].children = {1, 2};
    EXPECT_THROW(deterministic_bayesian_backup(tree, settings), std::invalid_argument);  // missing logit
    tree[0].children = {1, 2, 1};
    tree[0].evaluation->logits = {0, 0, 0};
    EXPECT_THROW(deterministic_bayesian_backup(tree, settings), std::invalid_argument);  // nonbinary
}

TEST(DeterministicBackup, ThousandNodeMixedEvaluationTree) {
    constexpr std::size_t count = 1023;
    std::vector<BackupNode> tree(count);
    for (std::size_t i = 0; 2 * i + 2 < count; ++i) {
        tree[i].children = {2 * i + 1, 2 * i + 2};
        if (i < 255) tree[i].evaluation = BackupEvaluation{.63, {.01 * (i % 5), 0}};
    }
    const auto result = deterministic_bayesian_backup(tree, {.noise = {.10, .10}, .persistence = .60});
    ASSERT_EQ(result.size(), count);
    for (std::size_t i = 0; i < count; ++i) {
        EXPECT_GE(result[i].mean, 0.);
        EXPECT_LE(result[i].mean, 1.);
        EXPECT_GE(result[i].sd, 0.);
        EXPECT_LE(result[i].sd, .5);
        for (auto child : tree[i].children) EXPECT_GE(result[i].mean + 1e-12, result[child].mean);
    }
}

}  // namespace
}  // namespace stsrl::search::voi
