#include "agents/search/voi/bayesian_max_backup.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

namespace stsrl::search::voi {
namespace {

TEST(BayesianMaxBackup, WorkedExample) {
    const auto result = bayesian_max_backup({.60, {.59, .90}}, {.10, .10});
    // Continuous reference integrals from the worked example, before rounding for the note.
    EXPECT_NEAR(result.root_mean, .748309, 1e-5);
    EXPECT_NEAR(result.child_means[0], .578642, 1e-5);
    EXPECT_NEAR(result.child_means[1], .745794, 1e-5);
    EXPECT_GT(result.root_mean, result.child_means[1]);
}

TEST(BayesianMaxBackup, SwappingChildrenSwapsTheirMeansOnly) {
    const MaxBackupNoise noise{.15, .07};
    const auto first = bayesian_max_backup({.72, {.25, .63}}, noise);
    const auto swapped = bayesian_max_backup({.72, {.63, .25}}, noise);
    EXPECT_NEAR(first.root_mean, swapped.root_mean, 1e-12);
    EXPECT_NEAR(first.child_means[0], swapped.child_means[1], 1e-12);
    EXPECT_NEAR(first.child_means[1], swapped.child_means[0], 1e-12);
}

TEST(BayesianMaxBackup, UninformativeObservationsRecoverThePrior) {
    const auto result = bayesian_max_backup({.60, {.59, .90}}, {1000., 1000.});
    EXPECT_NEAR(result.root_mean, 2. / 3., 1e-5);
    EXPECT_NEAR(result.child_means[0], .5, 1e-6);
    EXPECT_NEAR(result.child_means[1], .5, 1e-6);
}

TEST(BayesianMaxBackup, RequiresPositiveNodeNoise) {
    EXPECT_THROW(bayesian_max_backup({.60, {.59, .90}}, {.10, 0}), std::invalid_argument);
}

TEST(ForcedRootBackup, WorkedExampleWithUnevaluatedLeaf) {
    const MaxBackupNoise noise{.10, .10};
    const GapPrior prior{.10, .20};
    ForcedRootObservations inputs{std::nullopt, .60, {.59, std::nullopt}};
    const auto lower = bayesian_forced_root_backup(inputs, noise, prior);
    EXPECT_NEAR(lower.root_and_fork.mean, .608875, 1e-5);
    EXPECT_NEAR(lower.root_and_fork.sd, .121479, 1e-5);
    EXPECT_NEAR(lower.leaves[0].mean, .590105, 1e-5);
    EXPECT_NEAR(lower.leaves[0].sd, .122411, 1e-5);
    EXPECT_NEAR(lower.leaves[1].mean, .437092, 1e-5);
    EXPECT_NEAR(lower.leaves[1].sd, .195456, 1e-5);

    inputs.root = .70;
    const auto full = bayesian_forced_root_backup(inputs, noise, prior);
    EXPECT_NEAR(full.root_and_fork.mean, .640406, 1e-5);
    EXPECT_NEAR(full.root_and_fork.sd, .114543, 1e-5);
    EXPECT_NEAR(full.leaves[0].mean, .616885, 1e-5);
    EXPECT_NEAR(full.leaves[0].sd, .119325, 1e-5);
    EXPECT_NEAR(full.leaves[1].mean, .473388, 1e-5);
    EXPECT_NEAR(full.leaves[1].sd, .195172, 1e-5);
}

TEST(ForcedRootBackup, DriftingOffsetMatchesReference) {
    const auto result = bayesian_forced_root_backup({.70, .60, {.59, std::nullopt}},
                                                    {.10, .10}, {.10, .20}, .60);
    EXPECT_NEAR(result.root_and_fork.mean, .642611, 1e-5);
    EXPECT_NEAR(result.root_and_fork.sd, .101300, 1e-5);
    EXPECT_NEAR(result.leaves[0].mean, .617471, 1e-5);
    EXPECT_NEAR(result.leaves[1].mean, .474675, 1e-5);
}

TEST(ForcedRootBackup, SwappingLeavesAlsoFlipsTheGapPrior) {
    const MaxBackupNoise noise{.10, .10};
    const auto first = bayesian_forced_root_backup({.70, .60, {.59, std::nullopt}}, noise, {.10, .20}, .60);
    const auto swapped = bayesian_forced_root_backup({.70, .60, {std::nullopt, .59}}, noise, {-.10, .20}, .60);
    EXPECT_NEAR(first.root_and_fork.mean, swapped.root_and_fork.mean, 1e-12);
    EXPECT_NEAR(first.root_and_fork.sd, swapped.root_and_fork.sd, 1e-12);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NEAR(first.leaves[i].mean, swapped.leaves[1 - i].mean, 1e-12);
        EXPECT_NEAR(first.leaves[i].sd, swapped.leaves[1 - i].sd, 1e-12);
    }
}

}  // namespace
}  // namespace stsrl::search::voi
