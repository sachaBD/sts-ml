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

}  // namespace
}  // namespace stsrl::search::voi
