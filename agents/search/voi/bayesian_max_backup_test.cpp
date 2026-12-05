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

}  // namespace
}  // namespace stsrl::search::voi
