#pragma once

#include <array>
#include <cstddef>

namespace stsrl::search::voi {

struct MaxBackupObservations {
    double root;
    std::array<double, 2> children;
};

struct MaxBackupNoise {
    double shared_sd;
    double node_sd;
};

struct MaxBackupPosterior {
    double root_mean;
    std::array<double, 2> child_means;
};

// Reference posterior with independent Uniform(0, 1) child priors and one shared Gaussian offset.
MaxBackupPosterior bayesian_max_backup(const MaxBackupObservations&, const MaxBackupNoise&,
                                       std::size_t cells_per_child = 256);

}  // namespace stsrl::search::voi
