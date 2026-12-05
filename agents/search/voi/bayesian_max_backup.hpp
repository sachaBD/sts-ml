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

// Two deterministic alternatives: the true root value is the max of two independent Uniform(0, 1)
// priors. Observation errors have one shared Gaussian offset and independent Gaussian node errors.
// Integrates out the offset exactly, then uses midpoint quadrature per child. Increase cells_per_child
// and check convergence if the posterior is narrow relative to a grid cell.
MaxBackupPosterior bayesian_max_backup(const MaxBackupObservations&, const MaxBackupNoise&,
                                       std::size_t cells_per_child = 256);

}  // namespace stsrl::search::voi
