#pragma once

#include <array>
#include <cstddef>
#include <optional>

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

struct ForcedRootObservations {
    std::optional<double> root;
    double fork;
    std::array<std::optional<double>, 2> leaves;
};

// Gaussian parameters before truncating the signed gap (leaf 1 minus leaf 2) to [-1, 1].
// The caller supplies these from the policy logits. Given the gap, the leaf average is uniform
// over the feasible interval.
struct GapPrior {
    double center;
    double scale;
};

struct ValueMoments {
    double mean;
    double sd;
};

struct ForcedRootPosterior {
    ValueMoments root_and_fork;
    std::array<ValueMoments, 2> leaves;
};

// The root has one deterministic move to the fork, which has two deterministic moves. Missing
// observations contribute no likelihood; both leaves still contribute to max. The stationary
// shared error has correlation persistence^distance, with 1 meaning a single shared offset.
// O(cells_per_axis^2) reference quadrature, not a general tree solver. Omit root to look at the
// lower subtree alone, or supply it to update the posterior of every node.
ForcedRootPosterior bayesian_forced_root_backup(const ForcedRootObservations&, const MaxBackupNoise&,
                                                const GapPrior&, double persistence = 1,
                                                std::size_t cells_per_axis = 256);

}  // namespace stsrl::search::voi
