#pragma once

#include "agents/search/voi/bayesian_max_backup.hpp"

#include <optional>
#include <span>
#include <vector>

namespace stsrl::search::voi {

struct BackupEvaluation {
    double value;
    std::vector<double> logits;  // One per child, in child order; empty at a leaf.
};

struct BackupNode {
    std::vector<std::size_t> children;
    std::optional<BackupEvaluation> evaluation;
};

struct DeterministicBackupSettings {
    MaxBackupNoise noise;
    double logit_gap_scale = .10;
    double gap_sd = .20;
    double persistence = 1;
    std::size_t value_cells = 64;
    std::size_t offset_cells = 21;
};

// Node 0 is the root. An unevaluated node cannot have an evaluated descendant. Each fork conditions
// the two-move gap/average prior on the parent value being the maximum. A fork without logits uses
// a zero-centered gap prior. The root prior is the max marginal of the first fork reached through
// forced moves, or uniform if there is no fork.
// Grid approximation; compare resolutions when posteriors are narrow. For fixed grid sizes,
// computational work and memory are linear in the number of nodes.
std::vector<ValueMoments> deterministic_bayesian_backup(std::span<const BackupNode>,
                                                       const DeterministicBackupSettings&);

}  // namespace stsrl::search::voi
