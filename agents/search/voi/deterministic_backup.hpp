#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace stsrl::search::voi {

using NodeId = std::size_t;

struct Leaf {};

struct Choice {
    std::vector<NodeId> children;
};

struct BackupEvaluation {
    double value;
    std::vector<double> logits;  // One per child, in child order; empty at a leaf.
};

struct BackupNode {
    std::variant<Leaf, Choice> shape;
    std::optional<BackupEvaluation> evaluation;
};

class DeterministicTree {
public:
    // Node 0 is the root.
    explicit DeterministicTree(std::vector<BackupNode> nodes);

    std::span<const BackupNode> nodes() const { return nodes_; }
    std::span<const NodeId> leaf_nodes() const { return leaves_; }

private:
    std::vector<BackupNode> nodes_;
    std::vector<NodeId> leaves_;
    std::vector<NodeId> order_;

    friend std::vector<double> backup_values(const DeterministicTree&, std::span<const double>);
};

// The input is in leaf_nodes() order; the output is indexed by NodeId.
std::vector<double> backup_values(const DeterministicTree&, std::span<const double> leaf_values);

struct MaxBackupNoise {
    double shared_sd;
    double node_sd;
};

// Marginalizes the shared Gaussian offset. The caller supplies any leaf prior separately.
double log_likelihood(const DeterministicTree&, std::span<const double> leaf_values, const MaxBackupNoise&);

struct InferenceSettings {
    MaxBackupNoise noise;
    double logit_gap_scale = .10;
    double gap_sd = .20;
    double absolute_tolerance = 5e-4;
    std::size_t max_evaluations = 250'000;
};

struct NodeEstimate {
    double mean;
    double sd;
};

enum class InferenceStatus { converged, evaluation_budget_exhausted, numerical_failure };

struct InferenceResult {
    // Indexed by NodeId; absent when the integration did not meet its error target.
    std::optional<std::vector<NodeEstimate>> estimates;
    std::size_t evaluations;
    InferenceStatus status;
};

// The first fork uses the gap/average prior; deeper forks condition it on the backed-up parent value.
// The tolerance applies to the estimated numerical error in each posterior mean and SD.
InferenceResult infer(const DeterministicTree&, const InferenceSettings&);

}  // namespace stsrl::search::voi
