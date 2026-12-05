#pragma once

#include "agents/search/voi/bayesian_max_backup.hpp"

#include <functional>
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
    // Node 0 is the root. Other IDs need not be in traversal order.
    // Choices must have one or two children, and evaluations must form a prefix of the tree.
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

// The caller supplies a joint log prior over proposed leaf values, conditional on the tree and
// any observed logits. Value observations are handled by log_weight, not by this prior.
using LogLeafPrior = std::function<double(const DeterministicTree&, std::span<const double>)>;

// Score one assignment, not a posterior estimate. A zero shared SD fixes the offset at zero.
double log_weight(const DeterministicTree&, std::span<const double> leaf_values, double shared_offset,
                  const LogLeafPrior&, const MaxBackupNoise&);

}  // namespace stsrl::search::voi
