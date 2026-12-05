#include "agents/search/voi/deterministic_backup.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {

std::span<const NodeId> children(const BackupNode& node) {
    if (const auto* choice = std::get_if<Choice>(&node.shape)) return choice->children;
    return {};
}

double log_normal_density(double error, double sd) {
    const double z = error / sd;
    return -.5 * z * z - std::log(sd) - .5 * std::log(2 * std::numbers::pi);
}

}  // namespace

DeterministicTree::DeterministicTree(std::vector<BackupNode> nodes) : nodes_(std::move(nodes)) {
    if (nodes_.empty()) throw std::invalid_argument("backup tree must have a root");
    std::vector<bool> seen(nodes_.size());
    seen[0] = true;
    order_.push_back(0);
    for (std::size_t i = 0; i < order_.size(); ++i) {
        const auto& node = nodes_[order_[i]];
        const auto edges = children(node);
        if (std::holds_alternative<Choice>(node.shape) && (edges.empty() || edges.size() > 2)) {
            throw std::invalid_argument("a choice must have one or two children");
        }
        if (node.evaluation &&
            (node.evaluation->logits.size() != edges.size() || !std::isfinite(node.evaluation->value) ||
             !std::ranges::all_of(node.evaluation->logits, [](double x) { return std::isfinite(x); }))) {
            throw std::invalid_argument("invalid value or logits in backup evaluation");
        }
        for (NodeId child : edges) {
            if (child >= nodes_.size() || seen[child]) throw std::invalid_argument("backup inputs must form a tree");
            if (!node.evaluation && nodes_[child].evaluation) {
                throw std::invalid_argument("evaluated node below an unevaluated node");
            }
            seen[child] = true;
            order_.push_back(child);
        }
    }
    if (order_.size() != nodes_.size()) throw std::invalid_argument("backup tree has unreachable nodes");
    for (NodeId id = 0; id < nodes_.size(); ++id) {
        if (std::holds_alternative<Leaf>(nodes_[id].shape)) leaves_.push_back(id);
    }
}

std::vector<double> backup_values(const DeterministicTree& tree, std::span<const double> leaf_values) {
    if (leaf_values.size() != tree.leaves_.size()) throw std::invalid_argument("expected one value per leaf");
    std::vector<double> values(tree.nodes_.size());
    for (std::size_t i = 0; i < leaf_values.size(); ++i) {
        const double x = leaf_values[i];
        if (!(x >= 0 && x <= 1)) throw std::invalid_argument("leaf values must be win probabilities");
        values[tree.leaves_[i]] = x;
    }
    for (NodeId id : tree.order_ | std::views::reverse) {
        const auto edges = children(tree.nodes_[id]);
        if (edges.empty()) continue;
        values[id] = values[edges.front()];
        for (NodeId child : edges.subspan(1)) values[id] = std::max(values[id], values[child]);
    }
    return values;
}

double log_weight(const DeterministicTree& tree, std::span<const double> leaf_values, double shared_offset,
                  const LogLeafPrior& prior, const MaxBackupNoise& noise) {
    if (!prior || !std::isfinite(shared_offset) || !std::isfinite(noise.shared_sd) || noise.shared_sd < 0 ||
        !std::isfinite(noise.node_sd) || noise.node_sd <= 0) {
        throw std::invalid_argument("invalid backup prior, shared offset or noise scales");
    }
    const auto values = backup_values(tree, leaf_values);
    const double log_prior = prior(tree, leaf_values);
    if (std::isnan(log_prior) || log_prior == std::numeric_limits<double>::infinity()) {
        throw std::invalid_argument("leaf prior must return a finite log weight or negative infinity");
    }
    if (noise.shared_sd == 0 && shared_offset != 0) return -std::numeric_limits<double>::infinity();
    double result = log_prior;
    if (noise.shared_sd > 0) result += log_normal_density(shared_offset, noise.shared_sd);
    const auto nodes = tree.nodes();
    for (NodeId id = 0; id < nodes.size(); ++id) {
        if (const auto& observation = nodes[id].evaluation) {
            result += log_normal_density(observation->value - values[id] - shared_offset, noise.node_sd);
        }
    }
    return result;
}

}  // namespace stsrl::search::voi
