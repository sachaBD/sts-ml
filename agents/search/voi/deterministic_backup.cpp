#include "agents/search/voi/deterministic_backup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {

using Message = std::vector<double>;
constexpr double negative_infinity = -std::numeric_limits<double>::infinity();

double normal_cdf(double z) {
    return .5 * std::erfc(-z / std::sqrt(2.0));
}

void normalize(Message& message) {
    const double peak = *std::max_element(message.begin(), message.end());
    if (!(peak > 0) || !std::isfinite(peak)) {
        throw std::runtime_error("deterministic backup has no finite grid mass; check noise and resolution");
    }
    for (double& mass : message) mass /= peak;
}

std::vector<std::size_t> tree_order(std::span<const BackupNode> tree) {
    if (tree.empty()) throw std::invalid_argument("backup tree must have a root");
    std::vector<bool> seen(tree.size());
    seen[0] = true;
    std::vector<std::size_t> order{0};
    order.reserve(tree.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto& node = tree[order[i]];
        if (node.children.size() > 2) throw std::invalid_argument("backup nodes allow at most two children");
        if (node.evaluation &&
            (node.evaluation->logits.size() != node.children.size() || !std::isfinite(node.evaluation->value) ||
             !std::ranges::all_of(node.evaluation->logits, [](double x) { return std::isfinite(x); }))) {
            throw std::invalid_argument("invalid value or logits in backup evaluation");
        }
        for (std::size_t child : node.children) {
            if (child >= tree.size() || seen[child]) throw std::invalid_argument("backup inputs must form a tree");
            if (!node.evaluation && tree[child].evaluation) {
                throw std::invalid_argument("evaluated node below an unevaluated node");
            }
            seen[child] = true;
            order.push_back(child);
        }
    }
    if (order.size() != tree.size()) throw std::invalid_argument("backup tree has unreachable nodes");
    return order;
}

struct OffsetGrid {
    std::vector<double> offsets;
    std::vector<double> prior;
    std::vector<double> transition;  // Parent offset index first; empty means identity.

    explicit OffsetGrid(const DeterministicBackupSettings& settings) {
        if (settings.noise.shared_sd == 0) {
            offsets = {0};
            prior = {1};
            return;
        }
        const auto count = settings.offset_cells;
        offsets.resize(count);
        prior.resize(count);
        // Grid in stationary standard deviations, assigning the tails to the end cells.
        constexpr double half_width = 4;
        const double step = 2 * half_width / count;
        const auto boundary = [&](std::size_t i) {
            if (i == 0) return negative_infinity;
            if (i == count) return -negative_infinity;
            return -half_width + i * step;
        };
        for (std::size_t j = 0; j < count; ++j) {
            offsets[j] = (-half_width + (j + .5) * step) * settings.noise.shared_sd;
            prior[j] = normal_cdf(boundary(j + 1)) - normal_cdf(boundary(j));
        }
        const double rho = settings.persistence;
        if (rho == 1) return;
        const double drift_sd = std::sqrt((1 - rho) * (1 + rho));
        transition.resize(count * count);
        for (std::size_t i = 0; i < count; ++i) {
            const double mean = rho * (-half_width + (i + .5) * step);
            for (std::size_t j = 0; j < count; ++j) {
                transition[i * count + j] = normal_cdf((boundary(j + 1) - mean) / drift_sd)
                                         - normal_cdf((boundary(j) - mean) / drift_sd);
            }
        }
    }

    Message across_edge(const Message& message, bool toward_parent) const {
        if (transition.empty()) return message;
        Message result(message.size());
        const std::size_t count = offsets.size();
        for (std::size_t base = 0; base < message.size(); base += count) {
            for (std::size_t i = 0; i < count; ++i) {
                for (std::size_t j = 0; j < count; ++j) {
                    const double p = transition[i * count + j];
                    if (toward_parent) result[base + i] += p * message[base + j];
                    else result[base + j] += p * message[base + i];
                }
            }
        }
        return result;
    }
};

struct ForkPrior {
    // For a given parent value cell, integrate over loser cells at or below it, in either order.
    std::vector<std::array<double, 2>> weights;
    std::vector<double> log_max_density;

    ForkPrior(std::size_t cells, double center, double gap_sd)
        : weights(cells * (cells + 1) / 2), log_max_density(cells) {
        for (std::size_t i = 0; i < cells; ++i) {
            const auto start = row(i);
            const double value = (i + .5) / cells;
            double peak = negative_infinity;
            for (std::size_t j = 0; j <= i; ++j) {
                const double low = static_cast<double>(j) / cells;
                const double high = std::min(value, static_cast<double>(j + 1) / cells);
                const double gap = value - (low + high) / 2;
                // p(m | gap) contributes 1/(1-|gap|). The winner/loser coordinates have unit
                // Jacobian. Clip the final loser cell at the parent value.
                const double base = std::log(high - low) - std::log1p(-gap);
                const double left = (gap - center) / gap_sd;
                const double right = (-gap - center) / gap_sd;
                auto& w = weights[start + j];
                w = {base - .5 * left * left, base - .5 * right * right};
                peak = std::max({peak, w[0], w[1]});
            }
            if (!std::isfinite(peak)) throw std::runtime_error("fork prior has no finite grid mass");
            double sum = 0;
            for (std::size_t j = 0; j <= i; ++j) {
                for (double& w : weights[start + j]) {
                    w = std::exp(w - peak);
                    sum += w;
                }
            }
            log_max_density[i] = peak + std::log(sum);
            for (std::size_t j = 0; j <= i; ++j) {
                for (double& w : weights[start + j]) w /= sum;
            }
        }
    }

    static std::size_t row(std::size_t i) { return i * (i + 1) / 2; }
};

struct Backup {
    std::span<const BackupNode> tree;
    const DeterministicBackupSettings& settings;
    const std::vector<std::size_t> order;
    const OffsetGrid offsets;
    const std::size_t values;
    const std::size_t errors;
    const std::size_t cells;
    const ForkPrior neutral;
    std::vector<Message> local;
    std::vector<Message> inside;
    std::vector<Message> up;
    std::vector<Message> outside;

    Backup(std::span<const BackupNode> nodes, const DeterministicBackupSettings& config)
        : tree(nodes), settings(config), order(tree_order(nodes)), offsets(config),
          values(config.value_cells), errors(offsets.offsets.size()), cells(values * errors),
          neutral(values, 0, config.gap_sd), local(nodes.size()), inside(nodes.size()),
          up(nodes.size()), outside(nodes.size()) {}

    double value(std::size_t i) const { return (i + .5) / values; }

    const ForkPrior& fork_prior(std::size_t n, std::optional<ForkPrior>& storage) const {
        if (!tree[n].evaluation || settings.logit_gap_scale == 0) return neutral;
        const auto& logits = tree[n].evaluation->logits;
        const double center = settings.logit_gap_scale * (logits[0] - logits[1]);
        if (center == 0) return neutral;
        storage.emplace(values, center, settings.gap_sd);
        return *storage;
    }

    Message observation(std::size_t n) const {
        Message result(cells, 1);
        if (!tree[n].evaluation) return result;
        double peak = negative_infinity;
        for (std::size_t i = 0; i < values; ++i) {
            for (std::size_t b = 0; b < errors; ++b) {
                const double z = (tree[n].evaluation->value - value(i) - offsets.offsets[b]) / settings.noise.node_sd;
                const double w = -.5 * z * z;
                result[i * errors + b] = w;
                peak = std::max(peak, w);
            }
        }
        if (!std::isfinite(peak)) throw std::runtime_error("observation has no finite grid mass");
        for (double& w : result) w = std::exp(w - peak);
        return result;
    }

    // Both passes use the same fork factor. il/ir are the child indices with the parent's offset fixed.
    template<class Apply>
    void for_fork(std::size_t n, Apply apply) const {
        std::optional<ForkPrior> storage;
        const auto& prior = fork_prior(n, storage);
        for (std::size_t i = 0; i < values; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                const auto [left, right] = prior.weights[ForkPrior::row(i) + j];
                for (std::size_t b = 0; b < errors; ++b) {
                    const auto a = i * errors + b, z = j * errors + b;
                    apply(a, a, z, left);
                    apply(a, z, a, right);
                }
            }
        }
    }

    void upward() {
        for (std::size_t n : order | std::views::reverse) {
            const auto& children = tree[n].children;
            local[n] = observation(n);
            auto& here = inside[n];
            if (children.empty()) {
                here = local[n];
            } else if (children.size() == 1) {
                here = up[children[0]];
            } else {
                here.resize(cells);
                const auto& left = up[children[0]];
                const auto& right = up[children[1]];
                for_fork(n, [&](auto parent, auto il, auto ir, double w) {
                    here[parent] += w * left[il] * right[ir];
                });
            }
            if (!children.empty()) {
                for (std::size_t i = 0; i < cells; ++i) here[i] *= local[n][i];
            }
            normalize(here);
            if (n != 0) up[n] = offsets.across_edge(here, true);
        }
    }

    Message root_prior() const {
        std::size_t first = 0;
        while (tree[first].children.size() == 1) first = tree[first].children[0];
        Message value_prior(values, 1);
        if (tree[first].children.size() == 2) {
            std::optional<ForkPrior> storage;
            value_prior = fork_prior(first, storage).log_max_density;
            const double peak = *std::max_element(value_prior.begin(), value_prior.end());
            for (double& w : value_prior) w = std::exp(w - peak);
        }
        Message prior(cells);
        for (std::size_t i = 0; i < values; ++i) {
            for (std::size_t b = 0; b < errors; ++b) prior[i * errors + b] = value_prior[i] * offsets.prior[b];
        }
        return prior;
    }

    ValueMoments posterior(std::size_t n) const {
        double total = 0, sum = 0, squares = 0;
        for (std::size_t i = 0; i < values; ++i) {
            for (std::size_t b = 0; b < errors; ++b) {
                const auto k = i * errors + b;
                const double w = inside[n][k] * outside[n][k];
                total += w;
                sum += w * value(i);
                squares += w * value(i) * value(i);
            }
        }
        if (!(total > 0)) throw std::runtime_error("posterior has no grid mass; increase resolution");
        const double mean = sum / total;
        return {mean, std::sqrt(std::max(0.0, squares / total - mean * mean))};
    }

    std::vector<ValueMoments> downward() {
        std::vector<ValueMoments> output(tree.size());
        outside[0] = root_prior();
        for (std::size_t n : order) {
            output[n] = posterior(n);
            const auto& children = tree[n].children;
            if (children.empty()) continue;
            // Outside evidence and this observation only; never send a child its own inside likelihood.
            Message context = std::move(outside[n]);
            for (std::size_t i = 0; i < cells; ++i) context[i] *= local[n][i];
            normalize(context);
            if (children.size() == 1) {
                outside[children[0]] = offsets.across_edge(context, false);
                normalize(outside[children[0]]);
                continue;
            }
            Message left(cells), right(cells);
            const auto& left_up = up[children[0]];
            const auto& right_up = up[children[1]];
            for_fork(n, [&](auto parent, auto il, auto ir, double w) {
                const double mass = w * context[parent];
                left[il] += mass * right_up[ir];
                right[ir] += mass * left_up[il];
            });
            outside[children[0]] = offsets.across_edge(left, false);
            outside[children[1]] = offsets.across_edge(right, false);
            normalize(outside[children[0]]);
            normalize(outside[children[1]]);
        }
        return output;
    }
};

}  // namespace

std::vector<ValueMoments> deterministic_bayesian_backup(std::span<const BackupNode> tree,
                                                       const DeterministicBackupSettings& settings) {
    if (!std::isfinite(settings.noise.shared_sd) || settings.noise.shared_sd < 0 ||
        !std::isfinite(settings.noise.node_sd) || settings.noise.node_sd <= 0 ||
        !std::isfinite(settings.logit_gap_scale) || settings.logit_gap_scale < 0 ||
        !std::isfinite(settings.gap_sd) || settings.gap_sd <= 0 ||
        !std::isfinite(settings.persistence) || settings.persistence < 0 || settings.persistence > 1 ||
        settings.value_cells < 2 || settings.offset_cells < 3) {
        throw std::invalid_argument("invalid deterministic backup settings");
    }
    Backup backup(tree, settings);
    backup.upward();
    return backup.downward();
}

}  // namespace stsrl::search::voi
