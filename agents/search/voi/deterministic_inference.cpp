#include "agents/search/voi/deterministic_backup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {

struct Interval {
    double lo = 0;
    double hi = 1;
    double width() const { return hi - lo; }
    double mid() const { return std::midpoint(lo, hi); }
};

struct Abscissa {
    double point;
    double weight;
};

constexpr std::array gauss3{
    Abscissa{-.7745966692414834, 5. / 9}, Abscissa{0, 8. / 9}, Abscissa{.7745966692414834, 5. / 9},
};
constexpr std::array gauss5{
    Abscissa{-.9061798459386640, .2369268850561891}, Abscissa{-.5384693101056831, .4786286704993665},
    Abscissa{0, .5688888888888889}, Abscissa{.5384693101056831, .4786286704993665},
    Abscissa{.9061798459386640, .2369268850561891},
};

struct NumericalFailure {};

std::array<Interval, 2> bisect(Interval interval) {
    return {{{interval.lo, interval.mid()}, {interval.mid(), interval.hi}}};
}

double log_gap_density(double d, double center, double sd) {
    const double z = (d - center) / sd;
    // At fixed max the uniform-average factor still contributes its inverse interval width.
    return -.5 * z * z - std::log1p(-std::abs(d));
}

template<class F>
double scalar_gauss(F f, Interval bounds) {
    double result = 0;
    for (auto [point, weight] : gauss5) {
        result += weight * f(bounds.mid() + bounds.width() / 2 * point);
    }
    return result * bounds.width() / 2;
}

template<class F>
double refine_scalar(F f, Interval bounds, double coarse, double tolerance, int depth) {
    const auto [left, right] = bisect(bounds);
    const double a = scalar_gauss(f, left), b = scalar_gauss(f, right);
    if (std::abs(a + b - coarse) <= tolerance) return a + b;
    if (depth == 0) throw NumericalFailure{};
    return refine_scalar(f, left, a, tolerance / 2, depth - 1) +
           refine_scalar(f, right, b, tolerance / 2, depth - 1);
}

double log_conditional_gap_density(double gap, double parent, double center, double sd, double tolerance) {
    const double best_z = (std::clamp(center, -parent, parent) - center) / sd;
    const double scale = -.5 * best_z * best_z;
    const auto density = [&](double d) { return std::exp(log_gap_density(d, center, sd) - scale); };
    const Interval negative{-parent, 0}, positive{0, parent};
    const double a = scalar_gauss(density, negative), b = scalar_gauss(density, positive);
    const double target = (a + b) * tolerance;
    const double mass = refine_scalar(density, negative, a, target / 2, 20) +
                        refine_scalar(density, positive, b, target / 2, 20);
    if (!(mass > 0) || !std::isfinite(mass)) throw NumericalFailure{};
    return log_gap_density(gap, center, sd) - scale - std::log(mass);
}

struct TreePrior {
    const DeterministicTree& tree;
    const InferenceSettings& settings;
    const double tolerance;
    std::vector<NodeId> order{0};
    std::vector<double> gap_centers;

    TreePrior(const DeterministicTree& tree, const InferenceSettings& settings)
        : tree(tree), settings(settings), tolerance(std::min(1e-8, settings.absolute_tolerance / 100)),
          gap_centers(tree.nodes().size()) {
        const auto nodes = tree.nodes();
        for (std::size_t i = 0; i < order.size(); ++i) {
            const NodeId id = order[i];
            if (const auto* choice = std::get_if<Choice>(&nodes[id].shape)) {
                order.insert(order.end(), choice->children.begin(), choice->children.end());
                if (choice->children.size() == 2 && nodes[id].evaluation && settings.logit_gap_scale != 0) {
                    const auto& logits = nodes[id].evaluation->logits;
                    gap_centers[id] = settings.logit_gap_scale * (logits[0] - logits[1]);
                    if (!std::isfinite(gap_centers[id])) throw std::invalid_argument("invalid logit gap center");
                }
            }
        }
    }

    std::pair<std::vector<double>, double> leaves_and_log_prior(std::span<const double> unit) const {
        const auto nodes = tree.nodes();
        std::vector<double> values(nodes.size());
        double log_prior = 0;
        double first_gap = 0;
        if (unit.size() == 1) {
            values[0] = unit[0];
        } else {
            first_gap = 2 * unit[1] - 1;
            // At the first fork use (average, gap). The uniform-average density cancels its Jacobian.
            values[0] = std::abs(first_gap) + unit[0] * (1 - std::abs(first_gap));
        }
        std::size_t next = 1;
        for (NodeId id : order) {
            const auto* choice = std::get_if<Choice>(&nodes[id].shape);
            if (!choice) continue;
            const auto& children = choice->children;
            const double parent = values[id];
            if (children.size() == 1) {
                values[children[0]] = parent;
                continue;
            }
            double gap;
            if (next == 1) {
                gap = first_gap;
                const double z = (gap - gap_centers[id]) / settings.gap_sd;
                log_prior -= .5 * z * z;
            } else {
                gap = (2 * unit[next] - 1) * parent;
                log_prior += log_conditional_gap_density(gap, parent, gap_centers[id], settings.gap_sd, tolerance)
                             + std::log(2 * parent);
            }
            ++next;
            values[children[0]] = parent + std::min(0., gap);
            values[children[1]] = parent - std::max(0., gap);
        }
        std::vector<double> leaves;
        for (NodeId id : tree.leaf_nodes()) leaves.push_back(values[id]);
        return {std::move(leaves), log_prior};
    }
};

template<class F>
void tensor_gauss(std::span<const Interval> axes, std::span<double> point, std::span<const Abscissa> rule,
                  double weight, const F& accumulate) {
    if (axes.empty()) {
        accumulate(weight);
        return;
    }
    for (auto [node, w] : rule) {
        const auto interval = axes.front();
        point.front() = interval.mid() + interval.width() / 2 * node;
        tensor_gauss(axes.subspan(1), point.subspan(1), rule, weight * w * interval.width() / 2, accumulate);
    }
}

using Integrals = std::vector<double>;

struct Region {
    std::vector<Interval> axes;
    Integrals estimates;
    Integrals errors;

    double error() const { return *std::ranges::max_element(errors); }
};

std::optional<std::size_t> evaluations_per_region(std::size_t dimensions, std::size_t budget) {
    std::size_t low = 1, high = 1;
    for (std::size_t i = 0; i < dimensions; ++i) {
        if (high > budget / gauss5.size()) return std::nullopt;
        low *= gauss3.size();
        high *= gauss5.size();
    }
    if (low > budget - high) return std::nullopt;
    return low + high;
}

std::optional<std::vector<NodeEstimate>> estimates_within(const Integrals& sums, const Integrals& errors,
                                                          double tolerance) {
    const double mass = sums[0];
    if (!(mass > errors[0])) return std::nullopt;
    std::vector<NodeEstimate> result;
    for (std::size_t i = 1; i < sums.size(); i += 2) {
        const double mean = sums[i] / mass;
        const double sd = std::sqrt(std::max(0., sums[i + 1] / mass - mean * mean));
        const auto bounds = [&](std::size_t j) {
            return Interval{std::max(0., (sums[j] - errors[j]) / (mass + errors[0])),
                            std::min(1., (sums[j] + errors[j]) / (mass - errors[0]))};
        };
        const auto [mean_lo, mean_hi] = bounds(i);
        const auto [second_lo, second_hi] = bounds(i + 1);
        const double sd_lo = std::sqrt(std::max(0., second_lo - mean_hi * mean_hi));
        const double sd_hi = std::sqrt(std::max(0., second_hi - mean_lo * mean_lo));
        if (std::max({mean - mean_lo, mean_hi - mean, sd - sd_lo, sd_hi - sd}) > tolerance) {
            return std::nullopt;
        }
        result.push_back({mean, sd});
    }
    return result;
}

}  // namespace

InferenceResult infer(const DeterministicTree& tree, const InferenceSettings& settings) {
    if (!std::isfinite(settings.logit_gap_scale) || settings.logit_gap_scale < 0 ||
        !std::isfinite(settings.gap_sd) || settings.gap_sd <= 0 ||
        !std::isfinite(settings.absolute_tolerance) || settings.absolute_tolerance <= 0) {
        throw std::invalid_argument("invalid inference settings");
    }
    const auto dimensions = tree.leaf_nodes().size();
    const auto cost = evaluations_per_region(dimensions, settings.max_evaluations);
    if (!cost) return {std::nullopt, 0, InferenceStatus::evaluation_budget_exhausted};

    const TreePrior prior(tree, settings);
    const std::size_t components = 1 + 2 * tree.nodes().size();
    std::vector<double> point(dimensions, .5);
    std::size_t evaluated = 0;
    const auto integrate = [&](std::span<const Interval> axes, std::span<const Abscissa> rule) {
        Integrals sums(components);
        tensor_gauss(axes, point, rule, 1., [&](double quadrature_weight) {
            ++evaluated;
            const auto [leaves, log_prior] = prior.leaves_and_log_prior(point);
            const auto values = backup_values(tree, leaves);
            const double weight = quadrature_weight * std::exp(log_likelihood(tree, leaves, settings.noise) + log_prior);
            if (!std::isfinite(weight)) throw NumericalFailure{};
            sums[0] += weight;
            for (NodeId id = 0; id < values.size(); ++id) {
                sums[1 + 2 * id] += weight * values[id];
                sums[2 + 2 * id] += weight * values[id] * values[id];
            }
        });
        return sums;
    };
    const auto measure = [&](std::vector<Interval> axes) {
        auto low = integrate(axes, gauss3);
        auto high = integrate(axes, gauss5);
        for (std::size_t i = 0; i < low.size(); ++i) {
            low[i] = std::abs(high[i] - low[i]);
            if (!std::isfinite(low[i])) throw NumericalFailure{};
        }
        return Region{std::move(axes), std::move(high), std::move(low)};
    };

    try {
        auto initial = measure(std::vector<Interval>(dimensions));
        auto sums = initial.estimates, errors = initial.errors;
        const auto compare = [](const Region& a, const Region& b) { return a.error() < b.error(); };
        std::priority_queue<Region, std::vector<Region>, decltype(compare)> queue(compare);
        queue.push(std::move(initial));
        while (true) {
            if (auto estimates = estimates_within(sums, errors, settings.absolute_tolerance)) {
                return {std::move(estimates), evaluated, InferenceStatus::converged};
            }
            if (*cost > (settings.max_evaluations - evaluated) / 2) {
                return {std::nullopt, evaluated, InferenceStatus::evaluation_budget_exhausted};
            }
            const auto region = queue.top();
            queue.pop();
            if (!(region.error() > 0)) throw NumericalFailure{};
            auto axes = region.axes;
            const auto widest = std::ranges::max_element(axes, {}, &Interval::width) - axes.begin();
            const auto [left, right] = bisect(axes[widest]);
            axes[widest] = left;
            auto a = measure(axes);
            axes[widest] = right;
            auto b = measure(std::move(axes));
            for (std::size_t i = 0; i < components; ++i) {
                sums[i] += a.estimates[i] + b.estimates[i] - region.estimates[i];
                errors[i] = std::max(0., errors[i] + a.errors[i] + b.errors[i] - region.errors[i]);
            }
            queue.push(std::move(a));
            queue.push(std::move(b));
        }
    } catch (const NumericalFailure&) {
        return {std::nullopt, evaluated, InferenceStatus::numerical_failure};
    }
}

}  // namespace stsrl::search::voi
