#include "agents/search/voi/bayesian_max_backup.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace stsrl::search::voi {
namespace {

// Numerical reference for the documented four-node example, not a tree API.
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

struct ObservationLikelihood {
    // Distances in the order root, fork, first leaf, second leaf.
    static constexpr int distance[4][4] = {
        {0, 1, 2, 2}, {1, 0, 1, 1}, {2, 1, 0, 2}, {2, 1, 2, 0},
    };
    std::array<std::size_t, 4> nodes{};
    std::array<double, 4> observed{};
    double lower[4][4]{};
    std::size_t size = 0;

    ObservationLikelihood(const ForcedRootObservations& input, const MaxBackupNoise& noise,
                          double persistence) {
        const std::array readings{input.root, std::optional{input.fork}, input.leaves[0], input.leaves[1]};
        for (std::size_t i = 0; i < readings.size(); ++i) {
            if (!readings[i]) continue;
            if (!std::isfinite(*readings[i])) throw std::invalid_argument("observations must be finite");
            nodes[size] = i;
            observed[size++] = *readings[i];
        }

        // Integrate out the Gaussian offsets by factoring the covariance of the observed nodes only.
        const double shared_variance = noise.shared_sd * noise.shared_sd;
        const double node_variance = noise.node_sd * noise.node_sd;
        const std::array correlation{1.0, persistence, persistence * persistence};
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double cov = shared_variance * correlation[distance[nodes[i]][nodes[j]]];
                if (i == j) cov += node_variance;
                for (std::size_t k = 0; k < j; ++k) cov -= lower[i][k] * lower[j][k];
                if (i == j) {
                    if (!std::isfinite(cov) || cov <= 0) {
                        throw std::invalid_argument("observation covariance is not numerically positive definite");
                    }
                    lower[i][i] = std::sqrt(cov);
                } else {
                    lower[i][j] = cov / lower[j][j];
                }
            }
        }
    }

    double squared_error(const std::array<double, 4>& values) const {
        // Solve L z = observed - values; z^T z is the Gaussian squared error.
        std::array<double, 4> z{};
        double result = 0;
        for (std::size_t i = 0; i < size; ++i) {
            double residual = observed[i] - values[nodes[i]];
            for (std::size_t j = 0; j < i; ++j) residual -= lower[i][j] * z[j];
            z[i] = residual / lower[i][i];
            result += z[i] * z[i];
        }
        return result;
    }
};

struct WeightedMoments {
    double max_log_weight = -std::numeric_limits<double>::infinity();
    double total = 0;
    std::array<double, 3> sum{}, squares{};

    void add(double log_weight, const std::array<double, 3>& values) {
        if (!std::isfinite(log_weight)) return;
        if (log_weight > max_log_weight) {
            const double rescale = std::exp(max_log_weight - log_weight);
            total *= rescale;
            for (auto& x : sum) x *= rescale;
            for (auto& x : squares) x *= rescale;
            max_log_weight = log_weight;
        }
        const double weight = std::exp(log_weight - max_log_weight);
        total += weight;
        for (std::size_t i = 0; i < values.size(); ++i) {
            sum[i] += weight * values[i];
            squares[i] += weight * values[i] * values[i];
        }
    }

    ValueMoments at(std::size_t i) const {
        if (total == 0) throw std::runtime_error("no finite log weights in forced-root quadrature");
        const double mean = sum[i] / total;
        return {mean, std::sqrt(std::max(0.0, squares[i] / total - mean * mean))};
    }
};

ForcedRootPosterior bayesian_forced_root_backup(const ForcedRootObservations& observed,
                                                const MaxBackupNoise& noise, const GapPrior& prior,
                                                double persistence = 1, std::size_t cells_per_axis = 256) {
    if (!std::isfinite(noise.shared_sd) || noise.shared_sd < 0 ||
        !std::isfinite(noise.node_sd) || noise.node_sd <= 0 ||
        !std::isfinite(prior.center) || !std::isfinite(prior.scale) || prior.scale <= 0 ||
        !std::isfinite(persistence) || persistence < 0 || persistence > 1 || cells_per_axis < 2) {
        throw std::invalid_argument("forced-root backup requires valid noise, prior and quadrature settings");
    }

    const ObservationLikelihood likelihood(observed, noise, persistence);
    WeightedMoments moments;
    for (double sign : {-1.0, 1.0}) {
        for (std::size_t i = 0; i < cells_per_axis; ++i) {
            const double gap = sign * (i + 0.5) / cells_per_axis;
            const double z_gap = (gap - prior.center) / prior.scale;
            // Use a uniform grid in the normalized leaf average so each cell has equal mass given the gap.
            for (std::size_t j = 0; j < cells_per_axis; ++j) {
                const double u = (j + 0.5) / cells_per_axis;
                const double average = 0.5 + (u - 0.5) * (1 - std::abs(gap));
                const double leaf1 = average + gap / 2;
                const double leaf2 = average - gap / 2;
                const double max_value = std::max(leaf1, leaf2);
                const double error = likelihood.squared_error({max_value, max_value, leaf1, leaf2});
                moments.add(-0.5 * (error + z_gap * z_gap), {max_value, leaf1, leaf2});
            }
        }
    }
    return {moments.at(0), {moments.at(1), moments.at(2)}};
}

TEST(ForcedRootBackup, WorkedExampleWithUnevaluatedLeaf) {
    const MaxBackupNoise noise{.10, .10};
    const GapPrior prior{.10, .20};
    ForcedRootObservations inputs{std::nullopt, .60, {.59, std::nullopt}};
    const auto lower = bayesian_forced_root_backup(inputs, noise, prior);
    EXPECT_NEAR(lower.root_and_fork.mean, .608875, 1e-5);
    EXPECT_NEAR(lower.root_and_fork.sd, .121479, 1e-5);
    EXPECT_NEAR(lower.leaves[0].mean, .590105, 1e-5);
    EXPECT_NEAR(lower.leaves[0].sd, .122411, 1e-5);
    EXPECT_NEAR(lower.leaves[1].mean, .437092, 1e-5);
    EXPECT_NEAR(lower.leaves[1].sd, .195456, 1e-5);

    inputs.root = .70;
    const auto full = bayesian_forced_root_backup(inputs, noise, prior);
    EXPECT_NEAR(full.root_and_fork.mean, .640406, 1e-5);
    EXPECT_NEAR(full.root_and_fork.sd, .114543, 1e-5);
    EXPECT_NEAR(full.leaves[0].mean, .616885, 1e-5);
    EXPECT_NEAR(full.leaves[0].sd, .119325, 1e-5);
    EXPECT_NEAR(full.leaves[1].mean, .473388, 1e-5);
    EXPECT_NEAR(full.leaves[1].sd, .195172, 1e-5);
}

TEST(ForcedRootBackup, DriftingOffsetMatchesReference) {
    const auto result = bayesian_forced_root_backup({.70, .60, {.59, std::nullopt}},
                                                    {.10, .10}, {.10, .20}, .60);
    EXPECT_NEAR(result.root_and_fork.mean, .642611, 1e-5);
    EXPECT_NEAR(result.root_and_fork.sd, .101300, 1e-5);
    EXPECT_NEAR(result.leaves[0].mean, .617471, 1e-5);
    EXPECT_NEAR(result.leaves[1].mean, .474675, 1e-5);
}

TEST(ForcedRootBackup, SwappingLeavesAlsoFlipsTheGapPrior) {
    const MaxBackupNoise noise{.10, .10};
    const auto first = bayesian_forced_root_backup({.70, .60, {.59, std::nullopt}}, noise, {.10, .20}, .60);
    const auto swapped = bayesian_forced_root_backup({.70, .60, {std::nullopt, .59}}, noise, {-.10, .20}, .60);
    EXPECT_NEAR(first.root_and_fork.mean, swapped.root_and_fork.mean, 1e-12);
    EXPECT_NEAR(first.root_and_fork.sd, swapped.root_and_fork.sd, 1e-12);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NEAR(first.leaves[i].mean, swapped.leaves[1 - i].mean, 1e-12);
        EXPECT_NEAR(first.leaves[i].sd, swapped.leaves[1 - i].sd, 1e-12);
    }
}

}  // namespace
}  // namespace stsrl::search::voi
