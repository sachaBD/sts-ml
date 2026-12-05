#include "agents/search/voi/bayesian_max_backup.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace stsrl::search::voi {

MaxBackupPosterior bayesian_max_backup(const MaxBackupObservations& observed,
                                       const MaxBackupNoise& noise, std::size_t cells_per_child) {
    const auto [v1, v2] = observed.children;
    if (!std::isfinite(observed.root) || !std::isfinite(v1) || !std::isfinite(v2)) {
        throw std::invalid_argument("max backup observations must be finite");
    }
    if (!std::isfinite(noise.shared_sd) || noise.shared_sd < 0 ||
        !std::isfinite(noise.node_sd) || noise.node_sd <= 0 || cells_per_child < 2) {
        throw std::invalid_argument("max backup requires valid noise scales and at least two cells per child");
    }

    // Only the mean residual sees the shared offset. Centered residuals retain the node noise.
    const double mean_sd = std::hypot(noise.shared_sd, noise.node_sd / std::sqrt(3.0));
    double max_log_weight = -std::numeric_limits<double>::infinity();
    double total = 0;
    MaxBackupPosterior sums{};
    for (std::size_t i = 0; i < cells_per_child; ++i) {
        const double x1 = (i + 0.5) / cells_per_child;
        for (std::size_t j = 0; j < cells_per_child; ++j) {
            const double x2 = (j + 0.5) / cells_per_child;
            const double x0 = std::max(x1, x2);
            const double r0 = observed.root - x0, r1 = v1 - x1, r2 = v2 - x2;
            const double mean = (r0 + r1 + r2) / 3.0;
            const double z0 = (r0 - mean) / noise.node_sd;
            const double z1 = (r1 - mean) / noise.node_sd;
            const double z2 = (r2 - mean) / noise.node_sd;
            const double z_mean = mean / mean_sd;
            const double log_weight = -0.5 * (z0 * z0 + z1 * z1 + z2 * z2 + z_mean * z_mean);
            if (!std::isfinite(log_weight)) continue;

            // Keep the largest weight at one to avoid underflow when all pairs fit poorly.
            if (log_weight > max_log_weight) {
                const double rescale = std::exp(max_log_weight - log_weight);
                total *= rescale;
                sums.root_mean *= rescale;
                for (auto& sum : sums.child_means) sum *= rescale;
                max_log_weight = log_weight;
            }
            const double weight = std::exp(log_weight - max_log_weight);
            total += weight;
            sums.root_mean += weight * x0;
            sums.child_means[0] += weight * x1;
            sums.child_means[1] += weight * x2;
        }
    }
    if (total == 0) throw std::runtime_error("no finite log weights in max backup quadrature");
    return {sums.root_mean / total, {sums.child_means[0] / total, sums.child_means[1] / total}};
}

}  // namespace stsrl::search::voi
