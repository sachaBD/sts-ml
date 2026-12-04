#pragma once
#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace stsrl::search {
inline std::vector<double> softmax(std::vector<double> x) {
    const double top = *std::max_element(x.begin(), x.end());
    double sum = 0;
    for (auto& v : x) sum += v = std::exp(v - top);
    for (auto& v : x) v /= sum;
    return x;
}

// mctx qtransform_completed_by_mix_value, shifted to zero without min-max rescaling.
inline std::vector<double> completed_q(double value, std::span<const double> prior,
                                      auto visits, auto q, double scale, double maxvisit_init,
                                      double value_divisor = 1.) {
    double prior_visited = 0, weighted = 0;
    int most = 0, total = 0;
    for (std::size_t i = 0; i < prior.size(); ++i) {
        const auto count = visits(i);
        if (!count) continue;
        prior_visited += prior[i]; weighted += prior[i] * q(i);
        most = std::max(most, count); total += count;
    }
    const double mixed = prior_visited > 0 ? (value + total * weighted / prior_visited) / (total + 1) : value;
    std::vector<double> completed(prior.size());
    for (std::size_t i = 0; i < completed.size(); ++i) completed[i] = visits(i) ? q(i) : mixed;
    const double low = *std::min_element(completed.begin(), completed.end());
    for (auto& v : completed) v = (maxvisit_init + most) * scale * ((v - low) / value_divisor);
    return completed;
}

// mctx seq_halving.get_sequence_of_considered_visits, stopping before a partial pass so every round
// visits its considered actions equally.
inline std::vector<int> halving_schedule(int m, int simulations) {
    if (simulations <= 0) return {};
    m = std::min(m, std::max(1, simulations / 2));
    std::vector<int> out;
    if (m <= 1) { for (int i = 0; i < simulations; ++i) out.push_back(i); return out; }
    const int log2m = int(std::ceil(std::log2(double(m))));
    std::vector<int> visits(m, 0);
    for (int considered = m; int(out.size()) + considered <= simulations; considered = std::max(2, considered / 2)) {
        const int extra = std::max(1, int(double(simulations) / (log2m * considered)));
        for (int r = 0; r < extra && int(out.size()) + considered <= simulations; ++r) {
            for (int i = 0; i < considered; ++i) out.push_back(visits[i]);
            for (int i = 0; i < considered; ++i) ++visits[i];
        }
    }
    return out;
}

}
