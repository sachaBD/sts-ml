#pragma once
#include "agents/search/gumbel.hpp"
#include <random>

namespace stsrl::overworld {
// A root-only tree: each visit samples a world, executes one macro transition and backs up its leaf.
class GumbelRoot {
public:
    GumbelRoot(std::span<const float> logits, double value, int budget, int candidates,
               double value_scale, double noise_scale, std::mt19937_64& random)
        : logits_(logits.begin(), logits.end()), value_(value), budget_(budget), value_scale_(value_scale),
          prior_(search::softmax(logits_)), noise_(logits.size()), visits_(logits.size()), means_(logits.size()),
          schedule_(search::halving_schedule(std::min<int>(candidates, logits.size()), budget)), worlds_(budget) {
        std::extreme_value_distribution<double> gumbel;
        for (auto& n : noise_) n = noise_scale ? noise_scale * gumbel(random) : 0.;
        for (auto& world : worlds_) world = random();
    }

    bool done() const { return count_ == budget_; }
    std::size_t next() const { return count_ < int(schedule_.size()) ? best(schedule_[count_]) : selected(); }
    std::uint64_t world(std::size_t action) const { return worlds_.at(visits_[action]); }

    void observe(std::size_t action, double value) {
        means_[action] += (value - means_[action]) / ++visits_[action];
        ++count_;
    }

    std::size_t selected() const {
        return best(*std::max_element(visits_.begin(), visits_.end()));
    }

    std::vector<double> policy() const { return search::softmax(scores()); }

private:
    std::vector<double> scores() const {
        auto scores = search::completed_q(value_, prior_, [&](std::size_t i) { return visits_[i]; },
                                          [&](std::size_t i) { return means_[i]; }, value_scale_, 50.);
        for (std::size_t i = 0; i < scores.size(); ++i) scores[i] += logits_[i];
        return scores;
    }

    std::size_t best(int considered_visits) const {
        auto ranked = scores();
        for (std::size_t i = 0; i < ranked.size(); ++i)
            ranked[i] = visits_[i] == considered_visits ? ranked[i] + noise_[i] : -INFINITY;
        return std::ranges::max_element(ranked) - ranked.begin();
    }

    std::vector<double> logits_;
    double value_;
    int budget_;
    double value_scale_;
    std::vector<double> prior_, noise_;
    std::vector<int> visits_;
    std::vector<double> means_;
    std::vector<int> schedule_;
    std::vector<std::uint64_t> worlds_;
    int count_ = 0;
};
}
