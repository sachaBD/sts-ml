#include "agents/combat/search/voi/voi.hpp"
#include "environments/combat/public.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace stsrl::search::voi {
namespace {
double probability(double value) { return std::clamp(value, 0., 1.); }
// A bounded forecast with mean exactly zero or one would never revise this move.
double unresolved_prior(double value) { return std::clamp(value, 1e-3, 1 - 1e-3); }

// Positive nodes of the 9-point probabilists' Gauss-Hermite rule and its center, weights summing to one over all 9.
constexpr std::pair<double, double> normal_rule[]{{0., .40634920634920635},
                                                   {1.0232556637891326, .24409750289493953},
                                                   {2.07684797867783, .04991640676521782},
                                                   {3.20542900285647, .0027891413212317692},
                                                   {4.512745863399783, 2.2345844007746607e-05}};

struct Sample {
    int world;
    double value;
    int child;  // -1: a leaf outcome
    bool exact;
};

struct Edge {
    std::size_t action;  // index into the node's legal actions
    double logit_gap;    // from the node's leading logit
    bool terminal = false;
    int child = -1;
    std::vector<Sample> samples;  // chance outcomes below a public node, in draw order
    std::optional<double> outcome;  // a leaf outcome without a child node
    bool exact = false;
};

struct Node {
    sts::BattleContext state;
    std::vector<Action> actions;
    std::vector<int> parents;
    int depth, world;  // world -1: the public state
    double value;
    std::vector<Edge> edges;
};

struct Step {
    int node;
    std::size_t edge;
    int world, depth;
    bool sample;  // another world of a chance edge, else the edge's first outcome
};

struct MeanVariance {
    double mean, variance;
};

struct NodeEstimate {
    double value;
    std::vector<double> action_values;
    std::vector<MeanVariance> latent;
};

struct Evidence {
    double initial, continuation, variance;
};

// One edge replaced by a hypothetical observation.
struct Revision {
    int node = -1;
    std::size_t edge = 0;
    const Edge* replacement = nullptr;
};

std::vector<Edge> shortlist(std::span<const float> logits, int limit) {
    std::vector<std::size_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
    order.resize(std::min(order.size(), std::size_t(limit)));
    std::vector<Edge> edges;
    for (const auto i : order) {
        Edge edge;
        edge.action = i;
        edge.logit_gap = double(logits[i]) - double(logits[order[0]]);
        edges.push_back(std::move(edge));
    }
    return edges;
}

void play(sts::BattleContext& state, std::uint64_t key, bool& chance) {
    for (const auto a : combat::legal_actions(state))
        if (combat::action_key(state, a) == key) {
            chance = a.execute(state).isChance();
            return;
        }
    throw std::runtime_error{"voi: public move missing from particle"};
}

class Voi final : public CombatSearch {
public:
    Voi(const sts::BattleContext& observed, const Settings& settings, int cap, std::uint64_t seed)
        : s_{settings}, cap_{cap}, random_{seed}, observed_{observed}, root_actions_{combat::legal_actions(observed)} {
        if (root_actions_.empty()) throw std::invalid_argument{"voi: root needs a legal action"};
        query_.emplace(Query{observed_, root_actions_});
    }

    std::span<const Query> pending() const override {
        return query_ ? std::span<const Query>{&*query_, 1} : std::span<const Query>{};
    }

    void evaluated(std::span<const Evaluation> answers) override {
        if (!query_ || answers.size() != 1 || answers[0].logits.size() != query_->actions.size())
            throw std::invalid_argument{"voi: needs one prediction per query in legal action order"};
        query_.reset();
        const auto value = answers[0].value;
        const auto& logits = answers[0].logits;
        if (nodes_.empty()) {
            nodes_.push_back({observed_, root_actions_, {}, 0, -1, value, shortlist(logits, s_.shortlist)});
            by_key_[{combat::observation_key(observed_), -1}] = 0;
            root_logits_ = logits;
        } else {
            auto probe = std::move(*probe_);
            probe_.reset();
            record(probe.step, probe.chance, value, false, std::move(probe.state), std::move(probe.actions), logits);
        }
        advance();
    }

    Result result() const override {
        if (!result_) throw std::logic_error{"voi: search not finished"};
        return *result_;
    }

private:
    struct Probe {
        Step step;
        bool chance;
        sts::BattleContext state;
        std::vector<Action> actions;
    };

    // Probes until playing now beats every probe's expected uplift, or the cap.
    void advance() {
        for (;;) {
            const auto base = estimates();
            std::optional<Step> chosen;
            double best = s_.price;  // playing now
            if (probes_ < cap_)
                for (const auto& step : frontier()) {
                    const double gain = uplift(base, step);
                    // Ties go to playing now, then to the shallower probe, then to frontier order.
                    if (gain > best || (chosen && gain == best && step.depth < chosen->depth)) {
                        chosen = step;
                        best = gain;
                    }
                }
            if (!chosen) return finish(base);
            ++probes_;
            if (probe(*chosen)) return;
        }
    }

    // Plays the step in a sampled world; true when the network must evaluate where it lands.
    bool probe(const Step& step) {
        const auto& from = nodes_[step.node];
        while (world_seeds_.size() <= std::size_t(step.world)) world_seeds_.push_back(random_());
        auto state = from.world >= 0 ? from.state : combat::particles(from.state, 1, world_seeds_[step.world]).front();
        bool chance = false;
        play(state, combat::action_key(from.state, from.actions[from.edges[step.edge].action]), chance);
        while (state.outcome == sts::Outcome::UNDECIDED) {
            const auto forced = combat::legal_actions(state);
            if (forced.size() != 1) break;
            chance |= forced[0].execute(state).isChance();
        }
        if (state.outcome != sts::Outcome::UNDECIDED) {
            record(step, chance, double(state.outcome == sts::Outcome::PLAYER_VICTORY), true, std::move(state), {}, {});
            return false;
        }
        auto actions = combat::legal_actions(state);
        probe_.emplace(Probe{step, chance, std::move(state), std::move(actions)});
        query_.emplace(Query{probe_->state, probe_->actions});
        return true;
    }

    void record(const Step& step, bool chance, double value, bool terminal, sts::BattleContext state,
                std::vector<Action> actions, std::span<const float> logits) {
        const int world = chance || nodes_[step.node].world >= 0 ? step.world : -1;
        const std::pair key{combat::observation_key(state), world};
        const auto found = by_key_.find(key);
        const int existing = found == by_key_.end() ? -1 : found->second;
        if (terminal || (existing >= 0 && reaches(existing, step.node))) {
            outcome(step, chance, value, -1, terminal);
        } else if (existing >= 0) {
            outcome(step, chance, value, existing, false);
            auto& parents = nodes_[existing].parents;
            if (std::ranges::find(parents, step.node) == parents.end()) parents.push_back(step.node);
        } else {
            const int child = int(nodes_.size());
            const int depth = nodes_[step.node].depth + 1;
            nodes_.push_back({std::move(state), std::move(actions), {step.node}, depth, world, value,
                              shortlist(logits, s_.shortlist)});
            outcome(step, chance, value, child, false);
            by_key_[key] = child;
        }
    }

    void outcome(const Step& step, bool chance, double value, int child, bool exact) {
        auto& node = nodes_[step.node];
        auto& edge = node.edges[step.edge];
        if (chance && node.world < 0) {
            edge.samples.push_back({step.world, value, child, exact});
            return;
        }
        edge.child = child;
        edge.terminal = child < 0;
        edge.outcome = child < 0 ? std::optional{value} : std::nullopt;
        edge.exact = exact;
    }

    bool reaches(int from, int target) const {
        std::vector<int> stack{from};
        std::vector<char> seen(nodes_.size());
        while (!stack.empty()) {
            const int id = stack.back();
            stack.pop_back();
            if (id == target) return true;
            if (std::exchange(seen[id], 1)) continue;
            for (const auto& edge : nodes_[id].edges) {
                if (edge.child >= 0) stack.push_back(edge.child);
                for (const auto& sample : edge.samples)
                    if (sample.child >= 0) stack.push_back(sample.child);
            }
        }
        return false;
    }

    std::vector<char> ancestors(int id) const {
        std::vector<char> seen(nodes_.size());
        std::vector<int> stack{id};
        while (!stack.empty()) {
            const int at = stack.back();
            stack.pop_back();
            if (std::exchange(seen[at], 1)) continue;
            stack.insert(stack.end(), nodes_[at].parents.begin(), nodes_[at].parents.end());
        }
        return seen;
    }

    std::vector<Step> frontier() const {
        std::vector<Step> steps;
        std::vector<char> visited(nodes_.size());
        collect(0, visited, steps);
        return steps;
    }

    void collect(int id, std::vector<char>& visited, std::vector<Step>& out) const {
        const auto& node = nodes_[id];
        if (visited[id] || node.depth >= s_.max_depth) return;
        visited[id] = 1;
        for (std::size_t i = 0; i < node.edges.size(); ++i) {
            const auto& edge = node.edges[i];
            if (edge.terminal) continue;
            if (edge.child < 0 && edge.samples.empty()) {
                out.push_back({id, i, std::max(node.world, 0), node.depth + 1, false});
            } else if (edge.child >= 0) {
                collect(edge.child, visited, out);
            } else {
                if (int(edge.samples.size()) < s_.max_worlds)
                    out.push_back({id, i, int(edge.samples.size()), node.depth + 1, true});
                for (const auto& sample : edge.samples)
                    if (sample.child >= 0) collect(sample.child, visited, out);
            }
        }
    }

    // Node estimates bottom-up; `known` supplies the ones that need no recomputation.
    template <class Known>
    const NodeEstimate& estimate(int id, std::vector<std::optional<NodeEstimate>>& memo, const Known& known,
                                 const Revision& revised) const {
        if (const auto* given = known(id)) return *given;
        if (memo[id]) return *memo[id];
        const auto& node = nodes_[id];
        const auto& m = s_.model;
        auto child = [&](int c) -> const NodeEstimate& { return estimate(c, memo, known, revised); };
        const auto count = node.edges.size();
        std::vector<double> anchors(count);
        std::vector<std::optional<Evidence>> evidence(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& edge = revised.node == id && revised.edge == i ? *revised.replacement : node.edges[i];
            anchors[i] = unresolved_prior(probability(node.value + m.prior_scale * edge.logit_gap));
            if (!edge.samples.empty()) {
                const double n = double(edge.samples.size());
                double initial = 0, backed = 0, inexact = 0;
                for (const auto& sample : edge.samples) {
                    initial += sample.value;
                    backed += sample.child >= 0 ? child(sample.child).value : sample.value;
                    inexact += !sample.exact;
                }
                evidence[i] = Evidence{initial / n, backed / n,
                                       m.world_sd * m.world_sd / n + m.nn_sd * m.nn_sd * inexact / (n * n)};
            } else if (edge.child >= 0) {
                evidence[i] = Evidence{nodes_[edge.child].value, child(edge.child).value, m.nn_sd * m.nn_sd};
            } else if (edge.outcome) {
                evidence[i] = Evidence{*edge.outcome, *edge.outcome, edge.exact ? 0. : m.nn_sd * m.nn_sd};
            }
        }
        // The shared state error, with each action's own error integrated out.
        const double action_variance = m.action_sd * m.action_sd;
        double precision = 1 / (m.shared_sd * m.shared_sd), weighted = 0;
        for (std::size_t i = 0; i < count; ++i)
            if (evidence[i]) {
                const double p = 1 / (action_variance + evidence[i]->variance);
                precision += p;
                weighted += (evidence[i]->initial - anchors[i]) * p;
            }
        const MeanVariance shared{weighted / precision, 1 / precision};
        NodeEstimate out{node.value, {}, {}};
        for (std::size_t i = 0; i < count; ++i) {
            const double prior = anchors[i] + shared.mean;
            if (!evidence[i]) {
                const double mean = unresolved_prior(prior);
                out.action_values.push_back(mean);
                out.latent.push_back({mean, action_variance + shared.variance});
                continue;
            }
            const double observed = action_variance / (action_variance + evidence[i]->variance);
            const double kept = 1 - observed;
            out.action_values.push_back(probability(kept * prior + observed * evidence[i]->continuation));
            out.latent.push_back({probability(kept * prior + observed * evidence[i]->initial),
                                  kept * action_variance + kept * kept * shared.variance});
        }
        if (count) out.value = *std::ranges::max_element(out.action_values);
        memo[id] = std::move(out);
        return *memo[id];
    }

    std::vector<NodeEstimate> estimates() const {
        std::vector<std::optional<NodeEstimate>> memo(nodes_.size());
        const auto none = [](int) -> const NodeEstimate* { return nullptr; };
        std::vector<NodeEstimate> out;
        for (int id = 0; id < int(nodes_.size()); ++id) out.push_back(estimate(id, memo, none, Revision{}));
        return out;
    }

    // Expected rise of the root's value from one observation at `step`, forecast from its latent value.
    double uplift(const std::vector<NodeEstimate>& base, const Step& step) const {
        const auto& m = s_.model;
        const auto latent = base[step.node].latent[step.edge];
        const double sd = std::sqrt(latent.variance + m.nn_sd * m.nn_sd + (step.sample ? m.world_sd * m.world_sd : 0.));
        const double center = latent.mean, now = base[0].value;
        const auto affected = ancestors(step.node);
        const auto known = [&](int id) { return affected[id] ? nullptr : &base[id]; };
        auto after = [&](double observed) {
            auto edge = nodes_[step.node].edges[step.edge];
            if (step.sample) edge.samples.push_back({step.world, observed, -1, false});
            else edge.outcome = observed, edge.exact = false;
            std::vector<std::optional<NodeEstimate>> memo(nodes_.size());
            return estimate(0, memo, known, Revision{step.node, step.edge, &edge}).value - now;
        };
        double total = 0;
        for (const auto& [z, weight] : normal_rule) {
            if (z == 0) {
                total += weight * after(center);
                continue;
            }
            const double down = std::min(center, z * sd), up = std::min(1 - center, z * sd);
            if (down == 0 || up == 0) {
                total += 2 * weight * after(center);
            } else {
                // Preserve the mean when a surprise reaches a probability boundary.
                total += 2 * weight * up / (down + up) * after(center - down);
                total += 2 * weight * down / (down + up) * after(center + up);
            }
        }
        return std::abs(total) <= 1e-15 ? 0. : total;
    }

    void finish(const std::vector<NodeEstimate>& base) {
        const auto& root = nodes_[0];
        const auto& values = base[0].action_values;
        const auto best = std::size_t(std::ranges::max_element(values) - values.begin());
        std::vector<double> z(root_logits_.begin(), root_logits_.end());
        for (std::size_t i = 0; i < root.edges.size(); ++i) {
            const auto prior = unresolved_prior(probability(root.value + s_.model.prior_scale * root.edges[i].logit_gap));
            z[root.edges[i].action] += (values[i] - prior) / s_.model.prior_scale;
        }
        const double top = *std::ranges::max_element(z);
        double sum = 0;
        for (auto& x : z) sum += (x = std::exp(x - top));
        std::vector<float> policy;
        for (const double x : z) policy.push_back(float(x / sum));
        const auto selected = s_.root_choice == RootChoice::sample
            ? std::discrete_distribution<std::size_t>(policy.begin(), policy.end())(random_)
            : root.edges[best].action;
        result_.emplace(Result{root_actions_[selected], root_actions_, std::move(policy),
                               float(base[0].value)});
    }

    const Settings s_;
    const int cap_;
    std::mt19937_64 random_;
    const sts::BattleContext observed_;
    const std::vector<Action> root_actions_;
    std::vector<float> root_logits_;
    std::vector<Node> nodes_;
    std::map<std::pair<std::uint64_t, int>, int> by_key_;  // (observation, world) -> node
    std::vector<std::uint64_t> world_seeds_;
    std::optional<Probe> probe_;
    std::optional<Query> query_;
    std::optional<Result> result_;
    int probes_ = 0;
};
}  // namespace

void Settings::validate() const {
    const auto& m = model;
    const bool scales = std::isfinite(m.shared_sd) && std::isfinite(m.nn_sd) && std::isfinite(m.world_sd) &&
                        std::isfinite(m.action_sd) && m.shared_sd > 0 && m.nn_sd > 0 && m.world_sd > 0 && m.action_sd > 0;
    if (!std::isfinite(price) || price < 0 || shortlist < 1 || !scales || !std::isfinite(m.prior_scale) ||
        m.prior_scale <= 0 || max_worlds < 1 || max_depth < 1)
        throw std::invalid_argument{"voi: nonnegative price, positive shortlist, prior scale, SDs, worlds and depth"};
}

SearchFactory factory(const Settings& settings) {
    settings.validate();
    return [settings](const sts::BattleContext& state, int simulations, std::mt19937_64& random) {
        if (simulations < 0) throw std::invalid_argument{"voi: negative probe cap"};
        return std::make_unique<Voi>(state, settings, simulations, random());
    };
}
}  // namespace stsrl::search::voi
