#include "agents/combat/nn/network.hpp"
#include "agents/overworld/gumbel.hpp"
#include "agents/combat/search/sift_sieve/sift_sieve.hpp"
#include "environments/run/run.hpp"
#include "infra/workers/actors.hpp"
#include "infra/workers/telemetry.hpp"
#include <CLI/CLI.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <mutex>
#include <stdexcept>

namespace {
using namespace stsrl;
using Json = nlohmann::json;
constexpr int macro_width = 65;

infra::Tokens macro_tokens(const run::Options& options) {
    const int state_count = (options.state.size() + macro_width - 2) / (macro_width - 1);
    const int deck_count = static_cast<int>(options.deck.size());
    const int actions = static_cast<int>(options.actions.size());
    const int count = state_count + deck_count + actions;
    infra::Tokens tokens{std::vector<float>(count * macro_width), count, actions};
    for (std::size_t i = 0; i < options.state.size(); ++i)
        tokens.data[i / (macro_width - 1) * macro_width + i % (macro_width - 1) + 1] = options.state[i];
    for (int i = 0; i < state_count; ++i) tokens.data[i * macro_width] = 1;
    for (int i = 0; i < deck_count; ++i) {
        auto* row = tokens.data.data() + (state_count + i) * macro_width;
        row[0] = 3;
        std::ranges::copy(options.deck[i], row + 1);
    }
    for (int i = 0; i < actions; ++i) {
        auto* row = tokens.data.data() + (state_count + deck_count + i) * macro_width;
        row[0] = 2;
        std::ranges::copy(options.actions[i], row + 1);
        row[7] = i == options.preferred;
    }
    return tokens;
}

class MacroBackend final : public infra::Backend {
public:
    explicit MacroBackend(infra::Backend& inner) : inner_{inner} {}
    std::string name() const override { return "macro/" + inner_.name(); }
    int width() const override { return inner_.width(); }
    int max_batch() const override { return inner_.max_batch(); }
    int lanes() const override { return inner_.lanes(); }
    // The strategic critic predicts a scalar return, which can be outside the probability range.
    bool valid_value(float value) const override { return std::isfinite(value); }
    bool accepts(const infra::Tokens& tokens) const override { return inner_.accepts(tokens); }
    void prepare(const infra::Tokens& tokens, std::vector<std::uint16_t>& packed) const override {
        inner_.prepare(tokens, packed);
    }
    std::vector<infra::Prediction> evaluate(std::span<const infra::Input> inputs) override {
        return inner_.evaluate(inputs);
    }

private:
    infra::Backend& inner_;
};

struct Objective {
    bool act3_goal = false;
    double progress = .00025;
    double success_weight = -1.;
    std::vector<double> clear{0., 1. / 900, 30. / 900, 1.};

    bool uses_outcome() const { return success_weight >= 0.; }

    bool terminal(const run::Run& run) const { return run.ended() || (act3_goal && run.cleared_act() == 3); }
    double score(const run::Run& run) const {
        return clear.at(run.cleared_act()) + progress * std::min(56, run.state().floorNum) / 56;
    }
    double terminal_utility(const run::Run& run) const {
        const auto clear_floor = run.act3_clear_floor();
        const bool success = act3_goal ? clear_floor.has_value() : run.won();
        const int horizon = act3_goal ? 51 : 56;
        const int floor = act3_goal && clear_floor ? *clear_floor : run.state().floorNum;
        const auto& ends = run.floor_ends();
        const auto boundary = std::ranges::find(ends, floor, &run::FloorEnd::floor);
        const double hp = boundary == ends.end() ? 0. : std::min(boundary->hp, 100) / 100.;
        const double progress_and_hp = (std::min(floor, horizon) / double(horizon) + .1 * hp) / 1.1;
        return (1 - success_weight) * progress_and_hp + success_weight * success;
    }
};

struct Settings {
    nn::Encoding encoding;
    bool heuristic, sample_macro, route_prior, deck_tokens, record_strategy;
    int budget, fast_budget, candidates;
    double full_share, noise, value_scale, discount;
    Objective objective;
};

class Episode final : public infra::Episode {
public:
    Episode(const Json& job, std::size_t index, const Settings& settings, std::mutex& output)
        : index_{index}, settings_{settings}, output_{output}, randomized_{job.contains("position")},
          run_{randomized_ ? run::Run(job.at("position")) : run::Run(job.at("seed").get<std::uint64_t>())},
          random_{settings.sample_macro ? job.at("policy_seed").get<std::uint64_t>() : 0},
          search_random_{settings.budget ? job.at("search_seed").get<std::uint64_t>() : 0},
          start_floor_{run_.state().floorNum}, start_act_{run_.state().act} {
        if (run_.ended()) throw std::invalid_argument("run started terminal");
    }

    std::span<const infra::Tokens> advance() override {
        for (;;) {
            if (search_) {
                if (search_->done()) {
                    const auto action = search_->selected();
                    const auto policy = search_->policy();
                    apply(action, policy, root_value_);
                    search_.reset();
                    continue;
                }
                if (!simulation_) {
                    simulated_action_ = search_->next();
                    std::mt19937_64 world{search_->world(simulated_action_)};
                    simulation_.emplace(run_.sample_continuation(world));
                    simulation_->step_macro(run_.macro_action(simulated_action_));
                }
                while (simulation_->take_combat_end()) {}
                if (settings_.objective.terminal(*simulation_)) {
                    backup(settings_.objective.uses_outcome() ? settings_.objective.terminal_utility(*simulation_) : 0.);
                    continue;
                }
                if (simulation_->combat()) return combat_request(*simulation_, Request::simulation_combat);
                return macro_request(simulation_->options(settings_.route_prior, settings_.deck_tokens), Request::leaf);
            }
            while (run_.take_combat_end()) ++fights_;
            const bool terminal = settings_.objective.terminal(run_);
            if (!terminal && run_.combat()) return combat_request(run_, Request::real_combat);
            if (has_macro_step_) {
                const double reward = settings_.objective.score(run_) - root_score_;
                step_rewards_.push_back(reward);
                if (record_last_reward_) {
                    strategy_.back()["reward"] = reward;
                    record_last_reward_ = false;
                }
                has_macro_step_ = false;
            }
            if (terminal) return {};
            auto options = run_.options(settings_.route_prior, settings_.deck_tokens);
            if (!settings_.heuristic) {
                observation_ = std::move(options);
                root_score_ = settings_.objective.score(run_);
                return macro_request(observation_, Request::root);
            }
            run_.step(options.preferred);
        }
    }

    void evaluated(std::span<const infra::Prediction> answers) override {
        if (answers.size() != 1 || answers.front().logits.size() != std::size_t(request_.actions))
            throw std::runtime_error("expected one prediction in legal action order");
        const auto& prediction = answers.front();
        switch (kind_) {
        case Request::real_combat:
        case Request::simulation_combat: {
            auto& run = kind_ == Request::real_combat ? run_ : *simulation_;
            run.step(search::choose_policy(prediction.logits, search::RootChoice::argmax, random_).index);
            break;
        }
        case Request::root:
            if (settings_.budget) {
                full_search_ = settings_.full_share >= 1.
                    || std::bernoulli_distribution{settings_.full_share}(search_random_);
                ++searches_;
                full_searches_ += full_search_;
                root_value_ = prediction.value;
                search_.emplace(prediction.logits, prediction.value,
                                full_search_ ? settings_.budget : settings_.fast_budget, settings_.candidates,
                                settings_.value_scale, full_search_ ? settings_.noise : 0., search_random_);
            } else {
                const auto choice = settings_.sample_macro ? search::RootChoice::sample : search::RootChoice::argmax;
                auto [action, probabilities] = search::choose_policy(prediction.logits, choice, random_);
                apply(action, probabilities, prediction.value);
            }
            break;
        case Request::leaf:
            backup(prediction.value);
            break;
        }
    }

    void finish() override {
        const auto& state = run_.state();
        const char* outcome = run_.capped() ? "capped" : run_.died() ? "death"
            : run_.won() ? "heart_win" : "act3_clear";
        Json result{{"index", index_}, {"seed", state.seed}, {"start_floor", start_floor_},
                    {"floor", state.floorNum}, {"start_act", start_act_}, {"act", state.act},
                    {"cleared_act", run_.cleared_act()}, {"hp", state.curHp}, {"heart_win", run_.won()},
                    {"macro_inferences", macro_inferences_}, {"combat_inferences", combat_inferences_},
                    {"search_macro_inferences", search_macro_inferences_},
                    {"search_combat_inferences", search_combat_inferences_}, {"searches", searches_},
                    {"full_searches", full_searches_}, {"discount", settings_.discount},
                    {"capped", run_.capped()}, {"fights", fights_}, {"randomized", randomized_}};
        result["outcome"] = outcome;
        if (settings_.record_strategy) {
            Json floor_ends = Json::array();
            for (const auto& [floor, hp] : run_.floor_ends())
                floor_ends.push_back({{"floor", floor}, {"hp", hp}});
            const auto clear_floor = run_.act3_clear_floor();
            result["act3_clear_floor"] = clear_floor ? Json(*clear_floor) : Json(nullptr);
            result["floor_ends"] = std::move(floor_ends);
            // Discount over every real macro step so full-search targets still predict the run return.
            std::vector<double> returns(step_rewards_.size());
            double value = 0.;
            for (std::size_t i = step_rewards_.size(); i-- > 0;)
                returns[i] = value = step_rewards_[i] + settings_.discount * value;
            for (std::size_t i = 0; i < strategy_.size(); ++i)
                strategy_[i]["return"] = returns[recorded_steps_[i]];
            result["strategy"] = std::move(strategy_);
            result["prefix"] = run_.prefix();
        }
        const auto line = result.dump();
        std::lock_guard guard{output_};
        std::cout << line << '\n';
    }

    std::string label() const override { return std::to_string(index_); }

private:
    enum class Request { real_combat, simulation_combat, root, leaf };

    std::span<const infra::Tokens> combat_request(const run::Run& run, Request kind) {
        kind_ = kind;
        ++combat_inferences_;
        if (kind == Request::simulation_combat) ++search_combat_inferences_;
        request_ = run.combat_tokens(settings_.encoding);
        return {&request_, 1};
    }

    std::span<const infra::Tokens> macro_request(const run::Options& options, Request kind) {
        kind_ = kind;
        ++macro_inferences_;
        if (kind == Request::leaf) ++search_macro_inferences_;
        request_ = macro_tokens(options);
        return {&request_, 1};
    }

    void backup(double value) {
        if (!settings_.objective.uses_outcome())
            value = settings_.objective.score(*simulation_) - root_score_ + settings_.discount * value;
        search_->observe(simulated_action_, value);
        simulation_.reset();
    }

    template<class Policy>
    void apply(std::size_t action, const Policy& policy, double value) {
        if (settings_.record_strategy) {
            has_macro_step_ = true;
            if (!search_ || full_search_) {
                Json row{{"step", step_rewards_.size()},
                         {"state", std::move(observation_.state)}, {"actions", std::move(observation_.actions)},
                         {"deck", std::move(observation_.deck)}, {"preferred", observation_.preferred},
                         {"action", action}, {"value", value},
                         {"floor", run_.state().floorNum}, {"cleared_act", run_.cleared_act()}};
                if (search_) row["search_policy"] = policy;
                else row["log_prob"] = std::log(policy[action]);
                recorded_steps_.push_back(step_rewards_.size());
                strategy_.push_back(std::move(row));
                record_last_reward_ = true;
            }
        }
        run_.step_macro(run_.macro_action(action));
    }

    std::size_t index_;
    const Settings& settings_;
    std::mutex& output_;
    bool randomized_;
    run::Run run_;
    std::mt19937_64 random_, search_random_;
    Request kind_;
    std::optional<overworld::GumbelRoot> search_;
    std::optional<run::Run> simulation_;
    std::size_t simulated_action_ = 0;
    double root_score_ = 0, root_value_ = 0;
    bool full_search_ = false, has_macro_step_ = false, record_last_reward_ = false;
    int macro_inferences_ = 0, combat_inferences_ = 0;
    int search_macro_inferences_ = 0, search_combat_inferences_ = 0;
    int searches_ = 0, full_searches_ = 0;
    int start_floor_, start_act_, fights_ = 0;
    infra::Tokens request_;
    run::Options observation_;
    std::vector<double> step_rewards_;
    std::vector<std::size_t> recorded_steps_;
    Json strategy_ = Json::array();
};
}

int main(int argc, char** argv) try {
    CLI::App app{"Batched full-run collector with a fixed combat policy. Reads and writes JSON lines.", "run_play"};
    std::filesystem::path combat, macro, telemetry_path;
    bool cpu = false, heuristic = false, sample_macro = false, route_prior = false;
    bool deck_tokens = false, record_strategy = false;
    int parallel = 128, actors = 8, budget = 0, fast_budget = 0, candidates = 8;
    double full_share = 1., noise = 0, value_scale = 1, discount = .99;
    Objective objective;
    app.add_option("--combat", combat)->required();
    app.add_option("--macro", macro);
    app.add_option("--telemetry", telemetry_path)->required();
    app.add_option("--parallel", parallel)->check(CLI::PositiveNumber);
    app.add_option("--actors", actors)->check(CLI::PositiveNumber);
    auto* cpu_flag = app.add_flag("--cpu", cpu);
    bool cuda = false;
    app.add_flag("--cuda", cuda, "dynamic FP16 exports on ONNX Runtime CUDA sessions")->excludes(cpu_flag);
    app.add_flag("--heuristic", heuristic);
    app.add_flag("--sample-macro", sample_macro);
    app.add_flag("--route-prior", route_prior);
    app.add_flag("--deck-tokens", deck_tokens);
    app.add_flag("--record-strategy", record_strategy);
    app.add_option("--search-budget", budget)->check(CLI::NonNegativeNumber);
    auto* fast_budget_opt = app.add_option("--search-fast-budget", fast_budget)->check(CLI::NonNegativeNumber);
    auto* full_share_opt = app.add_option("--search-full-share", full_share)->check(CLI::Range(0., 1.));
    app.add_option("--search-candidates", candidates)->check(CLI::PositiveNumber);
    app.add_option("--search-noise", noise)->check(CLI::NonNegativeNumber);
    app.add_option("--search-value-scale", value_scale)->check(CLI::PositiveNumber);
    app.add_option("--discount", discount)->check(CLI::Range(0., 1.));
    app.add_option("--progress-reward", objective.progress)->check(CLI::NonNegativeNumber);
    app.add_option("--outcome-success-weight", objective.success_weight)->check(CLI::Range(0., 1.));
    bool flat = false;
    app.add_flag("--flat-act-clear-reward", flat);
    app.add_flag("--act3-goal", objective.act3_goal);
    CLI11_PARSE(app, argc, argv);
    if (heuristic == !macro.empty()) throw std::invalid_argument("choose exactly one of --macro and --heuristic");
    if (heuristic && (sample_macro || deck_tokens))
        throw std::invalid_argument("--sample-macro and --deck-tokens require --macro");

    if (budget && (heuristic || sample_macro))
        throw std::invalid_argument("search requires --macro and replaces --sample-macro");
    if (objective.uses_outcome() && !budget)
        throw std::invalid_argument("--outcome-success-weight requires --search-budget");
    if (noise && !budget) throw std::invalid_argument("--search-noise requires --search-budget");
    const bool has_fast = fast_budget_opt->count() > 0, has_share = full_share_opt->count() > 0;
    if (has_fast != has_share)
        throw std::invalid_argument("--search-fast-budget and --search-full-share must be set together");
    if (has_fast && !budget)
        throw std::invalid_argument("--search-fast-budget and --search-full-share require --search-budget");
    if (!has_fast) fast_budget = budget;
    if (fast_budget > budget) throw std::invalid_argument("--search-fast-budget cannot exceed --search-budget");
    if (flat) objective.clear = {0., .1, .3, 1.};
    std::vector<Json> jobs;
    for (std::string line; std::getline(std::cin, line);)
        if (!line.empty()) {
            auto job = Json::parse(line);
            if (budget && job.contains("position"))
                throw std::invalid_argument("macro search needs fresh Neow starts with observed history");
            jobs.push_back(std::move(job));
        }
    const auto mode = cpu ? nn::Backends::cpu : cuda ? nn::Backends::cuda : nn::Backends::all;
    // The combat and macro CUDA sessions split the device evenly.
    const std::size_t share = cuda ? infra::cuda_arena_budget() / (heuristic ? 1 : 2) : 0;
    auto combat_net = nn::load_network(combat, mode, share);
    std::vector<infra::Backend*> backends;
    for (auto& backend : combat_net.backends) backends.push_back(backend.get());
    auto macro_net = heuristic ? std::vector<std::unique_ptr<infra::Backend>>{}
                               : nn::load_backends(macro, macro_width, mode, share);
    std::vector<std::unique_ptr<MacroBackend>> macro_backends;
    for (auto& backend : macro_net) {
        macro_backends.push_back(std::make_unique<MacroBackend>(*backend));
        backends.push_back(macro_backends.back().get());
    }

    const Settings settings{combat_net.encoding, heuristic, sample_macro, route_prior, deck_tokens, record_strategy,
                            budget, fast_budget, candidates, full_share, noise, value_scale, discount, objective};
    std::mutex output;
    std::atomic_size_t next = 0;
    infra::ActorConfig workers;
    workers.actors = std::min(actors, parallel);
    workers.slots = parallel / workers.actors;
    infra::TelemetryFile telemetry(telemetry_path);
    workers.on_counters = [&](const infra::Counters& counters) { telemetry.write(counters); };
    infra::run_actors(workers, [&]() -> std::unique_ptr<infra::Episode> {
        const auto index = next++;
        return index < jobs.size() ? std::make_unique<Episode>(jobs[index], index, settings, output) : nullptr;
    }, backends);
    if (!std::cout) throw std::runtime_error("failed to write full-run trajectories");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "run_play: " << error.what() << '\n';
    return 1;
}
