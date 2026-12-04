#include "agents/combat/nn/network.hpp"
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

struct Settings {
    nn::Encoding encoding;
    bool heuristic, sample_macro, route_prior, deck_tokens, record_strategy;
};

class Episode final : public infra::Episode {
public:
    Episode(const Json& job, std::size_t index, const Settings& settings, std::mutex& output)
        : index_{index}, settings_{settings}, output_{output}, randomized_{job.contains("position")},
          run_{randomized_ ? run::Run(job.at("position")) : run::Run(job.at("seed").get<std::uint64_t>())},
          random_{settings.sample_macro ? job.at("policy_seed").get<std::uint64_t>() : 0},
          start_floor_{run_.state().floorNum}, start_act_{run_.state().act} {
        if (run_.ended()) throw std::invalid_argument("run started terminal");
    }

    std::span<const infra::Tokens> advance() override {
        for (;;) {
            while (run_.take_combat_end()) ++fights_;
            if (run_.ended()) return {};
            if (run_.combat()) {
                request_ = run_.combat_tokens(settings_.encoding);
                return {&request_, 1};
            }
            auto options = run_.options(settings_.route_prior, settings_.deck_tokens);
            if (!settings_.heuristic) {
                request_ = macro_tokens(options);
                observation_ = std::move(options);
                return {&request_, 1};
            }
            run_.step(options.preferred);
        }
    }

    void evaluated(std::span<const infra::Prediction> answers) override {
        if (answers.size() != 1 || answers.front().logits.size() != std::size_t(request_.actions))
            throw std::runtime_error("expected one prediction in legal action order");
        const auto& prediction = answers.front();
        const auto choice = settings_.sample_macro && !run_.combat()
            ? search::RootChoice::sample : search::RootChoice::argmax;
        auto [action, probabilities] = search::choose_policy(prediction.logits, choice, random_);
        if (!run_.combat() && settings_.record_strategy) {
            strategy_.push_back({{"state", std::move(observation_.state)},
                                 {"actions", std::move(observation_.actions)},
                                 {"deck", std::move(observation_.deck)},
                                 {"preferred", observation_.preferred}, {"action", action},
                                 {"log_prob", std::log(probabilities[action])}, {"value", prediction.value},
                                 {"floor", run_.state().floorNum}, {"cleared_act", run_.cleared_act()}});
        }
        run_.step(action);
    }

    void finish() override {
        const auto& state = run_.state();
        Json result{{"index", index_}, {"seed", state.seed}, {"start_floor", start_floor_},
                    {"floor", state.floorNum}, {"start_act", start_act_}, {"act", state.act},
                    {"cleared_act", run_.cleared_act()}, {"hp", state.curHp}, {"heart_win", run_.won()},
                    {"capped", run_.capped()}, {"fights", fights_}, {"randomized", randomized_}};
        if (settings_.record_strategy) {
            result["strategy"] = std::move(strategy_);
            result["prefix"] = run_.prefix();
        }
        const auto line = result.dump();
        std::lock_guard guard{output_};
        std::cout << line << '\n';
    }

    std::string label() const override { return std::to_string(index_); }

private:
    std::size_t index_;
    const Settings& settings_;
    std::mutex& output_;
    bool randomized_;
    run::Run run_;
    std::mt19937_64 random_;
    int start_floor_, start_act_, fights_ = 0;
    infra::Tokens request_;
    run::Options observation_;
    Json strategy_ = Json::array();
};
}

int main(int argc, char** argv) try {
    CLI::App app{"Batched full-run collector with a fixed combat policy. Reads and writes JSON lines.", "run_play"};
    std::filesystem::path combat, macro, telemetry_path;
    bool cpu = false, heuristic = false, sample_macro = false, route_prior = false;
    bool deck_tokens = false, record_strategy = false;
    int parallel = 128, actors = 8;
    app.add_option("--combat", combat)->required();
    app.add_option("--macro", macro);
    app.add_option("--telemetry", telemetry_path)->required();
    app.add_option("--parallel", parallel)->check(CLI::PositiveNumber);
    app.add_option("--actors", actors)->check(CLI::PositiveNumber);
    app.add_flag("--cpu", cpu);
    app.add_flag("--heuristic", heuristic);
    app.add_flag("--sample-macro", sample_macro);
    app.add_flag("--route-prior", route_prior);
    app.add_flag("--deck-tokens", deck_tokens);
    app.add_flag("--record-strategy", record_strategy);
    CLI11_PARSE(app, argc, argv);
    if (heuristic == !macro.empty()) throw std::invalid_argument("choose exactly one of --macro and --heuristic");
    if (heuristic && (sample_macro || deck_tokens))
        throw std::invalid_argument("--sample-macro and --deck-tokens require --macro");

    std::vector<Json> jobs;
    for (std::string line; std::getline(std::cin, line);)
        if (!line.empty()) jobs.push_back(Json::parse(line));
    const auto mode = cpu ? nn::Backends::cpu : nn::Backends::all;
    auto combat_net = nn::load_network(combat, mode);
    std::vector<infra::Backend*> backends;
    for (auto& backend : combat_net.backends) backends.push_back(backend.get());
    auto macro_net = heuristic ? std::vector<std::unique_ptr<infra::Backend>>{} : nn::load_backends(macro, macro_width, mode);
    std::vector<std::unique_ptr<MacroBackend>> macro_backends;
    for (auto& backend : macro_net) {
        macro_backends.push_back(std::make_unique<MacroBackend>(*backend));
        backends.push_back(macro_backends.back().get());
    }

    const Settings settings{combat_net.encoding, heuristic, sample_macro, route_prior, deck_tokens, record_strategy};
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
