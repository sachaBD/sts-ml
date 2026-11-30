// Forced-action continuation grades, with all inference dispatched through the actor pool.
#include "agents/combat/nn/network.hpp"
#include "agents/combat/player/decision.hpp"
#include "agents/combat/search/gumbel/gumbel.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/state_codec.hpp"
#include "infra/workers/actors.hpp"
#include <CLI/CLI.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>

namespace {
using namespace stsrl;
using Json = nlohmann::json;
struct Job {
    Json row;
    std::string state;
};

class GradeEpisode final : public infra::Episode {
public:
    GradeEpisode(const Job& job, const nn::NetworkEvaluator& evaluator, std::mutex& output, int particles)
        : row_(job.row), root_{combat::unpack(job.state)}, actions_{combat::legal_actions(root_)},
          evaluator_{evaluator}, output_{output}, particles_{particles}, seed_{row_.at("seed").get<std::uint64_t>()},
          simulations_{row_.at("simulations").get<int>()} {
        if (actions_.size() < 2 || simulations_ < 1) throw std::invalid_argument{"invalid grade job"};
        tokens_.push_back(evaluator_.request({root_, actions_}));
    }

    std::span<const infra::Tokens> advance() override {
        if (!tokens_.empty()) return tokens_;
        while (action_ < order_.size()) {
            if (decision_) {
                if (const auto requests = decision_->pending(); !requests.empty()) return requests;
                const auto result = decision_->result();
                requests_ += decision_->sent();
                world_grades_.push_back(result.value);
                decision_.reset();
                if (world_grades_.size() == 2) finish_world();
                continue;
            }
            if (!child_) start_world();
            if (terminal_) {
                const double value = child_->outcome == sts::Outcome::PLAYER_VICTORY;
                immediate_ = value;
                world_grades_ = {value, value};
                finish_world();
                continue;
            }
            const auto settings = search::Gumbel::Settings{
                .simulations = simulations_, .particles = particles_, .world_draw = world_grades_.size() + 1};
            decision_.emplace(std::make_unique<search::Gumbel>(*child_, settings, seed_()), evaluator_);
        }
        return {};
    }

    void evaluated(std::span<const infra::Prediction> predictions) override {
        if (decision_) {
            if (world_grades_.empty() && !immediate_) immediate_ = predictions.front().value;
            decision_->evaluated(predictions);
            return;
        }
        const auto& root = predictions.front();
        if (root.logits.size() != actions_.size()) throw std::logic_error{"root logit count mismatch"};
        row_["value"] = root.value;
        logits_ = root.logits;
        order_.resize(logits_.size());
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        std::stable_sort(order_.begin(), order_.end(), [&](auto a, auto b) { return logits_[a] > logits_[b]; });
        order_.resize(std::min<std::size_t>(4, order_.size()));
        tokens_.clear();
    }

    void finish() override {
        row_["actions"] = std::move(grades_);
        row_["network_requests"] = requests_;
        std::lock_guard lock{output_};
        std::cout << row_.dump() << std::endl;
        if (!std::cout) throw std::runtime_error{"failed to write a grade"};
    }

    std::string label() const override { return row_.at("fight_id").get<std::string>(); }

private:
    void start_world() {
        // Separate streams keep forced worlds identical when we change continuation budgets.
        const auto stream = row_.at("seed").get<std::uint64_t>() + 4 * action_ + world_;
        player::Fight fight{combat::particles(root_, 1, stream).front(), stream};
        const auto key = combat::action_key(root_, actions_.at(order_.at(action_)));
        const auto moves = combat::legal_actions(fight.state());
        const auto move = std::ranges::find_if(moves, [&](auto a) { return combat::action_key(fight.state(), a) == key; });
        if (move == moves.end()) throw std::runtime_error{"forced action missing in particle"};
        fight.play(*move);
        child_ = fight.state();
        chance_ = fight.after_chance();
        terminal_ = fight.over();
    }

    void finish_world() {
        worlds_.push_back({{"world", world_}, {"terminal", terminal_}, {"nn", immediate_.value()},
                           {"continuation", world_grades_}});
        child_.reset();
        immediate_.reset();
        world_grades_.clear();
        if (++world_ < 4 && chance_) return;
        const auto index = order_.at(action_++);
        grades_.push_back({{"action", actions_[index].bits}, {"gap", logits_[index] - logits_[order_.front()]},
                           {"worlds", std::move(worlds_)}});
        worlds_ = Json::array();
        world_ = 0;
    }

    Json row_;
    sts::BattleContext root_;
    std::vector<search::Action> actions_;
    const nn::NetworkEvaluator& evaluator_;
    std::mutex& output_;
    int particles_;
    std::mt19937_64 seed_;
    int simulations_;
    std::vector<infra::Tokens> tokens_;
    std::vector<float> logits_;
    std::vector<std::size_t> order_;
    std::size_t action_ = 0, world_ = 0, requests_ = 1;
    std::optional<sts::BattleContext> child_;
    bool chance_ = false, terminal_ = false;
    std::optional<double> immediate_;
    std::vector<double> world_grades_;
    std::optional<player::Decision> decision_;
    Json worlds_ = Json::array(), grades_ = Json::array();
};
}  // namespace

int main(int argc, char** argv) try {
    CLI::App app{"Grade sampled replay states with batched forced-action continuation search"};
    std::filesystem::path model, states;
    infra::ActorConfig config;
    config.actors = 4;
    config.slots = 48;
    int particles = 8;
    app.add_option("MODEL_DIR", model)->required();
    app.add_option("STATES", states)->required();
    app.add_option("--actors", config.actors)->check(CLI::PositiveNumber);
    app.add_option("--slots", config.slots)->check(CLI::PositiveNumber);
    app.add_option("--particles", particles)->check(CLI::PositiveNumber);
    CLI11_PARSE(app, argc, argv);
    std::ifstream packed{states, std::ios::binary};
    if (!packed) throw std::runtime_error{"cannot open sampled states"};
    std::vector<Job> jobs;
    for (std::string line; std::getline(std::cin, line);) {
        auto row = Json::parse(line);
        if (row.at("codec") != combat::state_codec_version)
            throw std::runtime_error{"replay codec does not match this simulator build"};
        std::string state(row.at("bytes").get<std::size_t>(), '\0');
        packed.seekg(row.at("offset").get<std::streamoff>());
        if (!packed.read(state.data(), std::streamsize(state.size()))) throw std::runtime_error{"short replay state"};
        jobs.push_back({std::move(row), std::move(state)});
    }
    if (jobs.empty()) throw std::runtime_error{"no replay states to grade"};
    const auto network = nn::load_network(model, nn::Backends::all);
    const nn::NetworkEvaluator evaluator{network.encoding};
    std::vector<infra::Backend*> backends;
    for (const auto& backend : network.backends) backends.push_back(backend.get());
    std::atomic<std::size_t> next{0};
    std::mutex output;
    config.on_counters = [next_report = std::chrono::steady_clock::now()](const infra::Counters& counters) mutable {
        const auto now = std::chrono::steady_clock::now();
        if (now < next_report) return;
        next_report = now + std::chrono::seconds(15);
        std::cerr << "Inference requests:";
        for (const auto& queue : counters.queues)
            std::cerr << ' ' << queue.backend << '=' << queue.requests;
        std::cerr << '\n';
    };
    infra::run_actors(config, [&]() -> std::unique_ptr<infra::Episode> {
        const auto i = next++;
        return i < jobs.size() ? std::make_unique<GradeEpisode>(jobs[i], evaluator, output, particles) : nullptr;
    }, backends);
} catch (const std::exception& e) {
    std::cerr << "voi_replay_grade: " << e.what() << '\n';
    return 1;
}
