#include "apps/voi_combat/session.hpp"
#include "agents/combat/player/decision.hpp"
#include "environments/combat/fight_start.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/view.hpp"
#include "constants/MonsterEncounters.h"
#include <algorithm>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stsrl::voi_combat {
namespace {
using Json = nlohmann::json;

std::string card_name(const sts::CardInstance& card) {
    return std::string(card.getName()) + (card.getUpgradeCount() ? "+" : "");
}

std::string describe(combat::Action action, const sts::BattleContext& state) {
    using enum sts::search::ActionType;
    switch (action.getActionType()) {
    case CARD: {
        const auto& card = state.cards.hand[action.getSourceIdx()];
        auto label = card_name(card);
        const auto& monsters = state.monsters;
        if (card.requiresTarget() &&
            std::count_if(monsters.arr.begin(), monsters.arr.begin() + monsters.monsterCount,
                          [](const auto& monster) { return monster.isTargetable(); }) > 1) {
            label += " → " + std::string(monsters.arr[action.getTargetIdx()].getName()) +
                     " #" + std::to_string(action.getTargetIdx()+1);
        }
        return label;
    }
    case POTION: {
        const auto potion = state.potions[action.getSourceIdx()];
        return (action.getTargetIdx() > 5 ? "Discard " : "Drink ") + std::string(sts::getPotionName(potion));
    }
    case END_TURN: return "End turn";
    case SINGLE_CARD_SELECT: {
        const auto task = state.cardSelectInfo.cardSelectTask;
        const auto i = action.getSelectIdx();
        const auto cards = combat::cards_in(state, combat::selection_pile(state));
        if (std::size_t(i) < cards.size()) return "Select " + card_name(cards[i]);
        if (task == sts::CardSelectTask::DISCOVERY || task == sts::CardSelectTask::CODEX) {
            if (std::size_t(i) < state.cardSelectInfo.cards.size())
                return "Select " + std::string(sts::getCardName(state.cardSelectInfo.cards[i]));
            return "Skip";
        }
        break;
    }
    case MULTI_CARD_SELECT: {
        const auto cards = combat::cards_in(state, combat::selection_pile(state));
        const auto indices = action.getSelectedIdxs();
        if (!std::ranges::all_of(indices, [&](int i) { return std::size_t(i) < cards.size(); })) break;
        std::string label;
        for (int i : indices) {
            if (label.empty()) label = "Select ";
            else label += ", ";
            label += card_name(cards[i]);
        }
        if (!label.empty()) return label;
        if (action.getSelectedIdxs().empty()) return "Select none";
        break;
    }
    default: break;
    }
    std::ostringstream text;
    action.printDesc(text, state);
    return text.str();
}

struct SimNode {
    sts::BattleContext state;
    int world = -1;
    int elapsed = 0;
};

}  // namespace

struct Session::Impl {
    Impl(const Json& start, nn::Encoding encoding, Predict predict, bool trace)
        : seed{start.at("seed").get<std::uint64_t>()},
          encounter{start.at("encounter").get<std::size_t>()},
          fight{combat::start_battle(start), seed}, encoding{encoding},
          predict{std::move(predict)}, trace{trace} {}

    infra::Prediction eval(const sts::BattleContext& s, const std::vector<combat::Action>& actions) {
        auto tokens = nn::encode(s, actions, encoding);
        if (const auto* previous = cache.find(tokens)) return *previous;
        auto [p, gpu] = predict(tokens);
        gpu_requests += gpu;
        cache.add(tokens, p);
        ++requests;
        return p;
    }

    Json root() {
        if (fight.over()) {
            Json result{{"win", fight.state().outcome == sts::Outcome::PLAYER_VICTORY}, {"requests", requests},
                        {"gpu_requests", gpu_requests}, {"capped", fight.state().outcome == sts::Outcome::UNDECIDED}};
            if (trace) result["name"] = sts::monsterEncounterStrings[encounter];
            return result;
        }
        const auto& s = fight.state();
        actions = combat::legal_actions(s);
        const int before_root = requests;
        const auto p = eval(s, actions);
        Json result{{"logits", p.logits}, {"value", p.value}, {"step", fight.steps()},
                    {"turn", s.turn}, {"key", std::to_string(combat::observation_key(s))}};
        if (!p.thinking.empty()) result["thinking"] = p.thinking;
        if (trace) {
            result["requests"] = requests - before_root;
            auto shown = combat::view(s);
            result["combat"] = {{"player", std::move(shown["player"])},
                                {"monsters", std::move(shown["monsters"])},
                                {"hand", std::move(shown["hand"])}};
            result["actions"] = Json::array();
            for (auto action : actions) result["actions"].push_back(describe(action, s));
        }
        std::seed_seq probe_seed{std::uint32_t(seed), std::uint32_t(seed >> 32), std::uint32_t(fight.steps()), 1u};
        random.seed(probe_seed);
        world_seeds.clear();
        nodes.clear();
        nodes.push_back({s, -1, fight.steps()});
        return result;
    }

    Json grade(const Json& request) {
        const auto& node = nodes.at(request.at("slot").get<std::size_t>());
        const int count = request.at("rollouts").get<int>();
        if (count < 1) throw std::invalid_argument{"rollouts must be positive"};
        std::mt19937_64 seeds{request.at("seed").get<std::uint64_t>()};
        int wins = 0;
        for (int i = 0; i < count; ++i) {
            player::Fight continuation{combat::particles(node.state, 1, seeds()).front(), 0};
            while (!continuation.over() && node.elapsed + continuation.steps() < player::Fight::max_steps) {
                const auto moves = combat::legal_actions(continuation.state());
                const auto prediction = eval(continuation.state(), moves);
                const auto best = std::ranges::max_element(prediction.logits) - prediction.logits.begin();
                continuation.play(moves.at(best));
            }
            wins += continuation.state().outcome == sts::Outcome::PLAYER_VICTORY &&
                    node.elapsed + continuation.steps() <= player::Fight::max_steps;
        }
        return {{"wins", wins}, {"rollouts", count}};
    }

    Json run(const Json& c) {
        if (fight.over() || nodes.empty()) throw std::logic_error{"no active decision"};
        if (c.contains("play")) {
            fight.play(actions.at(c.at("play").get<std::size_t>()));
            return root();
        }
        if (c.contains("grade")) return grade(c.at("grade"));
        const auto& req = c.at("step");
        const auto node_idx = req.at("node").get<std::size_t>();
        const auto act_idx = req.at("action").get<std::size_t>();
        const int w_id = req.at("world").get<int>();
        const auto& cur = nodes.at(node_idx);
        if (w_id < 0 || (cur.world >= 0 && cur.world != w_id))
            throw std::invalid_argument{"invalid probe world for node"};
        while (int(world_seeds.size()) <= w_id) world_seeds.push_back(random());
        const auto cur_actions = combat::legal_actions(cur.state);
        const auto key = combat::action_key(cur.state, cur_actions.at(act_idx));
        const auto base = cur.world >= 0
            ? cur.state
            : combat::particles(cur.state, 1, world_seeds.at(std::size_t(w_id))).front();

        Json path = Json::array();
        player::Fight::ActionObserver observer;
        if (trace) observer = [&path](const auto& st, auto act, bool forced) {
            path.push_back({{"action", describe(act, st)}, {"forced", forced}});
        };
        player::Fight f{base, 0, std::move(observer)};
        auto base_actions = combat::legal_actions(f.state());
        auto move = std::ranges::find_if(base_actions, [&](auto a){ return combat::action_key(f.state(), a) == key; });
        if (move == base_actions.end()) throw std::runtime_error{"public move missing from particle"};
        f.play(*move);

        const bool chance = f.after_chance();
        const int child_world = (chance || cur.world >= 0) ? w_id : -1;
        const bool terminal = f.over() || (cur.elapsed + f.steps() >= player::Fight::max_steps);
        const int before = requests;
        const int slot = int(nodes.size());
        nodes.push_back({f.state(), child_world, cur.elapsed + f.steps()});

        Json result{{"slot", slot}, {"chance", chance}, {"terminal", terminal},
                    {"turn", f.state().turn}, {"key", std::to_string(combat::observation_key(f.state()))}};
        if (terminal) {
            result["value"] = double(f.state().outcome == sts::Outcome::PLAYER_VICTORY);
        } else {
            const auto next_actions = combat::legal_actions(f.state());
            const auto np = eval(f.state(), next_actions);
            result["value"] = np.value;
            result["logits"] = np.logits;
            if (!np.thinking.empty()) result["thinking"] = np.thinking;
            Json labels = Json::array();
            for (auto a : next_actions) labels.push_back(describe(a, f.state()));
            result["actions"] = std::move(labels);
        }
        result["requests"] = requests - before;
        if (trace) result["path"] = std::move(path);
        return result;
    }

    const std::uint64_t seed;
    const std::size_t encounter;
    player::Fight fight;
    nn::Encoding encoding;
    Predict predict;
    bool trace;
    player::Answers cache;
    int requests = 0, gpu_requests = 0;
    std::vector<combat::Action> actions;
    std::mt19937_64 random;
    std::vector<std::uint64_t> world_seeds;
    std::vector<SimNode> nodes;
};

Session::Session(const Json& start, nn::Encoding encoding, Predict predict, bool trace)
    : impl_{std::make_unique<Impl>(start, encoding, std::move(predict), trace)} {}
Session::~Session() = default;
Session::Json Session::root() { return impl_->root(); }
Session::Json Session::run(const Json& command) { return impl_->run(command); }
}  // namespace stsrl::voi_combat
