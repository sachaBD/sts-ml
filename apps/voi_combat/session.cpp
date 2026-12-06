#include "apps/voi_combat/session.hpp"
#include "agents/combat/player/decision.hpp"
#include "environments/combat/combat_state.hpp"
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
    Impl(const Json& state, nn::Encoding encoding, Predict predict, bool trace)
        : seed{state.at("seed").get<std::uint64_t>()},
          encounter{state.at("encounter").get<std::size_t>()},
          fight{combat::load_battle(state), seed}, encoding{encoding},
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

    void schedule(const sts::BattleContext& state, const std::vector<combat::Action>& moves) {
        tokens = nn::encode(state, moves, encoding);
        cached = cache.find(tokens);
        needs_prediction = !cached;
    }

    void start_root() {
        if (fight.over()) {
            reply = {{"win", fight.state().outcome == sts::Outcome::PLAYER_VICTORY}, {"requests", requests},
                     {"gpu_requests", gpu_requests}, {"turn", fight.state().turn},
                     {"capped", fight.state().outcome == sts::Outcome::UNDECIDED}};
            if (trace) reply["name"] = sts::monsterEncounterStrings[encounter];
            return;
        }
        const auto& s = fight.state();
        actions = combat::legal_actions(s);
        reply = {{"step", fight.steps()}, {"turn", s.turn}, {"key", std::to_string(combat::observation_key(s))}};
        count_requests = trace;
        if (trace) {
            auto shown = combat::view(s);
            reply["combat"] = {{"player", std::move(shown["player"])},
                              {"monsters", std::move(shown["monsters"])},
                              {"hand", std::move(shown["hand"])}};
            reply["actions"] = Json::array();
            for (auto action : actions) reply["actions"].push_back(describe(action, s));
        }
        std::seed_seq probe_seed{std::uint32_t(seed), std::uint32_t(seed >> 32), std::uint32_t(fight.steps()), 1u};
        random.seed(probe_seed);
        world_seeds.clear();
        nodes.clear();
        nodes.push_back({s, -1, fight.steps()});
        schedule(s, actions);
    }

    Json finish(const infra::Prediction* prediction, bool gpu) {
        if (needs_prediction != bool(prediction)) throw std::logic_error{"unexpected batch prediction"};
        if (prediction) {
            gpu_requests += gpu;
            cache.add(tokens, *prediction);
            ++requests;
        }
        if (const auto* p = prediction ? prediction : cached) {
            reply["value"] = p->value;
            reply["logits"] = p->logits;
            if (!p->thinking.empty()) reply["thinking"] = p->thinking;
        }
        if (count_requests) reply["requests"] = int(needs_prediction);
        return std::move(reply);
    }

    Json finish_sync() {
        if (!needs_prediction) return finish(nullptr, false);
        auto [p, gpu] = predict(tokens);
        return finish(&p, gpu);
    }

    void begin(const Json& c) {
        cached = nullptr;
        needs_prediction = count_requests = false;
        if (c.is_null()) return start_root();
        if (fight.over() || nodes.empty()) throw std::logic_error{"no active decision"};
        if (c.contains("play")) {
            fight.play(actions.at(c.at("play").get<std::size_t>()));
            return start_root();
        }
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
        const int slot = int(nodes.size());
        nodes.push_back({f.state(), child_world, cur.elapsed + f.steps()});

        reply = {{"slot", slot}, {"chance", chance}, {"terminal", terminal},
                 {"turn", f.state().turn}, {"key", std::to_string(combat::observation_key(f.state()))}};
        if (terminal) {
            reply["value"] = double(f.state().outcome == sts::Outcome::PLAYER_VICTORY);
        } else {
            const auto next_actions = combat::legal_actions(f.state());
            if (trace || predict) {
                Json labels = Json::array();
                for (auto a : next_actions) labels.push_back(describe(a, f.state()));
                reply["actions"] = std::move(labels);
            }
            schedule(f.state(), next_actions);
        }
        count_requests = true;
        if (trace) reply["path"] = std::move(path);
    }

    Json reply;
    infra::Tokens tokens;
    const infra::Prediction* cached = nullptr;
    bool needs_prediction = false, count_requests = false;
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
void Session::begin(const Json& command) { impl_->begin(command); }
const infra::Tokens* Session::pending() const { return impl_->needs_prediction ? &impl_->tokens : nullptr; }
Session::Json Session::finish(const infra::Prediction* p, bool gpu) { return impl_->finish(p, gpu); }
Session::Json Session::root() { begin(nullptr); return impl_->finish_sync(); }
Session::Json Session::run(const Json& command) {
    begin(command);
    return impl_->finish_sync();
}
}  // namespace stsrl::voi_combat
