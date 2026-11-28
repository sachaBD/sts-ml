// JSON-lines adapter: Python owns the search tree; the bridge owns combat states.
#include "agents/combat/nn/network.hpp"
#include "agents/combat/player/decision.hpp"
#include "environments/combat/fight_start.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/view.hpp"
#include "constants/MonsterEncounters.h"
#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace stsrl;
using Json = nlohmann::json;

namespace {
Json command() {
    std::string line;
    if (!std::getline(std::cin, line)) throw std::runtime_error{"unexpected end of decision"};
    return Json::parse(line);
}
void reply(const Json& j) { std::cout << j.dump() << std::endl; }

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

struct Scorer {
    nn::Network& net;
    player::Answers cache;
    int requests = 0, gpu_requests = 0;

    infra::Prediction eval(const sts::BattleContext& s, const std::vector<combat::Action>& actions) {
        auto tokens = nn::encode(s, actions, net.encoding);
        if (const auto* previous = cache.find(tokens)) return *previous;
        const auto backend = std::ranges::find_if(net.backends, [&](const auto& b){ return b->accepts(tokens); });
        if (backend == net.backends.end()) throw std::logic_error{"no backend accepts input"};
        std::vector<std::uint16_t> packed;
        (*backend)->prepare(tokens, packed);
        const std::array batch{infra::Input{&tokens, packed}};
        auto p = (*backend)->evaluate(batch).at(0);
        gpu_requests += backend->get() != net.backends.back().get();
        cache.add(tokens, p);
        ++requests;
        return p;
    }
};
}  // namespace

int main(int argc, char** argv) try {
    bool gpu = false, trace = false;
    if (argc < 2) throw std::invalid_argument{"usage: voi_combat_bridge MODEL_DIR [--gpu] [--trace]"};
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag{argv[i]};
        if (flag == "--gpu") gpu = true;
        else if (flag == "--trace") trace = true;
        else throw std::invalid_argument{"unknown bridge option"};
    }
    auto net = nn::load_network(argv[1], gpu ? nn::Backends::all : nn::Backends::cpu);
    for (std::string line; std::getline(std::cin, line);) {
        const auto start = Json::parse(line);
        const auto seed = start.at("seed").get<std::uint64_t>();
        player::Fight fight{combat::start_battle(start), seed};
        Scorer scorer{net, {}};
        while (!fight.over()) {
            const auto& s = fight.state();
            auto actions = combat::legal_actions(s);
            const int before_root = scorer.requests;
            const auto p = scorer.eval(s, actions);
            Json root{{"logits", p.logits}, {"value", p.value}, {"step", fight.steps()},
                      {"turn", s.turn}, {"key", std::to_string(combat::observation_key(s))}};
            if (!p.thinking.empty()) root["thinking"] = p.thinking;
            if (trace) {
                root["requests"] = scorer.requests - before_root;
                auto shown = combat::view(s);
                root["combat"] = {{"player", std::move(shown["player"])},
                                  {"monsters", std::move(shown["monsters"])},
                                  {"hand", std::move(shown["hand"])}};
                root["actions"] = Json::array();
                for (auto action : actions) root["actions"].push_back(describe(action, s));
            }
            reply(root);

            std::seed_seq probe_seed{std::uint32_t(seed), std::uint32_t(seed >> 32), std::uint32_t(fight.steps()), 1u};
            std::mt19937_64 random{probe_seed};
            std::vector<std::uint64_t> world_seeds;
            std::vector<SimNode> nodes{{s, -1, fight.steps()}};

            while (true) {
                auto c = command();
                if (c.contains("play")) { fight.play(actions.at(c.at("play").get<std::size_t>())); break; }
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
                const int before = scorer.requests;
                const int slot = int(nodes.size());
                nodes.push_back({f.state(), child_world, cur.elapsed + f.steps()});

                Json result{{"slot", slot}, {"chance", chance}, {"terminal", terminal},
                            {"turn", f.state().turn}, {"key", std::to_string(combat::observation_key(f.state()))}};
                if (terminal) {
                    result["value"] = double(f.state().outcome == sts::Outcome::PLAYER_VICTORY);
                } else {
                    const auto next_actions = combat::legal_actions(f.state());
                    const auto np = scorer.eval(f.state(), next_actions);
                    result["value"] = np.value;
                    result["logits"] = np.logits;
                    if (!np.thinking.empty()) result["thinking"] = np.thinking;
                    Json labels = Json::array();
                    for (auto a : next_actions) labels.push_back(describe(a, f.state()));
                    result["actions"] = std::move(labels);
                }
                result["requests"] = scorer.requests - before;
                if (trace) result["path"] = std::move(path);
                reply(result);
            }
        }
        Json result{{"win", fight.state().outcome == sts::Outcome::PLAYER_VICTORY}, {"requests", scorer.requests},
                    {"gpu_requests", scorer.gpu_requests}, {"capped", fight.state().outcome == sts::Outcome::UNDECIDED}};
        if (trace) result["name"] = sts::monsterEncounterStrings[start.at("encounter").get<std::size_t>()];
        reply(result);
    }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
