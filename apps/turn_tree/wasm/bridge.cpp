// Browser/WASM turn tree: states built from a fight's turn, stepped by the simulator, valued by the network.
// turn_tree_json takes one JSON command and returns one JSON reply ({"error"} on failure):
//   {"op": "init", "encoding"}                    -> {"ok"}
//   {"op": "open", "start_json", "turn"?}         -> node 0: the fight's first turn, or `turn` set on it
//   {"op": "step", "node", "bits", "world"}       -> a new node: `bits` played from `node` in world `world`
// A node is {"id", "view", "observation", "over", "won", "value", "logits"}; logits follow view.legal. World 0 is the
// node's own state; world w > 0 is the w-th state drawn consistent with what the node shows (environments/combat/
// public.hpp), seeded by its observation, so the same tree replays to the same states.
#include "agents/combat/nn/tokens.hpp"
#include "agents/combat/player/decision.hpp"
#include "environments/combat/fight_start.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/turn_state.hpp"
#include "environments/combat/view.hpp"
#include "infra/inference/web/predict.hpp"
#include <emscripten.h>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
using namespace stsrl;

class Tree {
public:
    explicit Tree(nn::Encoding encoding) : encoding_{encoding} {}

    Json open(const Json& start, const Json* turn) {
        const player::Fight fight{combat::start_battle(start), start.at("seed").get<std::uint64_t>()};
        auto battle = fight.state();
        if (turn) combat::set_turn(battle, *turn);
        states_.assign({battle});
        return node(0);
    }

    Json step(std::size_t parent, std::uint32_t bits, int world) {
        if (parent >= states_.size()) throw std::invalid_argument{"unknown node"};
        if (world < 0) throw std::invalid_argument{"world must be >= 0"};
        const auto& from = states_[parent];
        auto state = world == 0 ? from : combat::particles(from, world, combat::observation_key(from)).back();
        const sts::search::Action action{bits};
        const auto legal = combat::legal_actions(state);
        if (std::ranges::find(legal, action) == legal.end()) throw std::invalid_argument{"illegal move in this world"};
        player::Fight fight{state, 0};
        fight.play(action);
        states_.push_back(fight.state());
        return node(states_.size() - 1);
    }

private:
    Json node(std::size_t id) const {
        const auto& state = states_[id];
        const bool won = state.outcome == sts::Outcome::PLAYER_VICTORY;
        const bool over = state.outcome != sts::Outcome::UNDECIDED || state.turn >= player::Fight::max_turns;
        Json out{{"id", id}, {"view", combat::view(state)}, {"observation", std::to_string(combat::observation_key(state))},
                 {"over", over}, {"won", won}, {"value", won ? 1.0 : 0.0}, {"logits", Json::array()}};
        if (!over) {
            const auto legal = combat::legal_actions(state);
            const auto tokens = nn::encode(state, legal, encoding_);
            const auto prediction = infra::web_predict(std::span{&tokens, 1}, nn::width).front();
            out["value"] = prediction.value;
            out["logits"] = prediction.logits;
        }
        return out;
    }

    nn::Encoding encoding_;
    std::vector<sts::BattleContext> states_;
};
}  // namespace

extern "C" EMSCRIPTEN_KEEPALIVE const char* turn_tree_json(const char* input) {
    static std::string response;
    static std::optional<Tree> tree;
    try {
        const auto command = Json::parse(input);
        const auto op = command.at("op").get<std::string>();
        if (op == "init") {
            tree.emplace(nn::encoding_from_name(command.at("encoding").get<std::string>()));
            response = Json{{"ok", true}}.dump();
        } else if (!tree) {
            throw std::logic_error{"send op \"init\" first"};
        } else if (op == "open") {
            // Starts are parsed only here: JavaScript numbers cannot hold their 64-bit RNG states.
            const auto start = Json::parse(command.at("start_json").get<std::string>());
            response = tree->open(start, command.contains("turn") ? &command.at("turn") : nullptr).dump();
        } else if (op == "step") {
            response = tree->step(command.at("node").get<std::size_t>(), command.at("bits").get<std::uint32_t>(),
                                  command.at("world").get<int>()).dump();
        } else {
            throw std::invalid_argument{"unknown op " + op};
        }
    } catch (const std::exception& error) {
        response = Json{{"error", error.what()}}.dump();
    }
    return response.c_str();
}
