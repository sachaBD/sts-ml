// Evaluates a unified CombatState (environments/combat/combat_state.hpp): one JSON request per stdin line,
// {"state": <CombatState>}, answered on one stdout line with
// {"state": <live CombatState>, "view", "intents": [[MOVE, ...] per monster], "statuses": {"player", "monster"}}
// or {"error"}. When input state.turn is null (pre-combat), load_battle draws turn 0; when turn >= 0, it builds and
// normalizes that exact turn.
#include "agents/combat/player/decision.hpp"
#include "environments/combat/combat_state.hpp"
#include "environments/combat/turn_state.hpp"
#include "environments/combat/view.hpp"
#include "constants/MonsterStatusEffects.h"
#include "constants/PlayerStatusEffects.h"
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using Json = nlohmann::json;
using namespace stsrl;

Json statuses() {
    Json player = Json::array(), monster = Json::array();
    for (int i = 1; i < static_cast<int>(::PlayerStatus::THE_BOMB); ++i) player.push_back(playerStatusEnumStrings[i]);
    for (int i = 0; i < static_cast<int>(sts::MonsterStatus::INVALID); ++i) monster.push_back(sts::monsterStatusEnumStrings[i]);
    return {{"player", player}, {"monster", monster}};
}

Json build(const Json& request) {
    const auto& state = request.at("state");
    const player::Fight fight{combat::load_battle(state), state.at("seed").get<std::uint64_t>()};
    const auto& battle = fight.state();
    Json intents = Json::array();
    for (int i = 0; i < battle.monsters.monsterCount; ++i) intents.push_back(combat::monster_moves(battle.monsters.arr[i]));
    return {{"state", combat::state_json(battle, state)}, {"view", combat::view(battle)}, {"intents", intents},
            {"statuses", statuses()}};
}
}  // namespace

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        Json reply;
        try {
            reply = build(Json::parse(line));
        } catch (const std::exception& e) {
            reply = {{"error", e.what()}};
        }
        std::cout << reply.dump() << std::endl;
    }
}
