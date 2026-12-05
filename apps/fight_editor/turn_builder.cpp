// A player turn built on a fight start: one JSON request per stdin line, {"start", "turn"?}, answered on one stdout
// line with {"turn", "view", "intents": [[MOVE, ...] per monster], "statuses": {"player", "monster"}} or {"error"}.
// Without "turn", the turn is the fight's first, as drawn; with it, that turn's fields replace the drawn ones
// (environments/combat/turn_state.hpp).
#include "agents/combat/player/decision.hpp"
#include "environments/combat/fight_start.hpp"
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

// The status names a turn may set.
Json statuses() {
    Json player = Json::array(), monster = Json::array();
    for (int i = 1; i < static_cast<int>(::PlayerStatus::THE_BOMB); ++i) player.push_back(playerStatusEnumStrings[i]);
    for (int i = 0; i < static_cast<int>(sts::MonsterStatus::INVALID); ++i) monster.push_back(sts::monsterStatusEnumStrings[i]);
    return {{"player", player}, {"monster", monster}};
}

Json build(const Json& request) {
    const auto& start = request.at("start");
    const player::Fight fight{combat::start_battle(start), start.at("seed").get<std::uint64_t>()};
    auto battle = fight.state();
    if (request.contains("turn")) combat::set_turn(battle, request.at("turn"));
    Json intents = Json::array();
    for (int i = 0; i < battle.monsters.monsterCount; ++i) intents.push_back(combat::monster_moves(battle.monsters.arr[i]));
    return {{"turn", combat::turn_json(battle)}, {"view", combat::view(battle)}, {"intents", intents},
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
