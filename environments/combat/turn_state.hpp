#pragma once
// A player turn as JSON: the parts of a battle a person sets up by hand.
//   {"turn", "player": {"hp", "max_hp", "block", "energy", "statuses": {NAME: amount}},
//    "hand", "draw" (top card first), "discard", "exhaust": [{"id", "upgraded"}],
//    "monsters": [{"hp", "max_hp", "block", "intent": MOVE, "statuses": {NAME: amount}}]}
// Card ids are sts::CardId values; status and move names are the simulator's enum names.
#include "combat/BattleContext.h"
#include <nlohmann/json.hpp>

namespace stsrl::combat {
nlohmann::json turn_json(const sts::BattleContext&);
// Replaces the battle's turn fields with `turn`'s, keeping each card instance whose id and upgrade it still holds.
// Throws std::invalid_argument for a turn the battle cannot hold; the battle is then unchanged.
void set_turn(sts::BattleContext&, const nlohmann::json& turn);
// The moves whose name starts with the monster's name: the intents offered for it.
nlohmann::json monster_moves(const sts::Monster&);
}  // namespace stsrl::combat
