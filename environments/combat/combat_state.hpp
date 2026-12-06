#pragma once
// Unified combat state as flat JSON: represents both a pre-combat fight start (turn == null, monsters == null, full
// deck in draw) and any live player turn (turn >= 0, monsters populated, cards across hand/draw/discard/exhaust).
#include "combat/BattleContext.h"
#include "game/GameContext.h"
#include <nlohmann/json.hpp>

namespace stsrl::combat {
// Restores Ironclad's pre-combat HP, gold, potions, relics, bottled indices, and deck onto gc.
void restore_player(sts::GameContext&, const nlohmann::json& state, const nlohmann::json& deck);
// Builds a BattleContext from a CombatState (pre-combat when turn is null; live turn when turn >= 0).
sts::BattleContext load_battle(const nlohmann::json& state);
// Exports a live BattleContext into the same flat CombatState schema, keeping setup fields from base.
nlohmann::json state_json(const sts::BattleContext&, const nlohmann::json& base);
// The moves whose name starts with the monster's name: the intents offered for it.
nlohmann::json monster_moves(const sts::Monster&);
}  // namespace stsrl::combat
