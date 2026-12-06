#pragma once
// Unified combat state as JSON: pre-combat fight start (turn == null, monsters == null, deck in cards.draw) or
// any live player turn (turn >= 0, monsters populated, cards across hand/draw/discard/exhaust).
#include "combat/BattleContext.h"
#include <nlohmann/json.hpp>

namespace stsrl::combat {
// Builds a BattleContext from a CombatState: runs BattleContext::init when turn is null, or applies the explicit turn
// when turn >= 0. Throws std::invalid_argument on malformed input.
sts::BattleContext load_battle(const nlohmann::json& state);
// Exports a live BattleContext into the same CombatState schema, keeping setup fields from base.
nlohmann::json state_json(const sts::BattleContext&, const nlohmann::json& base);
}  // namespace stsrl::combat
