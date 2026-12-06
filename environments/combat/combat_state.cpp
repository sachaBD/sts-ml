#include "environments/combat/combat_state.hpp"
#include "environments/combat/fight_start.hpp"
#include "environments/combat/turn_state.hpp"
#include <stdexcept>

namespace stsrl::combat {
namespace {
using Json = nlohmann::json;

Json legacy_start(const Json& state, bool live) {
    const auto& p = state.at("player");
    const auto& c = state.at("cards");
    Json deck = Json::array();
    if (live) {
        for (const char* pile : {"hand", "draw", "discard", "exhaust"})
            for (const auto& card : c.at(pile))
                deck.push_back({{"id", card.at("id")}, {"upgraded", card.at("upgraded")}, {"misc", card.value("misc", 0)}});
    } else {
        deck = c.at("draw");
    }
    return {
        {"encounter", state.at("encounter")}, {"ascension", state.at("ascension")},
        {"act", state.at("act")}, {"floor", state.at("floor")},
        {"cur_room", state.at("cur_room")}, {"last_room", state.at("last_room")},
        {"burning_elite_buff", state.at("burning_elite_buff")},
        {"seed", state.at("seed")}, {"misc_rng", state.at("misc_rng")}, {"potion_rng", state.at("potion_rng")},
        {"hp", p.at("hp")}, {"max_hp", p.at("max_hp")}, {"gold", p.at("gold")},
        {"potion_capacity", p.at("potion_capacity")}, {"potions", p.at("potions")}, {"relics", p.at("relics")},
        {"deck", std::move(deck)}, {"bottled", live ? Json::array({-1, -1, -1}) : c.at("bottled")},
    };
}

Json legacy_turn(const Json& state) {
    const auto& p = state.at("player");
    const auto& c = state.at("cards");
    return {
        {"turn", state.at("turn")},
        {"player", {{"hp", p.at("hp")}, {"max_hp", p.at("max_hp")}, {"block", p.at("block")},
                    {"energy", p.at("energy")}, {"statuses", p.at("statuses")}}},
        {"hand", c.at("hand")}, {"draw", c.at("draw")}, {"discard", c.at("discard")}, {"exhaust", c.at("exhaust")},
        {"monsters", state.at("monsters")},
    };
}
}  // namespace

sts::BattleContext load_battle(const Json& state) {
    try {
        const bool turn_null = state.at("turn").is_null();
        const bool monsters_null = state.at("monsters").is_null();
        if (turn_null != monsters_null)
            throw std::invalid_argument{"turn and monsters must both be null (pre-combat) or both set (live turn)"};
        auto bc = start_battle(legacy_start(state, !turn_null));
        if (!turn_null) set_turn(bc, legacy_turn(state));
        return bc;
    } catch (const Json::exception& e) {
        throw std::invalid_argument{e.what()};
    }
}

Json state_json(const sts::BattleContext& bc, const Json& base) {
    const auto t = turn_json(bc);
    Json out = base;
    out["turn"] = t.at("turn");
    out["player"].update(t.at("player"));
    for (const char* pile : {"hand", "draw", "discard", "exhaust"}) out["cards"][pile] = t.at(pile);
    out["monsters"] = t.at("monsters");
    return out;
}
}  // namespace stsrl::combat
