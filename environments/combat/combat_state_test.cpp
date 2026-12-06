#include "environments/combat/combat_state.hpp"
#include "environments/combat/fight_start.hpp"
#include "environments/combat/state_codec.hpp"
#include "environments/combat/view.hpp"
#include "constants/Cards.h"
#include "constants/MonsterEncounters.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/Rooms.h"
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace stsrl::combat {
namespace {
using Json = nlohmann::json;

Json precombat_state(std::uint64_t seed = 7) {
    Json draw = Json::array();
    for (int i = 0; i < 5; ++i) draw.push_back({{"id", static_cast<int>(sts::CardId::STRIKE_RED)}, {"upgraded", false}, {"misc", 0}});
    for (int i = 0; i < 4; ++i) draw.push_back({{"id", static_cast<int>(sts::CardId::DEFEND_RED)}, {"upgraded", false}, {"misc", 0}});
    draw.push_back({{"id", static_cast<int>(sts::CardId::BASH)}, {"upgraded", false}, {"misc", 0}});
    return {
        {"encounter", static_cast<int>(sts::MonsterEncounter::JAW_WORM)}, {"ascension", 20}, {"act", 1}, {"floor", 1},
        {"cur_room", static_cast<int>(sts::Room::MONSTER)}, {"last_room", static_cast<int>(sts::Room::NONE)},
        {"burning_elite_buff", -1}, {"seed", seed},
        {"misc_rng", {{"counter", 0}, {"seed0", seed}, {"seed1", seed + 1}}},
        {"potion_rng", {{"counter", 0}, {"seed0", seed}, {"seed1", seed + 1}}},
        {"player", {
            {"hp", 70}, {"max_hp", 75}, {"gold", 99}, {"block", 0}, {"energy", 3}, {"statuses", Json::object()},
            {"relics", Json::array({{{"id", static_cast<int>(sts::RelicId::BURNING_BLOOD)}, {"data", 0}}})},
            {"potions", Json::array({static_cast<int>(sts::Potion::EMPTY_POTION_SLOT),
                                     static_cast<int>(sts::Potion::EMPTY_POTION_SLOT)})},
            {"potion_capacity", 2},
        }},
        {"cards", {{"hand", Json::array()}, {"draw", draw}, {"discard", Json::array()}, {"exhaust", Json::array()},
                   {"bottled", Json::array({-1, -1, -1})}}},
        {"turn", nullptr}, {"monsters", nullptr},
    };
}

TEST(CombatState, PreCombatMatchesStartBattleByteForByte) {
    const auto state = precombat_state(19);
    const Json legacy{
        {"encounter", state["encounter"]}, {"ascension", state["ascension"]}, {"act", state["act"]},
        {"floor", state["floor"]}, {"cur_room", state["cur_room"]}, {"last_room", state["last_room"]},
        {"burning_elite_buff", state["burning_elite_buff"]}, {"seed", state["seed"]},
        {"misc_rng", state["misc_rng"]}, {"potion_rng", state["potion_rng"]},
        {"hp", state["player"]["hp"]}, {"max_hp", state["player"]["max_hp"]}, {"gold", state["player"]["gold"]},
        {"potion_capacity", state["player"]["potion_capacity"]}, {"potions", state["player"]["potions"]},
        {"relics", state["player"]["relics"]}, {"deck", state["cards"]["draw"]}, {"bottled", state["cards"]["bottled"]},
    };
    std::string unified, old;
    pack(load_battle(state), unified);
    pack(start_battle(legacy), old);
    EXPECT_EQ(unified, old);
}

TEST(CombatState, LiveTurnRoundTripsThroughLoadAndStateJson) {
    const auto pre = precombat_state(11);
    auto live = state_json(load_battle(pre), pre);
    live["turn"] = 3;
    live["player"].update(Json{{"hp", 33}, {"block", 9}, {"energy", 4}, {"statuses", {{"STRENGTH", 2}, {"WEAK", 1}}}});
    live["cards"]["hand"] = Json::array({{{"id", static_cast<int>(sts::CardId::INFLAME)}, {"upgraded", true}}});
    live["cards"]["draw"] = Json::array({{{"id", static_cast<int>(sts::CardId::BASH)}, {"upgraded", false}}});
    live["cards"]["discard"] = live["cards"]["exhaust"] = Json::array();
    live["monsters"][0].update(Json{{"hp", 18}, {"block", 6}, {"intent", "JAW_WORM_BELLOW"}, {"statuses", {{"VULNERABLE", 2}}}});

    const auto bc = load_battle(live);
    const auto seen = view(bc);
    EXPECT_EQ(seen["turn"], 3);
    EXPECT_EQ(seen["player"]["hp"], 33);
    EXPECT_EQ(seen["player"]["statuses"], (Json{{"strength", 2}, {"weak", 1}}));
    EXPECT_EQ(seen["monsters"][0]["intent"], "JAW_WORM_BELLOW");
    EXPECT_EQ(state_json(bc, live), live);
}

TEST(CombatState, RejectsHalfInitializedAndInvalidTurnStates) {
    auto half = precombat_state(5);
    half["turn"] = 0;
    EXPECT_THROW(load_battle(half), std::invalid_argument);

    auto live = state_json(load_battle(precombat_state(5)), precombat_state(5));
    live["monsters"][0]["intent"] = "CULTIST_INCANTATION";
    EXPECT_THROW(load_battle(live), std::invalid_argument);
}
}  // namespace
}  // namespace stsrl::combat
