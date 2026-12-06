#include "environments/combat/combat_state.hpp"
#include "environments/combat/view.hpp"
#include "constants/Cards.h"
#include "constants/MonsterEncounters.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/Rooms.h"
#include <gtest/gtest.h>
#include <stdexcept>

namespace stsrl::combat {
namespace {
using Json = nlohmann::json;

Json precombat(std::uint64_t seed = 7) {
    Json draw(5, {{"id", int(sts::CardId::STRIKE_RED)}, {"upgraded", false}, {"misc", 0}});
    draw.insert(draw.end(), 4, {{"id", int(sts::CardId::DEFEND_RED)}, {"upgraded", false}, {"misc", 0}});
    draw.push_back({{"id", int(sts::CardId::BASH)}, {"upgraded", false}, {"misc", 0}});
    const int empty = int(sts::Potion::EMPTY_POTION_SLOT);
    return {{"encounter", int(sts::MonsterEncounter::JAW_WORM)}, {"ascension", 20}, {"act", 1}, {"floor", 1},
            {"cur_room", int(sts::Room::MONSTER)}, {"last_room", int(sts::Room::NONE)}, {"burning_elite_buff", -1},
            {"seed", seed}, {"misc_rng", {{"counter", 0}, {"seed0", seed}, {"seed1", seed + 1}}},
            {"potion_rng", {{"counter", 0}, {"seed0", seed}, {"seed1", seed + 1}}},
            {"hp", 70}, {"max_hp", 75}, {"gold", 99}, {"potion_capacity", 2}, {"potions", {empty, empty}},
            {"relics", {{{"id", int(sts::RelicId::BURNING_BLOOD)}, {"data", 0}}}},
            {"draw", std::move(draw)}, {"bottled", {-1, -1, -1}}};
}

TEST(CombatState, PreCombatDrawsTurnZeroAndLiveTurnRoundTrips) {
    const auto pre = precombat(11);
    auto live = state_json(load_battle(pre), pre);
    EXPECT_EQ(live["turn"], 0);
    EXPECT_EQ(live["hand"].size(), 5);
    EXPECT_EQ(state_json(load_battle(live), live), live);

    live.update(Json{{"turn", 3}, {"hp", 20}, {"block", 7}, {"energy", 5}, {"statuses", {{"STRENGTH", 2}, {"WEAK", 1}}},
                     {"hand", {{{"id", int(sts::CardId::INFLAME)}, {"upgraded", true}, {"misc", 0}}}},
                     {"draw", {{{"id", int(sts::CardId::RAMPAGE)}, {"upgraded", false}, {"misc", 12}}}},
                     {"discard", Json::array()}, {"exhaust", Json::array()}});
    live["monsters"][0].update(Json{{"hp", 10}, {"block", 4}, {"intent", "JAW_WORM_BELLOW"}, {"statuses", {{"VULNERABLE", 2}}}});

    const auto bc = load_battle(live);
    const auto seen = view(bc);
    EXPECT_EQ(seen["turn"], 3);
    EXPECT_EQ(seen["player"]["hp"], 20);
    EXPECT_EQ(seen["player"]["statuses"], (Json{{"strength", 2}, {"weak", 1}}));
    EXPECT_EQ(seen["monsters"][0]["intent"], "JAW_WORM_BELLOW");
    EXPECT_EQ(state_json(bc, live), live);
}

TEST(CombatState, RejectsHalfInitializedAndInvalidStates) {
    auto half = precombat(5);
    half["turn"] = 0;
    EXPECT_THROW(load_battle(half), std::invalid_argument);

    auto live = state_json(load_battle(precombat(5)), precombat(5));
    live["monsters"][0]["intent"] = "CULTIST_INCANTATION";
    EXPECT_THROW(load_battle(live), std::invalid_argument);
}
}  // namespace
}  // namespace stsrl::combat
