#include "environments/combat/turn_state.hpp"
#include "environments/combat/scenarios/jaw_worm.hpp"
#include "environments/combat/state_codec.hpp"
#include "environments/combat/view.hpp"
#include "constants/Cards.h"
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace stsrl::combat {
namespace {
using Json = nlohmann::json;

TEST(TurnState, SetTurnIsWhatThePlayerSees) {
    auto battle = scenarios::jaw_worm(7);
    auto turn = turn_json(battle);
    turn["player"].update(Json{{"hp", 20}, {"block", 7}, {"energy", 5}, {"statuses", {{"STRENGTH", 2}, {"WEAK", 1}}}});
    turn["hand"] = Json::array({{{"id", static_cast<int>(sts::CardId::INFLAME)}, {"upgraded", true}}});
    turn["draw"] = Json::array({{{"id", static_cast<int>(sts::CardId::BASH)}, {"upgraded", false}}});
    turn["discard"] = turn["exhaust"] = Json::array();
    turn["monsters"][0].update(Json{{"hp", 10}, {"block", 4}, {"intent", "JAW_WORM_BELLOW"}, {"statuses", {{"VULNERABLE", 2}}}});

    set_turn(battle, turn);

    const auto seen = view(battle);
    EXPECT_EQ(seen["player"]["hp"], 20);
    EXPECT_EQ(seen["player"]["block"], 7);
    EXPECT_EQ(seen["player"]["energy"], 5);
    EXPECT_EQ(seen["player"]["statuses"], (Json{{"strength", 2}, {"weak", 1}}));
    ASSERT_EQ(seen["hand"].size(), 1);
    EXPECT_EQ(seen["hand"][0]["key"], "inflame");
    EXPECT_EQ(seen["hand"][0]["upgraded"], 1);
    ASSERT_EQ(seen["draw"].size(), 1);
    EXPECT_EQ(seen["draw"][0]["key"], "bash");
    EXPECT_EQ(seen["monsters"][0]["hp"], 10);
    EXPECT_EQ(seen["monsters"][0]["block"], 4);
    EXPECT_EQ(seen["monsters"][0]["intent"], "JAW_WORM_BELLOW");
    EXPECT_EQ(seen["monsters"][0]["statuses"], (Json{{"vulnerable", 2}}));
}

TEST(TurnState, RejectedTurnLeavesTheBattle) {
    auto battle = scenarios::jaw_worm(7);
    std::string before, after;
    pack(battle, before);
    auto turn = turn_json(battle);
    turn["player"]["block"] = 3;
    turn["monsters"][0]["intent"] = "CULTIST_INCANTATION";

    EXPECT_THROW(set_turn(battle, turn), std::invalid_argument);

    pack(battle, after);
    EXPECT_EQ(before, after);
}
}  // namespace
}  // namespace stsrl::combat
