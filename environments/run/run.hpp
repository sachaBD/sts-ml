#pragma once

#include "agents/combat/player/decision.hpp"
#include "game/GameContext.h"
#include <nlohmann/json.hpp>
#include "sim/search/GameAction.h"
#include <array>
#include <bitset>
#include <random>
#include <cstdint>
#include <optional>
#include <vector>

namespace stsrl::run {
using GameAction = sts::search::GameAction;

struct Options {
    std::vector<float> state;
    std::vector<std::array<float, 6>> actions;
    int preferred;
    std::vector<std::array<float, 6>> deck;
};

struct CombatEnd {
    double reward;
    std::vector<player::Targets> targets;
};

struct FloorEnd {
    int floor;
    int hp;
};

class Run {
public:
    explicit Run(std::uint64_t seed);
    explicit Run(const nlohmann::json& position);
    void restore(std::span<const std::uint32_t> prefix);
    void step(std::size_t choice);
    Run sample_continuation(std::mt19937_64& random) const;
    std::uint32_t macro_action(std::size_t choice) const;
    void step_macro(std::uint32_t action);
    Options options(bool route_prior = false, bool deck_tokens = false) const;
    infra::Tokens combat_tokens(nn::Encoding encoding) const;
    std::optional<CombatEnd> take_combat_end();
    const sts::GameContext& state() const { return state_; }
    const std::vector<std::uint32_t>& prefix() const { return prefix_; }
    bool combat() const { return fight_.has_value(); }
    bool ended() const;
    bool won() const;
    bool died() const { return state_.outcome == sts::GameOutcome::PLAYER_LOSS; }
    const std::vector<FloorEnd>& floor_ends() const { return floor_ends_; }
    std::optional<int> act3_clear_floor() const { return act3_clear_floor_; }
    bool capped() const { return capped_; }
    int cleared_act() const { return cleared_act_; }
    std::size_t choices() const;

private:
    void advance();
    void observe_relics();
    void execute_macro(GameAction action);
    void record_floor_transition(int old_floor, int boundary_hp);

    sts::GameContext state_;
    std::optional<player::Fight> fight_;
    std::vector<GameAction> options_;
    std::vector<search::Action> moves_;
    std::vector<player::Vitals> decisions_;
    std::optional<CombatEnd> combat_end_;
    std::vector<std::uint32_t> prefix_;
    std::bitset<std::size(sts::relicEnumNames)> revealed_relics_;
    std::vector<FloorEnd> floor_ends_;
    std::optional<int> act3_clear_floor_;
    int cleared_act_ = 0;
    int macro_steps_ = 0;
    bool capped_ = false;
};
}
