#pragma once
#include "agents/combat/search/search.hpp"
#include "constants/MonsterEncounters.h"
#include <cmath>
#include <stdexcept>

namespace stsrl::search {
struct CombatReward {
    double win_bonus = 1, hp_weight = 0, boss_hp_divisor = 4;

    void validate(double sieve_gain) const {
        if (!std::isfinite(win_bonus) || win_bonus <= 0 || !std::isfinite(hp_weight) || hp_weight < 0 ||
            !std::isfinite(boss_hp_divisor) || boss_hp_divisor < 1)
            throw std::invalid_argument{"reward: positive win_bonus, nonnegative hp_weight, boss_hp_divisor >= 1"};
        if (hp_weight > 0 && sieve_gain > 0)
            throw std::invalid_argument{"HP reward is incompatible with sieve_gain's win-probability stopping rules"};
    }

    double value(const sts::BattleContext& state, double win_probability, double expected_winning_hp) const {
        const double divisor = assume_boss_heal(state.encounter) ? boss_hp_divisor : 1;
        return win_bonus * win_probability + hp_weight * (expected_winning_hp / 100) / divisor;
    }

    double terminal(const sts::BattleContext& state) const {
        return state.outcome == sts::Outcome::PLAYER_VICTORY ? value(state, 1, state.player.curHp) : 0;
    }

    double estimate(const sts::BattleContext& state, const Evaluation& evaluation) const {
        if (hp_weight == 0) return win_bonus * evaluation.value;
        const auto hp = evaluation.winning_hp_fraction;
        if (!hp || !std::isfinite(*hp) || *hp < 0)
            throw std::invalid_argument{"HP reward requires a valid winning_hp_fraction from an outcome model; re-export it if needed"};
        return value(state, evaluation.value, *hp * state.player.maxHp);
    }

private:
    static bool assume_boss_heal(sts::MonsterEncounter encounter) {
        if (!sts::isBossEncounter(encounter)) return false;
        using enum sts::MonsterEncounter;
        switch (encounter) {
        case THE_HEART: return false;
        // A combat snapshot cannot tell whether this is the final Act 3 boss with all three keys.
        case AWAKENED_ONE:
        case TIME_EATER:
        case DONU_AND_DECA: return false;
        default: return true;
        }
    }
};
}  // namespace stsrl::search
