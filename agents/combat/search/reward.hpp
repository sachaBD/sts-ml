#pragma once
#include "agents/combat/search/search.hpp"
#include "constants/MonsterEncounters.h"
#include <algorithm>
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

    double terminal(const sts::BattleContext& state) const {
        return state.outcome == sts::Outcome::PLAYER_VICTORY
            ? win_bonus + hp_bonus(state.player.curHp) / divisor(state) : 0;
    }

    double estimate(const sts::BattleContext& state, const Evaluation& evaluation) const {
        const double win_value = win_bonus * evaluation.value;
        if (hp_weight == 0) return win_value;
        const auto bins = evaluation.winning_hp_bins;
        if (bins.empty())
            throw std::invalid_argument{"HP reward requires winning HP bins from an outcome model; re-export it if needed"};
        double expected_bonus = 0;
        for (std::size_t i = 0; i < bins.size(); ++i) {
            if (!(bins[i] >= 0 && bins[i] <= 1)) throw std::invalid_argument{"invalid winning HP bin probability"};
            const double midpoint = (i + 0.5) / bins.size();
            expected_bonus += bins[i] * hp_bonus(midpoint * state.player.maxHp);
        }
        const auto [mix, winning_hp] = evaluation.rollout_hp;
        return win_value + std::lerp(expected_bonus, hp_bonus(winning_hp), mix) / divisor(state);
    }

private:
    double hp_bonus(double hp) const { return std::min(1.0, hp_weight * (hp / 100)); }

    double divisor(const sts::BattleContext& state) const {
        return assume_boss_heal(state.encounter) ? boss_hp_divisor : 1;
    }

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
