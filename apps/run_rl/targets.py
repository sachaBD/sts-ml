"""Observed-trajectory labels for macro value training."""
from dataclasses import dataclass
from enum import Enum


class Objective(Enum):
    ACT3 = 51
    HEART = 56

    @property
    def last_floor(self):
        return self.value

    @property
    def success_class(self):
        return self.last_floor + 1


@dataclass(frozen=True)
class ValueTargets:
    outcome_class: int | None
    current_floor_hp: int | None
    future_floor_hp: tuple[int | None, ...]


def value_targets(episode, observation_floor: int, objective: Objective) -> ValueTargets:
    """Use absolute floor indices; None masks a target that was not observed."""
    if not episode['start_floor'] <= observation_floor <= min(episode['floor'], objective.last_floor):
        raise ValueError('observation outside the episode or objective horizon')

    terminal_floor = episode['floor']
    if objective is Objective.ACT3:
        clear_floor = episode['act3_clear_floor']
        success = clear_floor is not None
        if success:
            terminal_floor = clear_floor
    else:
        success = episode['outcome'] == 'heart_win'
    if not observation_floor <= terminal_floor <= objective.last_floor:
        raise ValueError('terminal floor outside the objective horizon')

    outcome_class = terminal_floor
    if success:
        outcome_class = objective.success_class
    elif episode['outcome'] == 'capped':
        outcome_class = None

    hp = {row['floor']: row['hp'] for row in episode['floor_ends']}
    future_hp = tuple(hp.get(floor) if observation_floor < floor <= terminal_floor else None
                      for floor in range(objective.last_floor + 1))
    return ValueTargets(outcome_class, hp.get(observation_floor), future_hp)
