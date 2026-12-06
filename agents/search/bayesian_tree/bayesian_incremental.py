"""Grid backup that keeps each state's upward message, so adding a state updates only its ancestors."""

from dataclasses import dataclass, field

import numpy as np

from .bayesian_grid import Grid, _drift_kernel, _Fork, _log_odds_reading, _rescale, _summarize, _probability
from .bayesian_max_backup import ActionNode, Estimate, Evaluation, Node, Settings, Tree
from .bayesian_world_backup import WorldBackup, WorldModel


def _through(kernel, message, *, down=False):
    if kernel is None:
        return message
    return (kernel.T if down else kernel) @ message


@dataclass
class _State:
    evaluation: Evaluation
    parent: int | None  # action ID
    actions: list[int] = field(default_factory=list)  # those with an outcome, in the order they got one


@dataclass
class _Action:
    state: int
    logit: float
    sampled: bool
    children: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class StatePosterior:
    value: Estimate
    actions: dict[int, Estimate]  # by action ID, for actions with an outcome


class IncrementalTree:
    """The grid backup of `infer_grid_posterior` on a tree that grows one state at a time.

    The value grid is fixed when the tree is made: `radius` log-odds either side of the root's reading.
    Readings far beyond it lose accuracy. The shared error's grid covers its prior.
    """

    def __init__(self, root: Evaluation, settings: Settings, *, value_bins: int = 129, bias_bins: int = 16,
                 radius: float = 16.):
        if value_bins < 2 or bias_bins < 2:
            raise ValueError('expected at least two bins per grid axis')
        center = _log_odds_reading(root)
        axis = center + ((np.arange(value_bins) + .5) / value_bins - .5) * (2 * radius)
        sd = settings.noise.shared_sd
        if sd:
            bias = (8 * sd * ((np.arange(bias_bins) + .5) / bias_bins * 2 - 1))[:, None]
            bias_weight = np.exp(-.5 * (bias / sd)**2)
        else:
            bias, bias_weight = np.zeros((1, 1)), np.ones((1, 1))
        self.grid = Grid(axis, bias, bias_weight)
        self.settings = settings
        self._values = _probability(axis)
        self._model = WorldModel(axis, settings.world_sd)
        # None where a successor shares its parent's error.
        self._chance_drift, self._deterministic_drift = (
            _drift_kernel(bias, sd, rho) if sd and rho < 1 else None
            for rho in (settings.noise.chance_correlation, settings.noise.deterministic_correlation))
        self._states: list[_State] = []
        self._actions: list[_Action] = []
        self._terminals: dict[int, float] = {}
        self._up: dict[int, np.ndarray] = {}  # state ID -> its subtree's evidence over (shared error, value)
        self._action_up: dict[int, np.ndarray] = {}
        self._normalizer: dict[int, np.ndarray] = {}
        self._new_state(root, None)

    def add_action(self, state: int, logit: float = 0., *, sampled: bool = False) -> int:
        """An action takes part in inference once it has an outcome."""
        if state in self._terminals:
            raise ValueError('an exact terminal has no actions')
        self._states[state]  # noqa: B018 - raises for an unknown state
        self._actions.append(_Action(state, float(logit), sampled))
        return len(self._actions) - 1

    def add_state(self, action: int, evaluation: Evaluation) -> int:
        """Add an outcome of `action`: its only successor, or one more sampled world."""
        record = self._actions[action]
        if not record.sampled and record.children:
            raise ValueError('a deterministic action has exactly one successor')
        if evaluation.exact_terminal and not record.sampled:
            raise ValueError('an exact terminal must be a sampled world')
        state = self._new_state(evaluation, action)
        if not record.children:
            self._states[record.state].actions.append(action)
        record.children.append(state)
        self._update_path(action)
        return state

    def _new_state(self, evaluation, parent):
        if evaluation.logits:
            raise ValueError('a new state has no actions; give action logits to add_action')
        Tree((Node(evaluation=evaluation),))  # validates the evaluation
        state = len(self._states)
        self._states.append(_State(evaluation, parent))
        if evaluation.exact_terminal:
            self._terminals[state] = evaluation.value
        else:
            self._up[state] = self._state_up(state)
        return state

    def _likelihood(self, state):
        reading = _log_odds_reading(self._states[state].evaluation)
        log_weight = -.5 * ((reading - self.grid.log_odds - self.grid.bias) / self.settings.noise.node_sd)**2
        return np.exp(log_weight - log_weight.max())

    def _update_path(self, action):
        while action is not None:
            state = self._actions[action].state
            self._action_up[action] = self._action_message(action)
            self._up[state] = self._state_up(state)
            action = self._states[state].parent

    def _drift(self, action):
        """Moves a successor's message to its state's shared error; None where they share it."""
        return self._chance_drift if self._actions[action].sampled else self._deterministic_drift

    def _action_message(self, action):
        record = self._actions[action]
        if not record.sampled:
            return _through(self._drift(action), self._up[record.children[0]])
        return self._worlds(action).upward

    def _worlds(self, action):
        children = self._actions[action].children
        drift = self._drift(action)
        up = {c: _through(drift, self._up[c]) for c in children if c not in self._terminals}
        return WorldBackup(self._model, children, up, self._terminals)

    @property
    def _shape(self):
        return len(self.grid.bias), len(self.grid.log_odds)

    def _fork(self, state):
        return _Fork(self.grid.log_odds, [self._actions[a].logit for a in self._states[state].actions], self.settings)

    def _state_up(self, state):
        actions = self._states[state].actions
        messages = [self._action_up[a] for a in actions]
        if len(messages) > 1:
            mass, self._normalizer[state] = self._fork(state).upward(messages)
        else:
            mass = messages[0] if messages else np.ones(self._shape)
        return _rescale(mass * self._likelihood(state))

    def _outside(self, state):
        """The evidence outside `state`'s subtree, over (shared error, value)."""
        path = []
        while (action := self._states[state].parent) is not None:
            path.append((action, state))
            state = self._actions[action].state
        outside = np.broadcast_to(self.grid.bias_weight, self._shape)
        for action, child in reversed(path):
            message = self._priors(self._actions[action].state, outside)[action]
            if self._actions[action].sampled:
                message = dict(self._worlds(action).downward(message))[child]
            outside = _rescale(_through(self._drift(action), message, down=True))
        return outside

    def _priors(self, state, outside):
        """Each action's evidence from outside its own subtree."""
        actions = self._states[state].actions
        context = outside * self._likelihood(state) / self._normalizer.get(state, 1.)
        if len(actions) == 1:
            return {actions[0]: context}
        return dict(zip(actions, self._fork(state).downward(context, [self._action_up[a] for a in actions])))

    def posterior(self, state: int) -> StatePosterior:
        """Computed on demand from the root down; costs one fork per state on the path."""
        if state in self._terminals:
            return StatePosterior(Estimate(self._terminals[state], 0.), {})
        outside = self._outside(state)
        value, _ = _summarize(self._values, outside * self._up[state], False)
        actions = {a: _summarize(self._values, prior * self._action_up[a], False)[0]
                   for a, prior in self._priors(state, outside).items()} if self._states[state].actions else {}
        return StatePosterior(value, actions)

    def to_tree(self) -> Tree:
        """The same tree for `infer_grid_posterior`, with state IDs kept and actions without an outcome left out."""
        nodes = []
        for state in self._states:
            evaluation = Evaluation(state.evaluation.value, tuple(self._actions[a].logit for a in state.actions),
                                    state.evaluation.value_logit, state.evaluation.exact_terminal)
            actions = tuple(ActionNode(*self._actions[a].children, sampled=self._actions[a].sampled)
                            for a in state.actions)
            nodes.append(Node(evaluation=evaluation, actions=actions))
        return Tree(tuple(nodes))
