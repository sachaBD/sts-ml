"""Run Bayesian grid inference for a JSON tree explorer request."""

from dataclasses import asdict
import time

from agents.search.voi.bayesian_grid import infer_grid_posterior
from agents.search.voi.bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree


def run_inference(request):
    def state(n):
        evaluation = None if n['value'] is None else Evaluation(float(n['value']), tuple(map(float, n['logits'])))
        if 'actions' not in n:
            return Node(tuple(n['children']), evaluation)
        actions = []
        for outcomes in n['actions']:
            if not outcomes:
                raise ValueError('an action needs at least one outcome')
            actions.append(ActionNode(outcomes=tuple((child, 1 / len(outcomes)) for child in outcomes)))
        return Node(evaluation=evaluation, actions=tuple(actions))

    tree = Tree(tuple(map(state, request['nodes'])))
    s = request['settings']
    settings = Settings(Noise(float(s['shared_sd']), float(s['node_sd'])), float(s['logit_gap_scale']),
                        float(s['gap_sd']))
    bins = int(s['bins'])
    start = time.perf_counter()
    posterior = infer_grid_posterior(tree, settings, value_bins=bins, bias_bins=bins, keep_distributions=True)
    distributions = posterior.distributions
    return {'seconds': time.perf_counter() - start, 'grid': distributions.values,
            'estimates': [asdict(e) | {'mass': mass} for e, mass in zip(posterior.states, distributions.states)],
            'actions': [[asdict(e) | {'mass': mass} for e, mass in zip(row, masses)]
                        for row, masses in zip(posterior.actions, distributions.actions)]}


def handle_request(request):
    try:
        return run_inference(request)
    except (ValueError, KeyError, TypeError, FloatingPointError) as error:
        return {'error': str(error)}
