"""Run Bayesian grid inference for a JSON tree explorer request."""

from dataclasses import asdict
import time

from agents.search.bayesian_tree.bayesian_grid import infer_grid_posterior
from agents.search.bayesian_tree.bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree


def run_inference(request):
    def state(n):
        value_logit = None if n.get('value_logit') is None else float(n['value_logit'])
        evaluation = None if n['value'] is None else Evaluation(
            float(n['value']), tuple(map(float, n['logits'])),
            value_logit=value_logit, exact_terminal=bool(n.get('exact_terminal', False)),
        )
        if 'actions' not in n:
            return Node(tuple(n['children']), evaluation)
        children = n['actions']
        sampled = n.get('sampled', [len(outcomes) > 1 for outcomes in children])
        if len(sampled) != len(children):
            raise ValueError('expected one sampled flag per action')
        return Node(evaluation=evaluation, actions=tuple(ActionNode(*outcomes, sampled=flag)
                                                        for outcomes, flag in zip(children, sampled)))

    tree = Tree(tuple(map(state, request['nodes'])))
    s = request['settings']
    # Preserve the editor's saved settings in probability-point units at p = 0.5.
    shared_sd, node_sd, gap_scale, gap_sd = (4 * float(s[key]) for key in
                                           ('shared_sd', 'node_sd', 'logit_gap_scale', 'gap_sd'))
    world_sd = float(s.get('world_sd', Settings.world_sd))
    settings = Settings(Noise(shared_sd, node_sd), gap_scale, gap_sd, world_sd=world_sd)
    bins = int(s['bins'])
    start = time.perf_counter()
    posterior = infer_grid_posterior(tree, settings, value_bins=bins, bias_bins=bins, keep_distributions=True)
    distributions = posterior.distributions
    return {'seconds': time.perf_counter() - start, 'grid': distributions.values, 'log_odds': distributions.log_odds,
            'estimates': [None if e is None else asdict(e) | {'mass': mass}
                          for e, mass in zip(posterior.states, distributions.states)],
            'actions': [[None if e is None else asdict(e) | {'mass': mass, 'world_sd': sd}
                         for e, mass, sd in zip(row, masses, spreads)]
                        for row, masses, spreads in zip(posterior.actions, distributions.actions, posterior.action_world_sd)]}


def handle_request(request):
    try:
        return run_inference(request)
    except (ValueError, KeyError, TypeError, FloatingPointError) as error:
        return {'error': str(error)}
