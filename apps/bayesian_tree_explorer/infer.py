"""Run Bayesian tree inference for a JSON tree explorer request: the grid backup or its Gaussian approximation."""

from dataclasses import asdict
import time

from agents.search.bayesian_tree.bayesian_grid import infer_grid_posterior
from agents.search.bayesian_tree.bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree


def run_inference(request):
    def state(n):
        evaluation = None if n['value'] is None else Evaluation(float(n['value']), tuple(map(float, n['logits'])),
                                                             exact_terminal=n.get('exact_terminal', False))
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
    noise = Noise(shared_sd, node_sd, float(s['chance_correlation']), float(s['deterministic_correlation']))
    settings = Settings(noise, gap_scale, gap_sd)
    bins = int(s['bins'])
    start = time.perf_counter()
    solver = s.get('solver', 'grid')
    if solver == 'gaussian':
        # Imported here: it needs SciPy, which the browser build loads only for this solver.
        from agents.search.bayesian_tree.bayesian_gaussian import infer_gaussian_posterior
        posterior = infer_gaussian_posterior(tree, settings, keep_distributions=True, value_bins=bins)
    elif solver == 'grid':
        posterior = infer_grid_posterior(tree, settings, value_bins=bins, bias_bins=bins, keep_distributions=True)
    else:
        raise ValueError(f'unknown solver {solver!r}')
    distributions = posterior.distributions
    return {'seconds': time.perf_counter() - start, 'grid': distributions.values, 'log_odds': distributions.log_odds,
            'estimates': [asdict(e) | {'mass': mass} for e, mass in zip(posterior.states, distributions.states)],
            'actions': [[asdict(e) | {'mass': mass, 'world_sd': sd} for e, mass, sd in zip(row, masses, spreads)]
                        for row, masses, spreads in zip(posterior.actions, distributions.actions, posterior.action_world_sd)]}


def handle_request(request):
    try:
        return run_inference(request)
    except (ValueError, KeyError, TypeError, FloatingPointError) as error:
        return {'error': str(error)}
