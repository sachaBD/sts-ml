"""Transport-neutral decision inspection for native Python and the browser worker."""
from math import isfinite

from agents.combat.search.voi.scorer import DEFAULT_SCORER
from agents.combat.search.voi.table import (
    Belief, DEFAULT_INITIAL_SD_CAP, DEFAULT_PRIOR_SCALE, DEFAULT_PROBE_SD, DEFAULT_SHORTLIST,
    adaptive_belief,
)

from .decision import action_labels, decision_probes


DEFAULT_SETTINGS = dict(price=.0005, budget=12, shortlist=DEFAULT_SHORTLIST,
                        probe_sd=DEFAULT_PROBE_SD, prior_scale=DEFAULT_PRIOR_SCALE,
                        initial_sd_cap=DEFAULT_INITIAL_SD_CAP, uncertainty='fixed', scorer_mode='cold')


def parse_thinking_override(raw):
    if raw is None or raw == '':
        return None
    val = float(raw)
    if not (isfinite(val) and 0 <= val <= .5):
        raise ValueError('Invalid thinking override')
    return val


def settings(data):
    price = float(data['price'])
    budget = int(data['budget'])
    shortlist = int(data['shortlist'])
    probe_sd = float(data['probe_sd'])
    prior_scale = float(data['prior_scale'])
    cap = float(data['initial_sd_cap'])
    mode = data['uncertainty']
    scorer_mode = data.get('scorer_mode', 'learned')
    thinking_override = parse_thinking_override(data.get('thinking_override'))
    if not (isfinite(price) and price >= 0 and 0 <= budget <= 256 and 1 <= shortlist <= 40
            and 0 < probe_sd <= 1 and 0 <= prior_scale <= 1 and 0 <= cap <= .5
            and mode in ('fixed', 'adaptive') and scorer_mode in ('learned', 'cold')):
        raise ValueError('Invalid replay settings')
    return dict(price=price, budget=budget, shortlist=shortlist, probe_sd=probe_sd,
                prior_scale=prior_scale, initial_sd_cap=cap, uncertainty=mode,
                scorer_mode=scorer_mode, thinking_override=thinking_override)


def search_options(config):
    options = dict(config)
    factory = adaptive_belief if options.pop('uncertainty') == 'adaptive' else Belief
    scorer_mode = options.pop('scorer_mode', 'learned')
    sts_scorer = options.pop('scorer', DEFAULT_SCORER)
    scorer = sts_scorer if scorer_mode == 'learned' and sts_scorer is not None else DEFAULT_SCORER
    return dict(belief_factory=factory, scorer=scorer, **options)


def inspect(root, raw_settings=None, *, checkpoint, backend, detail='summary'):
    """Yield probe commands and return a versioned report; never yield a play command."""
    if detail not in ('summary', 'full'):
        raise ValueError('Expected detail="summary" or "full"')
    if 'win' in root:
        raise ValueError('No decision: fight has ended')
    config = settings({**DEFAULT_SETTINGS, **(raw_settings or {})})
    replay, move, requests = yield from decision_probes(root, trace=detail == 'full', **search_options(config))
    frames = replay.pop('frames')
    final = frames[-1]['state']
    labels = action_labels(root['actions'])
    actions = [dict(id=i, label=label, prior=final['prior'][label],
                    q=final['root_q'].get(label), sd=final['sd'].get(label))
               for i, label in enumerate(labels)]
    report = dict(schema_version=1, backend=backend, checkpoint=checkpoint, settings=config,
                  observation_key=root['key'], recommended_action=move, actions=actions,
                  root_value=final['root_value'], probes=final['spent'], network_requests=requests,
                  **replay)
    if detail == 'full':
        report['frames'] = frames
    return report
