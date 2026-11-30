"""Put real simulator observations into the existing search tree."""
from .priors import DEFAULT_SHORTLIST, shortlist_policy
from .tree import DEFAULT_MAX_WORLDS, SearchTree, Step


def start_tree(root, *, max_worlds=DEFAULT_MAX_WORLDS, max_depth=8, sim_ref=None,
               shortlist=DEFAULT_SHORTLIST) -> SearchTree:
    value = float(root['value'])
    order, prior, logits, excluded = shortlist_policy(root['logits'], shortlist)
    labels = root.get('actions') or tuple(map(str, range(len(root['logits']))))
    return SearchTree(root.get('turn', 0), order, [labels[i] for i in order], value, prior, logits,
                      root.get('thinking') or (), 0., (None,) * len(order), excluded_mass=excluded,
                      state_key=root.get('key'), sim_ref=sim_ref, max_worlds=max_worlds, max_depth=max_depth)


def record_probe(tree: SearchTree, step: Step, *, value, chance, turn=0, actions=(), logits=(), thinking=(),
                 state_key=None, sim_ref=None, terminal=False, shortlist=DEFAULT_SHORTLIST) -> None:
    tree.add_spend(step.node_id)
    existing, is_cycle = tree.find_transposition(step.node_id, chance, step.world, state_key)
    if terminal or is_cycle or not len(logits):
        tree.add_child(step, chance, turn, value, 0., terminal=terminal)
    elif existing is not None:
        tree.link_existing(step, chance, value, existing)
    else:
        order, prior, retained_logits, excluded = shortlist_policy(logits, shortlist)
        tree.add_child(step, chance, turn, value, 0., order, [actions[i] for i in order],
                       prior, retained_logits, thinking, (None,) * len(order), excluded_mass=excluded,
                       state_key=state_key, sim_ref=sim_ref)
