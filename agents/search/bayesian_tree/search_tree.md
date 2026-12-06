# Search Tree

State (s): All known game state to the player.

Node: A game state with a value estimate V(s) and policy logits l(s).Edge: An action, can be deterministic or chance.
Particle: Traversing a chance action is deterministic using the `game particle p`. There are `n_particle` parralel worlds per search.

Deterministic move:
s, a -> s' in all worlds.

## Tree Example
```
S_0 : V_0
 l_0_1: a_1 -> S_1 : V_1
  l_1_1: a_1_1* -> S_1_1_p1 : V_1_1_p1
  l_1_1: a_1_1* -> S_1_1_p2 : V_1_1_p2
 l_0_2: a_2 -> S_2: V_2
```
* - chance edge
This symbology needs some work.
