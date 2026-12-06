# Combat environment

The rules of a fight, independent of any agent. The simulator itself is `../lightspeed`.

- `public.hpp`: the fight as a player sees it. Legal moves, each named by what it chooses rather than where that sits (identical cards are one move), keys for "the same
  visible situation", and sampled worlds for what is hidden (draw order, future rolls), so a search cannot cheat.
- `combat_state.hpp`: build a fight from its saved `CombatState` JSON (pre-combat or any live turn). `starts.py` makes and varies pre-combat states.
- `state_store.hpp`: save and restore combat states independently of any network encoding.
- `scenarios/`: fixed fights for tests.

Turning a fight into network inputs is the network's job: `agents/combat/nn/features.hpp`.
