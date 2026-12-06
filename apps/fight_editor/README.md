# Fight editor

Edit unified combat states (`environments/combat/combat_state.hpp`) in a browser: either a pre-combat fight start
(`turn: null`, full deck in `cards.draw`) or any live player turn (`turn >= 0`, explicit hand/draw/discard/exhaust,
player block/energy/statuses, and monster HP/block/intents/statuses). Cards show their portrait from the local game
install (`--game-jar`, default the Steam path under `/mnt/c`); nothing from the game is copied here.

```sh
.venv/bin/python -m apps.fight_editor [FIGHTS.jsonl]    # http://127.0.0.1:8750/
```

It opens and saves JSONL rows of `{fight_id, state}`. Save writes every row, keeps extra fields it does not edit,
refuses to replace a file unless confirmed, and refuses states the simulator could not build. Edits live in
`environments/combat/state_edits.py`; the server holds the open file so 64-bit seeds are never rounded by JavaScript.

For pre-combat states, the address bar holds the selected fight's values (`start_url.py`), e.g.
`?encounter=CHAMP&hp=40&deck=BASH+*2,INFLAME`, with `#turn` when viewing the Turn tab. **Browse…** lists folders and
`.jsonl` files on the server's machine, starting in this checkout's `runs/` (`--runs`).

The **Fight start** and **Turn** tabs share the same file bar, fight list, and underlying `state` object. The **Turn**
tab runs `build/main/apps/fight_editor/fight_editor_turn` (`cmake --build build/main --target fight_editor_turn`;
`--turn-builder` for another binary); **Reset to drawn** collapses a live state back to pre-combat.
