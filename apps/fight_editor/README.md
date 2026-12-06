# Fight editor

Edit fight starts in a browser: the encounter, the Ironclad's HP, gold, seed, deck (add, remove, upgrade, bottle),
relics and potions, as the fight stands before any card is drawn or relic triggers. Cards show their portrait from
the local game install (`--game-jar`, default the Steam path under `/mnt/c`); nothing from the game is copied here.

```sh
.venv/bin/python -m apps.fight_editor [FIGHTS.jsonl]    # http://127.0.0.1:8750/
```

It opens and saves the fights files the rest of the repo reads: JSONL rows of `{fight_id, state}`, with `state`
as `environments/combat/combat_state.hpp` builds it (either pre-combat with `turn` omitted, or a live player turn with
`turn >= 0`). Save writes every row, keeps fields it does not edit, refuses to replace a file unless confirmed, and
refuses states the simulator could not build.

Edits live in `environments/combat/start_edits.py`; a new kind of edit is one function there and one control in
`editor.js`. The server holds the open file, so seeds are never rounded by JavaScript.

For pre-combat states, the address bar holds the selected fight's values (`start_url.py`), e.g.
`?encounter=CHAMP&hp=40&deck=BASH+*2,INFLAME`, with `#turn` when viewing the Turn tab. Opening such a link selects that
fight, or adds it; fields a link leaves out come from the starter fight. **Browse…** lists folders and `.jsonl` files
on the server's machine, starting in this checkout's `runs/` (`--runs`).

The **Fight start** and **Turn** tabs share the same file bar, fight list, and underlying `state` object. The **Turn**
tab runs `build/main/apps/fight_editor/fight_editor_turn` (`cmake --build build/main --target fight_editor_turn`;
`--turn-builder` for another binary); **Reset to drawn** collapses a live state back to pre-combat.
