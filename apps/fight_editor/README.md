# Fight editor

Edit fight starts in a browser: the encounter, the Ironclad's HP, gold, seed, deck (add, remove, upgrade, bottle),
relics and potions, as the fight stands before any card is drawn or relic triggers. Cards show their portrait from
the local game install (`--game-jar`, default the Steam path under `/mnt/c`); nothing from the game is copied here.

```sh
.venv/bin/python -m apps.fight_editor [FIGHTS.jsonl]    # http://127.0.0.1:8750/
```

It opens and saves the fights files the rest of the repo reads: JSONL rows of `{fight_id, start}`, with `start`
as `environments/combat/fight_start.hpp` builds it. Save writes every row, keeps fields it does not edit, refuses to
replace a file unless confirmed, and refuses starts the simulator could not build.

Edits live in `environments/combat/start_edits.py`; a new kind of edit is one function there and one control in
`editor.js`. The server holds the open file, so seeds are never rounded by JavaScript.

The address bar holds the selected fight's values (`start_url.py`), e.g. `?encounter=CHAMP&hp=40&deck=BASH+*2,INFLAME`,
with `#turn` when viewing the Turn tab. Opening such a link selects that fight, or adds it; fields a link leaves out
come from the starter fight. **Browse…** lists folders and `.jsonl` files on the server's machine, starting in this
checkout's `runs/` (`--runs`).

The **Fight start** and **Turn** tabs share the same file bar and fight list. The **Turn** tab sets up a player turn on
the selected fight: the fight's first turn as drawn, then edited — turn number, the Ironclad's HP, block, energy and
statuses, the cards in hand, draw pile (top first), discard and exhaust, and each monster's HP, block, intent and
statuses. Editing the fight start keeps any custom turn synchronized (HP, deck cards, bottled cards, relic effects, and
encounter monsters). The turn is kept on the fight's row as `turn` (`environments/combat/turn_state.hpp`) and saved
with the file; **Reset to drawn** drops it. The tab runs `build/main/apps/fight_editor/fight_editor_turn`
(`cmake --build build/main --target fight_editor_turn`; `--turn-builder` for another binary).
