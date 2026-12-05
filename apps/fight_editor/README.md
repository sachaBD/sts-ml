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
`editor.html`. The server holds the open file, so seeds are never rounded by JavaScript.

The address bar holds the selected fight's values (`start_url.py`), e.g. `?encounter=CHAMP&hp=40&deck=BASH+*2,INFLAME`.
Opening such a link selects that fight, or adds it; fields a link leaves out come from the starter fight. **Browse…**
lists folders and `.jsonl` files on the server's machine, starting in this checkout's `runs/` (`--runs`).

**Build turn →** (`/turn?fight=N&moves=…`) plays the selected fight from its start: click hand cards (then a monster,
for targeted cards), potions and End turn; Undo and Reset step back. Moves are action bits as `combat_inspector`'s
`moves` takes them, forced moves left out. It runs `build/main/apps/fight_editor/fight_editor_step`
(`cmake --build build/main --target fight_editor_step`; `--step` for another binary).
