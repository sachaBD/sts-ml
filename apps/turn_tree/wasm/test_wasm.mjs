// Smoke check for turn_tree_json: open a set turn, step it in two worlds, replay a step.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const createTurnTree = createRequire(import.meta.url)(process.argv[2] ?? path.join(repo, 'build/turn-tree-wasm/turn_tree.js'));

const mod = await createTurnTree();
mod.predictTokens = async (_tokens, _count, _width, actions) => Float32Array.from({ length: actions + 1 }, (_, i) => i ? i : 0.25);
const call = async (cmd) => {
  const out = JSON.parse(await mod.ccall('turn_tree_json', 'string', ['string'], [JSON.stringify(cmd)], { async: true }));
  if (out.error) throw new Error(out.error);
  return out;
};

const base = {
  seed: 0, ascension: 0, act: 1, floor: 1, encounter: 2, cur_room: 4, last_room: 8, burning_elite_buff: -1,
  hp: 80, max_hp: 80, gold: 99,
  misc_rng: { counter: 0, seed0: 1, seed1: 2 }, potion_rng: { counter: 0, seed0: 3, seed1: 4 },
  potion_capacity: 2, potions: [1, 1], relics: [], bottled: [-1, -1, -1],
  draw: [...Array(5).fill({ id: 321, upgraded: false, misc: 0 }),
         ...Array(4).fill({ id: 104, upgraded: false, misc: 0 }),
         { id: 25, upgraded: false, misc: 0 }],
};
const withSeed = obj => JSON.stringify(obj).replace('"seed":0', '"seed":9007199254740999');

await call({ op: 'init', encoding: 'inventory_v1' });

const root = await call({ op: 'open', state_json: withSeed(base) });
assert.equal(root.value, 0.25);
assert.equal(root.logits.length, root.view.legal.length);

const live = {
  ...base, turn: 0, hp: 33, max_hp: 80, block: 0, energy: 3, statuses: {},
  hand: [{ id: 25, upgraded: false }], draw: [{ id: 321, upgraded: false }], discard: [], exhaust: [],
  monsters: root.view.monsters.map(m => ({ hp: m.hp, max_hp: m.max_hp, block: 0, intent: m.intent, statuses: {} })),
};
const set = await call({ op: 'open', state_json: withSeed(live) });
assert.equal(set.view.player.hp, 33);

const end = set.view.legal.find(m => m.type === 'end_turn').bits;
const own = await call({ op: 'step', node: 0, bits: end, world: 0 });
const other = await call({ op: 'step', node: 0, bits: end, world: 1 });
const again = await call({ op: 'step', node: 0, bits: end, world: 1 });
assert.equal(own.id, 1);
assert.equal(other.observation, again.observation);
assert.equal(own.view.turn, 1);
await assert.rejects(call({ op: 'step', node: 0, bits: 12345, world: 0 }), /illegal/);
console.log('turn tree WASM OK');
