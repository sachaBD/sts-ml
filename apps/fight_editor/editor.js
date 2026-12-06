'use strict';

const KINDS = ['attack', 'skill', 'power', 'status', 'curse'];
const COLORS = {
  Ironclad: ['red', 'colorless', 'curse', 'status'],
  Red: ['red'],
  Colorless: ['colorless'],
  'Curse & status': ['curse', 'status'],
  'All characters': null,
};
const PILES = {hand: 'Hand', draw: 'Draw pile (top first)', discard: 'Discard', exhaust: 'Exhaust'};

// A card name without the character color the simulator appends to shared names (STRIKE_RED → Strike).
const cardName = name => pretty(name.replace(/_(RED|GREEN|BLUE|PURPLE)$/, ''));
const pretty = name => name.toLowerCase().split('_').map(w => w[0].toUpperCase() + w.slice(1)).join(' ');
const $ = id => document.getElementById(id);
const absent = nodes => nodes.filter(n => n != null);

// Builds DOM nodes; text is never parsed as HTML.
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'class') node.className = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (value !== false && value != null) node[key] = value;
  }
  node.append(...absent(children.flat()));
  return node;
}

function status(text, error = false) {
  $('status').textContent = text;
  $('status').className = error ? 'error' : '';
}

async function call(url, body) {
  const response = await fetch(url, body === undefined ? {} : {method: 'POST', body: JSON.stringify(body)});
  const value = await response.json();
  if (!response.ok) throw Object.assign(new Error(value.error), {code: response.status});
  return value;
}

function select(names, value, onchange, skipFirst = false) {
  return h('select', {onchange},
    names.map((name, i) => (skipFirst && i === 0) ? null : h('option', {value: i, selected: i === value}, pretty(name))));
}

function number(label, value, onchange) {
  return h('label', {}, label, h('input', {type: 'number', value, onchange: e => onchange(+e.target.value)}));
}

// A name typed into a datalist input, resolved to its catalog index.
function picker(listId, names, placeholder, onpick) {
  const input = h('input', {placeholder});
  input.setAttribute('list', listId);
  const pick = () => {
    const index = names.findIndex(n => pretty(n) === input.value || n === input.value);
    if (index < 0) return status(`unknown: ${input.value}`, true);
    onpick(index);
    input.value = '';
    input.focus();
  };
  input.addEventListener('keydown', e => e.key === 'Enter' && pick());
  return h('div', {class: 'row'}, input, h('button', {onclick: pick}, 'Add'));
}

// A card as the game shows it: portrait over its name, bordered by its kind.
function cardFace(name, upgraded, props = {}, ...below) {
  const art = catalog.card_art[name];
  return h('div', {
    ...props,
    class: `playing-card${upgraded ? ' upgraded' : ''} ${props.class ?? ''}`,
    dataset: {kind: art?.kind ?? ''},
  },
    h('div', {class: 'art'}, art ? h('img', {src: `/art/cards/${name}.png`, alt: '', loading: 'lazy'}) : null),
    h('div', {class: 'name'}, cardName(name) + (upgraded ? '+' : '')),
    ...below);
}

// Built once and kept across renders so search, filters, and scroll survive edits and tab switches.
function buildCardPicker(onAdd, ...extra) {
  const search = h('input', {type: 'search', placeholder: 'search cards…'});
  const color = h('select', {}, Object.keys(COLORS).map(c => h('option', {value: c}, c)));
  const upgraded = h('input', {type: 'checkbox'});
  const grid = h('div', {class: 'picker-grid'});
  const add = name => onAdd(name, upgraded.checked);
  const rank = name => KINDS.indexOf(catalog.card_art[name]?.kind);
  const faces = catalog.cards.slice(1)
    .sort((a, b) => rank(a) - rank(b) || cardName(a).localeCompare(cardName(b)))
    .map(name => ({name, node: cardFace(name, false, {onclick: () => add(name)})}));
  grid.append(...faces.map(f => f.node));
  const filter = () => {
    const query = search.value.trim().toLowerCase(), colors = COLORS[color.value];
    for (const f of faces) {
      const art = catalog.card_art[f.name];
      f.node.hidden = !cardName(f.name).toLowerCase().includes(query) || Boolean(colors && art && !colors.includes(art.color));
    }
  };
  search.addEventListener('input', filter);
  search.addEventListener('keydown', e => {
    const first = faces.find(f => !f.node.hidden);
    if (e.key === 'Enter' && first) add(first.name);
  });
  color.addEventListener('change', filter);
  upgraded.addEventListener('change', () => grid.classList.toggle('upgraded', upgraded.checked));
  filter();
  return h('div', {class: 'picker'},
    h('h3', {}, 'Add card ', h('span', {class: 'muted'}, 'click to add')),
    h('div', {class: 'row'}, search),
    h('div', {class: 'row'}, color,
      h('label', {style: 'display:flex;gap:4px;align-items:center'}, upgraded, 'upgraded'),
      ...extra),
    grid);
}

// Application state: one document, one selected fight, one active tab ('start' | 'turn'), and the selected fight's
// built turn (loaded lazily when on the Turn tab and invalidated whenever the fight or its start changes).
let catalog, doc, selected = 0, tab = 'start';
let built = null, turnError = null, turnLoading = false, turnReq = 0;
let cardPicker, addTo, browsing;

function invalidateTurn() {
  turnReq += 1;
  built = null;
  turnError = null;
  turnLoading = false;
}

async function updateDoc(url, body, {reselect} = {}) {
  try {
    doc = await call(url, body);
    if (reselect !== undefined) selected = reselect;
    selected = Math.min(selected, Math.max(0, doc.fights.length - 1));
    invalidateTurn();
    render();
    if (tab === 'turn' && doc.fights[selected]) loadTurn();
    return true;
  } catch (e) {
    status(e.message, true);
    return false;
  }
}

const editStart = (op, args) => updateDoc('/api/edit', {fight: selected, op, args});
const editFights = (op, args = {}, opts) => updateDoc('/api/fights', {op, args}, opts);

// Rebuilds the selected fight's turn on the server: its saved turn, a proposed `turn`, or after reset the drawn turn.
async function loadTurn(args = {}) {
  const f = doc?.fights[selected];
  if (!f || f.problems.length) {
    invalidateTurn();
    render();
    return;
  }
  const req = ++turnReq;
  const target = selected;
  turnLoading = true;
  turnError = null;
  render();
  try {
    const reply = await call('/api/turn', {fight: target, ...args});
    if (req !== turnReq || target !== selected) return;
    built = reply;
    turnLoading = false;
    doc.dirty = reply.dirty;
    if (reply.saved_turn) doc.fights[target].turn = reply.turn;
    else delete doc.fights[target].turn;
    render();
  } catch (e) {
    if (req !== turnReq || target !== selected) return;
    turnLoading = false;
    if (!args.turn) built = null;
    turnError = e.message;
    status(e.message, true);
    render();
  }
}

function editTurn(change) {
  if (!built) return;
  const turn = structuredClone(built.turn);
  change(turn);
  loadTurn({turn});
}

function resetTurn() {
  if (!doc?.fights[selected]) return;
  if (!confirm('Drop this custom turn and start from the first turn as drawn?')) return;
  loadTurn({reset: true});
}

function selectFight(index) {
  if (index === selected && (tab === 'start' || built || turnLoading)) return;
  selected = Math.min(Math.max(0, index), Math.max(0, doc.fights.length - 1));
  invalidateTurn();
  render();
  if (tab === 'turn') loadTurn();
}

function setTab(next) {
  if (next === tab) return;
  tab = next;
  render();
  if (tab === 'turn' && !built && !turnLoading) loadTurn();
}

function renderList() {
  $('fights').replaceChildren(...doc.fights.map((f, i) => h('li', {
    class: [i === selected ? 'selected' : '', f.problems.length ? 'invalid' : ''].join(' ').trim(),
    title: f.fight_id,
    onclick: () => selectFight(i),
  },
    h('div', {class: 'fight-row'},
      h('span', {class: 'fight-name'}, f.fight_id),
      f.turn ? h('span', {class: 'badge', title: 'has custom turn'}, 'turn') : null),
    h('span', {class: 'enc'}, `${pretty(catalog.encounters[f.start.encounter] ?? '?')} · floor ${f.start.floor}`))));
}

function renderWorkspaceBar(f) {
  $('workspace-bar').hidden = !f;
  if (!f) return;
  $('tab-start').setAttribute('aria-selected', String(tab === 'start'));
  $('tab-turn').setAttribute('aria-selected', String(tab === 'turn'));
  $('tab-start').replaceChildren('Fight start', f.problems.length ? h('span', {class: 'badge bad'}, f.problems.length) : null);
  $('tab-turn').replaceChildren('Turn', f.turn ? h('span', {class: 'badge accent'}, 'custom') : null);
  const actions = [];
  if (tab === 'turn') {
    const label = f.problems.length ? 'fix fight start first' : (f.turn ? 'custom turn saved' : 'first turn as drawn');
    actions.push(
      h('span', {class: 'muted'}, label),
      h('button', {
        disabled: !f.turn,
        title: 'drop the saved turn: the first turn as drawn',
        onclick: resetTurn,
      }, 'Reset to drawn'),
    );
  }
  $('workspace-actions').replaceChildren(...actions);
}

function renderStart(f) {
  const s = f.start;
  const problems = f.problems.length ? h('div', {class: 'card wide problems'},
    h('h2', {}, 'Cannot save'),
    h('ul', {}, f.problems.map(p => h('li', {}, p)))) : null;

  const turnNotice = f.turn ? h('div', {class: 'card wide notice'},
    h('span', {}, 'This fight has a custom turn. Start edits to encounter, deck, relics, or HP will not replace it unless reset.'),
    h('div', {class: 'actions'},
      h('button', {onclick: () => setTab('turn')}, 'Edit turn'),
      h('button', {disabled: Boolean(f.problems.length), onclick: resetTurn}, 'Reset to drawn'))) : null;

  const fight = h('div', {class: 'card'}, h('h2', {}, 'Fight'),
    h('div', {class: 'fields'},
      h('label', {}, 'fight_id', h('input', {
        value: f.fight_id,
        onchange: e => editFights('rename', {fight: selected, fight_id: e.target.value}),
      })),
      h('label', {}, 'encounter', select(catalog.encounters, s.encounter,
        e => editStart('set_field', {field: 'encounter', value: +e.target.value}), true)),
      number('act', s.act, v => editStart('set_field', {field: 'act', value: v})),
      number('floor', s.floor, v => editStart('set_field', {field: 'floor', value: v})),
      number('ascension', s.ascension, v => editStart('set_field', {field: 'ascension', value: v})),
      h('label', {}, 'room', select(catalog.rooms, s.cur_room,
        e => editStart('set_field', {field: 'cur_room', value: +e.target.value}))),
      h('label', {}, 'last room', select(catalog.rooms, s.last_room,
        e => editStart('set_field', {field: 'last_room', value: +e.target.value}))),
      number('burning elite buff (-1 none)', s.burning_elite_buff,
        v => editStart('set_field', {field: 'burning_elite_buff', value: v}))));

  const seed = h('input', {value: s.seed});
  const player = h('div', {class: 'card'}, h('h2', {}, 'Ironclad'),
    h('div', {class: 'fields'},
      number('hp', s.hp, v => editStart('set_field', {field: 'hp', value: v})),
      number('max hp', s.max_hp, v => editStart('set_field', {field: 'max_hp', value: v})),
      number('gold', s.gold, v => editStart('set_field', {field: 'gold', value: v}))),
    h('div', {class: 'row'}, h('span', {class: 'muted'}, 'seed'), seed,
      h('button', {onclick: () => editStart('reseed', {seed: seed.value})}, 'Set'),
      h('button', {onclick: () => editStart('reseed', {seed: String(Math.floor(Math.random() * 2 ** 53))})}, 'Random')));

  const relics = h('div', {class: 'card'}, h('h2', {}, 'Relics', h('span', {}, s.relics.length)),
    h('div', {class: 'chips'}, s.relics.map((r, i) => h('span', {class: 'chip', title: 'data: relic counter'},
      pretty(catalog.relics[r.id] ?? '?'),
      h('input', {type: 'number', value: r.data, onchange: e => editStart('set_relic_data', {index: i, data: +e.target.value})}),
      h('button', {class: 'x', title: 'remove', onclick: () => editStart('remove_relic', {index: i})}, '×')))),
    picker('relic-names', catalog.relics, 'add relic…', id => editStart('add_relic', {id})));

  const potions = h('div', {class: 'card'}, h('h2', {}, 'Potions'),
    h('div', {class: 'slots'}, s.potions.map((p, i) =>
      select(catalog.potions, p, e => editStart('set_potion', {slot: i, id: +e.target.value}), true))),
    h('div', {class: 'row'}, h('span', {class: 'muted'}, 'slots'),
      h('input', {
        type: 'number', min: 0, max: 5, value: s.potion_capacity, style: 'width:60px',
        onchange: e => editStart('set_potion_capacity', {capacity: +e.target.value}),
      })));

  const deck = h('div', {class: 'card wide'}, h('h2', {}, 'Deck'),
    h('div', {class: 'cards-layout'}, cardPicker,
      h('div', {}, h('h3', {}, 'Current deck ', h('span', {class: 'muted'}, `${s.deck.length} cards`)),
        h('div', {class: 'deck'}, s.deck.map((c, i) => {
          const bottled = s.bottled.includes(i);
          return cardFace(catalog.cards[c.id] ?? '?', c.upgraded, {class: bottled ? 'bottled' : ''},
            h('div', {class: 'controls'},
              h('button', {
                class: `toggle${c.upgraded ? ' on' : ''}`,
                dataset: {tip: c.upgraded ? 'upgraded' : 'upgrade'},
                onclick: () => editStart('set_card', {index: i, upgraded: !c.upgraded, misc: c.misc}),
              }, '+'),
              h('button', {
                class: `toggle bottle${bottled ? ' on' : ''}`,
                dataset: {tip: bottled ? 'bottled' : 'bottle'},
                onclick: () => editStart('set_bottled', {index: i, bottled: !bottled}),
              }, 'B'),
              c.misc ? h('span', {class: 'muted', dataset: {tip: 'misc'}}, c.misc) : null,
              h('button', {class: 'x', dataset: {tip: 'remove'}, onclick: () => editStart('remove_card', {index: i})}, '×')));
        })))));

  const raw = h('details', {class: 'card wide'}, h('summary', {class: 'muted'}, 'start JSON'),
    h('pre', {}, JSON.stringify(s, null, 1)));

  return absent([problems, turnNotice, fight, player, relics, potions, deck, raw]);
}

function statusesEditor(listId, map, onset) {
  const add = h('input', {placeholder: 'add status…'});
  add.setAttribute('list', listId);
  const pick = () => {
    const name = add.value.trim().toUpperCase().replaceAll(' ', '_');
    if (name) onset(name, map[name] ?? 1);
  };
  add.addEventListener('keydown', e => e.key === 'Enter' && pick());
  return h('div', {},
    h('div', {class: 'chips', style: 'margin-top:10px'}, Object.entries(map).map(([name, amount]) => h('span', {class: 'chip'},
      pretty(name),
      h('input', {type: 'number', value: amount, onchange: e => onset(name, +e.target.value)}),
      h('button', {class: 'x', title: 'remove', onclick: () => onset(name, 0)}, '×')))),
    h('div', {class: 'row'}, add, h('button', {onclick: pick}, 'Add')));
}

const setStatus = (map, name, amount) => amount ? (map[name] = amount) : delete map[name];

function renderTurnPlayer(t) {
  const p = t.player;
  const set = field => v => editTurn(u => u.player[field] = v);
  return h('div', {class: 'card'}, h('h2', {}, 'Ironclad'),
    h('div', {class: 'fields'},
      number('turn (0 = first)', t.turn, v => editTurn(u => u.turn = v)),
      number('hp', p.hp, set('hp')),
      number('max hp', p.max_hp, set('max_hp')),
      number('block', p.block, set('block')),
      number('energy', p.energy, set('energy'))),
    statusesEditor('player-statuses', p.statuses, (name, amount) => editTurn(u => setStatus(u.player.statuses, name, amount))));
}

function renderTurnMonster(m, i) {
  const seen = built.view.monsters[i];
  if (!seen.alive) {
    return h('div', {class: 'card monster dead'}, h('h2', {}, pretty(seen.id)), h('span', {class: 'muted'}, 'dead'));
  }
  const set = field => v => editTurn(u => u.monsters[i][field] = v);
  const moves = built.intents[i].includes(m.intent) ? built.intents[i] : [m.intent, ...built.intents[i]];
  const hit = seen.intent_damage != null ? `attacks for ${seen.intent_damage}${seen.intent_hits > 1 ? ` × ${seen.intent_hits}` : ''}` : '';
  return h('div', {class: 'card monster'}, h('h2', {}, pretty(seen.id), h('span', {}, `monster ${i}`)),
    h('div', {class: 'fields'},
      number('hp', m.hp, set('hp')),
      number('max hp', m.max_hp, set('max_hp')),
      number('block', m.block, set('block')),
      h('label', {}, 'intent', h('select', {onchange: e => editTurn(u => u.monsters[i].intent = e.target.value)},
        moves.map(move => h('option', {value: move, selected: move === m.intent}, pretty(move)))))),
    hit ? h('div', {class: 'intent muted'}, hit) : null,
    statusesEditor('monster-statuses', m.statuses, (name, amount) => editTurn(u => setStatus(u.monsters[i].statuses, name, amount))));
}

function renderPile(t, pile) {
  const cards = t[pile], order = Object.keys(PILES), at = order.indexOf(pile);
  const button = (label, tip, enabled, change) =>
    h('button', {class: 'toggle', dataset: {tip}, disabled: !enabled, onclick: () => editTurn(change)}, label);
  const toPile = (i, to) => u => u[to].push(...u[pile].splice(i, 1));
  const swap = (i, j) => u => u[pile].splice(j, 0, ...u[pile].splice(i, 1));
  return h('div', {class: 'pile'},
    h('h3', {}, PILES[pile], ' ', h('span', {class: 'muted'}, `${cards.length} cards`)),
    h('div', {class: 'deck'}, cards.map((c, i) => cardFace(catalog.cards[c.id] ?? '?', c.upgraded, {},
      h('button', {class: 'x remove', title: 'remove', onclick: () => editTurn(u => u[pile].splice(i, 1))}, '×'),
      h('div', {class: 'controls'},
        h('button', {
          class: `toggle${c.upgraded ? ' on' : ''}`,
          dataset: {tip: c.upgraded ? 'upgraded' : 'upgrade'},
          onclick: () => editTurn(u => u[pile][i].upgraded = !c.upgraded),
        }, '+'),
        button('v', `to ${order[at + 1] ?? ''}`, at + 1 < order.length, toPile(i, order[at + 1])),
        button('^', `to ${order[at - 1] ?? ''}`, at > 0, toPile(i, order[at - 1])),
        button('<', 'move left', i > 0, swap(i, i - 1)),
        button('>', 'move right', i + 1 < cards.length, swap(i, i + 1)))))));
}

function renderTurn(f) {
  if (f.problems.length) {
    return [h('div', {class: 'card wide problems'},
      h('h2', {}, 'Cannot build turn'),
      h('ul', {}, f.problems.map(p => h('li', {}, p))),
      h('div', {class: 'row'}, h('button', {onclick: () => setTab('start')}, 'Fix in Fight start')))];
  }
  if (!built) {
    if (turnLoading) return [h('div', {class: 'empty'}, 'Building turn…')];
    return [h('div', {class: 'card wide problems'},
      h('h2', {}, 'Could not build turn'),
      h('div', {}, turnError ?? 'Reset to drawn, or edit the fight start.'),
      h('div', {class: 'row'},
        f.turn ? h('button', {onclick: resetTurn}, 'Reset to drawn') : null,
        h('button', {onclick: () => setTab('start')}, 'Edit fight start')))];
  }
  const t = built.turn;
  const errorCard = turnError ? h('div', {class: 'card wide problems'}, h('h2', {}, 'Turn edit rejected'), h('div', {}, turnError)) : null;
  const piles = h('div', {class: 'card wide'}, h('h2', {}, 'Cards'),
    h('div', {class: 'cards-layout'}, cardPicker, h('div', {}, Object.keys(PILES).map(pile => renderPile(t, pile)))));
  const raw = h('details', {class: 'card wide'}, h('summary', {class: 'muted'}, 'turn JSON'),
    h('pre', {}, JSON.stringify(t, null, 1)));
  $('player-statuses').replaceChildren(...built.statuses.player.map(n => h('option', {value: pretty(n)})));
  $('monster-statuses').replaceChildren(...built.statuses.monster.map(n => h('option', {value: pretty(n)})));
  return absent([errorCard, renderTurnPlayer(t), ...t.monsters.map(renderTurnMonster), piles, raw]);
}

function render() {
  if (!$('path').matches(':focus')) $('path').value = doc.path;
  if (!turnError) status(doc.dirty ? 'unsaved changes' : (doc.path ? 'saved' : ''));
  renderList();
  const f = doc.fights[selected];
  renderWorkspaceBar(f);
  addTo.hidden = tab !== 'turn';
  const grid = cardPicker.querySelector('.picker-grid'), scroll = grid.scrollTop;
  const nodes = !f ? [h('div', {class: 'empty'}, 'No fights in this file.')]
                   : (tab === 'turn' ? renderTurn(f) : renderStart(f));
  $('pane').replaceChildren(...nodes);
  grid.scrollTop = scroll;
  const query = f?.query ? `?${f.query}` : '';
  const hash = tab === 'turn' ? '#turn' : '';
  history.replaceState(null, '', `/${query}${hash}`);
}

async function save() {
  const path = $('path').value.trim();
  if (!path) return status('enter a path to save to', true);
  try {
    doc = await call('/api/save', {path});
  } catch (e) {
    if (e.code !== 409) return status(e.message, true);
    if (!confirm(`${path} exists. Replace it?`)) return;
    try {
      doc = await call('/api/save', {path, overwrite: true});
    } catch (err) {
      return status(err.message, true);
    }
  }
  turnError = null;
  render();
}

const guard = () => !doc.dirty || confirm('Discard unsaved changes?');

async function openFile(path) {
  if (!guard() || !await updateDoc('/api/open', {path}, {reselect: 0})) return false;
  return true;
}

// Folders and fights files on the server's machine, so an opened file keeps its path for saving back.
async function browse(dir) {
  try {
    const listing = await call('/api/files' + (dir ? `?dir=${encodeURIComponent(dir)}` : ''));
    browsing = listing.dir;
    $('browser-dir').textContent = listing.dir;
    $('browser-up').onclick = () => browse(listing.parent);
    $('browser-list').replaceChildren(...(listing.entries.length ? listing.entries.map(e => h('li', {
      class: e.dir ? 'dir' : 'file',
      onclick: async () => e.dir ? browse(e.path) : (await openFile(e.path)) && $('browser').close(),
    }, e.dir ? `${e.name}/` : e.name)) : [h('li', {class: 'none'}, 'no folders or .jsonl files')]));
    if (!$('browser').open) $('browser').showModal();
  } catch (e) {
    status(e.message, true);
  }
}

$('browse').onclick = () => browse(browsing);
$('browser-close').onclick = () => $('browser').close();
$('open').onclick = () => openFile($('path').value.trim());
$('new').onclick = () => guard() && updateDoc('/api/new', {}, {reselect: 0});
$('save').onclick = save;
$('tab-start').onclick = () => setTab('start');
$('tab-turn').onclick = () => setTab('turn');
$('add').onclick = () => editFights('add', {}, {reselect: doc.fights.length});
$('duplicate').onclick = () => doc.fights.length && editFights('duplicate', {fight: selected}, {reselect: selected + 1});
$('delete').onclick = () => doc.fights.length && confirm('Delete this fight?') && editFights('delete', {fight: selected});
window.addEventListener('beforeunload', e => doc?.dirty && e.preventDefault());
window.addEventListener('hashchange', () => setTab(location.hash === '#turn' ? 'turn' : 'start'));

(async () => {
  catalog = await call('/api/catalog');
  addTo = h('select', {title: 'add to'},
    Object.entries(PILES).map(([pile, name]) => h('option', {value: pile}, `to ${name.split(' ')[0].toLowerCase()}`)));
  cardPicker = buildCardPicker((name, upgraded) => {
    const id = catalog.cards.indexOf(name);
    if (tab === 'turn') {
      editTurn(u => {
        const card = {id, upgraded};
        addTo.value === 'draw' ? u.draw.unshift(card) : u[addTo.value].push(card);
      });
    } else {
      editStart('add_card', {id, upgraded});
    }
  }, addTo);
  $('relic-names').replaceChildren(...catalog.relics.map(n => h('option', {value: pretty(n)})));

  const legacyTurn = location.pathname === '/turn';
  tab = (legacyTurn || location.hash === '#turn') ? 'turn' : 'start';
  if (legacyTurn) {
    doc = await call('/api/document');
    const index = +(new URLSearchParams(location.search).get('fight') ?? 0);
    selected = Math.min(Math.max(0, Number.isFinite(index) ? index : 0), Math.max(0, doc.fights.length - 1));
  } else if (location.search.length > 1) {
    try {
      doc = await call('/api/url', {query: location.search.slice(1)});
      selected = doc.selected ?? 0;
    } catch (e) {
      status(e.message, true);
      doc = await call('/api/document');
    }
  } else {
    doc = await call('/api/document');
  }
  render();
  if (tab === 'turn' && doc.fights[selected]) loadTurn();
})();
