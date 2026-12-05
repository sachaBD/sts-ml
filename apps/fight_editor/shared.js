// Helpers both pages share: DOM building, server calls, card faces and the card picker.
'use strict';
let catalog;

const KINDS = ['attack', 'skill', 'power', 'status', 'curse'];
const COLORS = {Ironclad: ['red', 'colorless', 'curse', 'status'], Red: ['red'], Colorless: ['colorless'],
                'Curse & status': ['curse', 'status'], 'All characters': null};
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

// A card as the game shows it: portrait over its name, bordered by its kind.
function cardFace(name, upgraded, props = {}, ...below) {
  const art = catalog.card_art[name];
  return h('div', {...props, class: `playing-card${upgraded ? ' upgraded' : ''} ${props.class ?? ''}`,
                   dataset: {kind: art?.kind ?? ''}},
    h('div', {class: 'art'}, art ? h('img', {src: `/art/cards/${name}.png`, alt: '', loading: 'lazy'}) : null),
    h('div', {class: 'name'}, cardName(name) + (upgraded ? '+' : '')),
    ...below);
}

// Every card, filterable, calling onAdd(name, upgraded) when one is clicked; extra controls join the filters.
// Build it once and keep it across renders, so its search, filters and scroll survive each edit.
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
  return h('div', {class: 'picker'}, h('h3', {}, 'Add card ', h('span', {class: 'muted'}, 'click to add')),
    h('div', {class: 'row'}, search),
    h('div', {class: 'row'}, color, h('label', {style: 'display:flex;gap:4px;align-items:center'}, upgraded, 'upgraded'), ...extra),
    grid);
}

