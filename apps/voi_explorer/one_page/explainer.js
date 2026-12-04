import {escape, indexTree, tableRows, searchTree} from './panels.js';
import {createInspector} from './equations.js';

const byId = id => document.getElementById(id);
const table = byId('candidates');
const tree = byId('tree');
const equationDialog = byId('equation-dialog');
const inspector = createInspector(equationDialog, escape);
let hovered = null;
let focused = null;

function highlight() {
  for (const node of document.querySelectorAll('.linked')) node.classList.remove('linked', 'linked-end');
  const edge = (hovered ?? focused)?.dataset.edge;
  if (edge == null) return;
  const selector = `[data-edge="${CSS.escape(edge)}"]`;
  const rows = table.querySelectorAll(selector);
  if (!rows.length) return;
  for (const row of rows) row.classList.add('linked');
  for (const end of tree.querySelectorAll(selector)) {
    end.classList.add('linked-end');
    for (let branch = end.parentElement; branch.parentElement !== tree; branch = branch.parentElement.closest('li')) {
      branch.firstElementChild.classList.add('linked');
    }
  }
}

for (const panel of [table, tree]) {
  panel.addEventListener('pointerover', event => { hovered = event.target.closest('[data-edge]'); highlight(); });
  panel.addEventListener('pointerleave', () => { hovered = null; highlight(); });
  panel.addEventListener('focusin', event => { focused = event.target.closest('[data-edge]'); highlight(); });
  panel.addEventListener('focusout', () => { focused = null; highlight(); });
}

const loadForm = byId('load-form');
const paramsForm = byId('parameters-form');
const fight = byId('fight');
const decision = byId('decision');
const status = byId('status');
const url = new URL(location.href);
const percentFields = ['price', 'initial_sd_cap', 'probe_sd', 'thinking_override'];
let catalog, loaded, replay, index;

function fillParameters(settings) {
  for (const field of paramsForm.elements) {
    if (!field.name) continue;
    const value = settings[field.name];
    field.value = value == null ? '' : percentFields.includes(field.name) ? Number((100 * value).toPrecision(12)) : value;
  }
}

function readParameters() {
  const values = Object.fromEntries(new FormData(paramsForm));
  for (const key of percentFields) values[key] = values[key] === '' ? null : Number(values[key]) / 100;
  return values;
}

function show(step) {
  hovered = focused = null;
  index = Math.max(0, Math.min(replay.frames.length - 1, step));
  url.searchParams.set('probe', index);
  history.replaceState(null, '', url);
  const frame = replay.frames[index];
  const nodes = indexTree(frame.tree);
  inspector.reset();
  table.innerHTML = tableRows(frame, replay.settings, nodes, inspector.button);
  tree.innerHTML = searchTree(frame, replay.frames[index - 1], replay, nodes, inspector.button);
  const frontier = new Set(frame.rows.map(row => `${row.node_id}:${row.edge_idx}`));
  for (const node of tree.querySelectorAll('[data-edge]')) {
    if (frontier.has(node.dataset.edge)) node.tabIndex = 0;
  }
  byId('position').textContent = `Probe ${index} / ${replay.frames.length - 1}`;
  byId('commit').hidden = frame.selected !== null;
  byId('commit').textContent = `STOP → Play ${frame.move}`;
  byId('back').disabled = index === 0;
  byId('next').disabled = index === replay.frames.length - 1;
}

async function request(path, body) {
  const response = await fetch(path, body == null ? undefined : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? `HTTP ${response.status}`);
  return data;
}

function showStatus(message) {
  status.hidden = !message;
  status.textContent = message;
}

async function load(position, settings = null, probe = 0) {
  showStatus(settings ? 'Recomputing…' : 'Loading…');
  for (const button of [loadForm, paramsForm].map(form => form.querySelector('button'))) button.disabled = true;
  try {
    replay = settings ? await request('/api/recompute', {...position, settings})
      : await request(`/api/replay?${new URLSearchParams(position)}`);
    loaded = position;
    url.searchParams.set('fight', position.fight);
    url.searchParams.set('decision', position.decision);
    if (settings) url.searchParams.set('settings', JSON.stringify(replay.settings));
    else url.searchParams.delete('settings');
    const name = catalog.find(item => item.id === position.fight).name;
    byId('context').textContent = `${name} · Turn ${replay.turn+1} · Action ${replay.step+1} · ${settings ? 'Recomputed' : 'Recorded'}`;
    fillParameters(replay.settings);
    show(Number.isSafeInteger(probe) ? probe : 0);
    showStatus('');
  } catch (error) {
    showStatus(error.message);
  } finally {
    loadForm.querySelector('button').disabled = false;
    paramsForm.querySelector('button').disabled = !loaded;
  }
}

function listDecisions(wanted = '0') {
  const {decisions} = catalog.find(item => item.id === fight.value);
  decision.replaceChildren(...decisions.map((d, i) => new Option(`Turn ${d.turn+1} · Action ${d.step+1}`, i)));
  decision.value = decisions[wanted] ? wanted : '0';
}

fight.onchange = () => listDecisions();
loadForm.onsubmit = event => { event.preventDefault(); load({fight: fight.value, decision: decision.value}); };
paramsForm.onsubmit = event => { event.preventDefault(); if (loaded) load(loaded, readParameters()); };
byId('back').onclick = () => { if (replay) show(index-1); };
byId('next').onclick = () => { if (replay) show(index+1); };
window.addEventListener('keydown', event => {
  if (!replay || equationDialog.open || event.altKey || event.ctrlKey || event.metaKey || event.target.matches('input, select')) return;
  if (event.key === 'ArrowLeft') show(index-1);
  if (event.key === 'ArrowRight') show(index+1);
});

async function start() {
  catalog = await request('/api/fights');
  fight.replaceChildren(...catalog.map(item => new Option(item.name, item.id)));
  const wanted = url.searchParams.get('fight');
  const found = catalog.some(item => item.id === wanted);
  if (found) fight.value = wanted;
  listDecisions(found ? url.searchParams.get('decision') : '5');
  const raw = url.searchParams.get('settings');
  let settings = null;
  if (raw) {
    try { settings = JSON.parse(raw); } catch { /* Fall back to the recording. */ }
  }
  await load({fight: fight.value, decision: decision.value}, settings, Number(url.searchParams.get('probe')));
}

start().catch(error => showStatus(error.message));
