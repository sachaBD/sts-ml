import {rowEquations, policyEquation, nodeEquations, edgeEquations} from './equations.js';

const pct = x => `${(100 * x).toFixed(2)}%`;
const pp = (x, digits = 3) => (100 * x).toFixed(digits);
export const escape = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const edgeKey = (node, edge) => `${node}:${edge}`;

export function indexTree(root, nodes = new Map()) {
  if (!nodes.has(root.id) || root.edges.length) nodes.set(root.id, root);
  for (const edge of root.edges) for (const child of edge.children) indexTree(child, nodes);
  return nodes;
}

export function tableRows(frame, settings, nodes, math) {
  const {rows, selected} = frame;
  return rows.map((row, i) => {
    const isNext = row.id === selected;
    const step = row.kind === 'sample' ? 'sample' : `d=${row.depth}`;
    const residual = row.r_imm + row.r_cont;
    const e = rowEquations(row, nodes.get(row.node_id).edges[row.edge_idx], frame, settings);
    return `<tr tabindex="0" data-edge="${edgeKey(row.node_id, row.edge_idx)}" class="${row.affordable ? '' : 'unaffordable'}">
      <td>${i+1}</td><td>${isNext ? '▶ ' : ''}<span class="badge">${step}</span>${escape(row.label)}</td>
      <td>${math(pct(row.predicted), e.center)} ± ${math(`${pp(row.predictive_sd, 2)} pp`, e.sd)}</td>
      <td>${math(pp(row.voi_1), e.voi)}</td><td>${math(`${residual >= 0 ? '+' : ''}${pp(residual)}`, e.residual)}</td><td>${math(pp(row.score), e.score)}</td>
      <td>${math(row.affordable ? 'OK' : 'Over', e.budget)}</td></tr>`;
  }).join('') + `<tr><td>—</td><td>${selected === null ? '▶ ' : ''}STOP / Play best move</td>
    <td>—</td><td>—</td><td>—</td><td>${math('0.000', {title: 'STOP score', formula: 'score(STOP) = 0', populated: '0 pp', note: 'No probe is purchased.'})}</td><td>—</td></tr>`;
}

export function searchTree(frame, previous, {turn, step, settings}, nodes, math) {
  const {tree, move} = frame;
  const root = nodeEquations(tree, settings);
  function edges(node) {
    return node.edges.map((edge, i) => {
      const isRoot = node === tree;
      const policy = math(pct(edge.prior), policyEquation(edge));
      const tags = [!isRoot && `π ${policy}`, edge.chance && `${edge.worlds}/${edge.max_worlds}w`, edge.terminal && 'end'].filter(Boolean);
      const prev = isRoot && previous?.tree.edges.find(e => e.label === edge.label);
      const e = edgeEquations(edge, prev, frame, nodes);
      const delta = prev ? pp(edge.q - prev.q, 2) : '';
      const diff = Number(delta) ? ` <span class="delta">(${math(`${Number(delta) > 0 ? '+' : ''}${delta} pp`, e.delta)})</span>` : '';
      const title = `${escape(edge.label)}${tags.length ? ` <small>(${tags.join(' · ')})</small>` : ''}`;
      const children = edge.children.filter(child => child.edges.length || child.shared);
      return `<li><div class="node${isRoot ? ' move' : ''}${isRoot && edge.label === move ? ' best' : ''}" data-edge="${edgeKey(node.id, i)}">
        <span class="edge-title">${title}</span>${isRoot ? `<span>${policy}</span>` : ''}
        <span>${math(pct(edge.q), e.q)} ± ${math(pct(edge.sd), e.sd)}${diff}</span></div>
        ${children.length ? `<ul>${children.map(child => {
          const world = edge.chance && child.world >= 0 ? `W${child.world+1} · ` : '';
          const turn = child.turn !== tree.turn ? `T${child.turn+1} · ` : '';
          const e = nodeEquations(child, settings);
          return `<li><div class="node"><small>${world}${turn}v=${math(pct(child.value), e.value)} · σ=${math(pct(child.prior_sd), e.sd)}${child.spent ? ` · spent=${child.spent}` : ''}${child.shared ? ' · shared' : ''}</small></div>
            ${child.edges.length ? `<ul>${edges(child)}</ul>` : ''}</li>`;
        }).join('')}</ul>` : ''}</li>`;
    }).join('');
  }
  return `<li><div class="node"><b>Turn ${turn+1} · Action ${step+1}</b>
    <span class="root-values">Root V: <b>${math(pct(tree.value), root.value)}</b> · Prior SD: <b>${math(pct(tree.prior_sd), root.sd)}</b> · Spent: <b>${tree.spent}</b></span></div>
    <ul>${edges(tree)}</ul></li>`;
}
