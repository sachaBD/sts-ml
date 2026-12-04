const n = value => Number(value.toPrecision(8)).toString();
const sum = values => values.map(n).join(' + ');
const weighted = (weights, values) => weights.map((w, i) => `${n(w)} × ${n(values[i])}`).join(' + ');
const scaleTerms = ({weights, scales}) => weighted(weights, scales.map(s => s ** 2));
const eq = (title, formula, populated, note = '') => ({title, formula, populated, note});

const symbols = {
  'ŷ': 'Predicted observation: the value we expect the next probe to return.',
  'μ': 'Current belief means for leaf values and sampled-world offsets.',
  'μ_leaf': 'Current belief mean for this action’s leaf, before backing up children.',
  'μ_prior': 'Mean of the action’s leaf before combining it with sampled worlds.',
  'h': 'Measurement vector: selects the belief entries used by this probe.',
  'hᵀ': 'The measurement vector as a row, so it can form a dot product.',
  'Σ': 'Belief covariance matrix: variances and correlations between belief entries.',
  '∑': 'Sum the terms over the relevant worlds, uncertainty regimes, or legal moves.',
  'σ_base': 'Predictive standard deviation before weighting the uncertainty regimes.',
  'σ_pred': 'Predictive standard deviation after weighting the uncertainty regimes.',
  'σ_base,leaf': 'Leaf standard deviation before weighting the uncertainty regimes.',
  'σ_leaf': 'Uncertainty of the action’s leaf estimate, not of its backed-up Q.',
  'σ₀': 'Initial action-value uncertainty assigned at this node.',
  'R': 'Observation noise variance for this probe.',
  'Var': 'Variance: the square of a standard deviation.',
  'c': 'Maximum number of worlds sampled for a chance edge.',
  'n': 'Number of worlds already sampled for this chance edge.',
  'y_w': 'Observed value from sampled world w.',
  'b_w': 'Estimated value offset for sampled world w.',
  'b_next': 'Estimated value offset for the next world to be sampled.',
  's': 'Standard-deviation multiplier for an uncertainty regime, such as 1× or 3×.',
  'w_s': 'Current probability weight of uncertainty regime s.',
  'g_s': 'Under uncertainty regime s, expected value if you can choose the root move after seeing the probe, minus expected value if you must choose it before seeing the probe. Does not subtract the probe price.',
  'Z': 'Hypothetical standardized surprise from the probe; inside each regime’s integral, Z is standard normal.',
  'E': 'Average over hypothetical probe outcomes.',
  'maxₐ': 'Take the largest value across shortlisted root actions.',
  'Qₐ': 'Backed-up value of root action a after the hypothetical observation.',
  'Q': 'Action value after propagating estimates up from the leaves.',
  'Q_now': 'Backed-up action value at the current probe.',
  'Q_previous': 'Backed-up action value one probe earlier.',
  'ΔQ': 'Change in backed-up action value since the previous probe.',
  'VOI₁': 'Expected value of being able to change the root decision after one more probe.',
  'λ': 'Price charged for one probe, in the same value units as VOI₁.',
  'r_imm': 'Learned correction to the one-probe estimate; zero with the analytical scorer.',
  'r_cont': 'Learned value of further probes; zero with the analytical scorer or only one probe left.',
  'π': 'Network policy probability before restricting the actions to the shortlist.',
  'a': 'The action whose policy probability is being computed.',
  'ℓₐ': 'Network policy logit for the action being scored.',
  'ℓ_b': 'Network policy logit for legal action b in the softmax denominator.',
  'v': 'Network value estimate for this state.',
  'Vθ': 'Value predicted by the network with its trained weights θ.',
  'cap': 'Configured prior SD at a network value of 0.5.',
  'cost': 'How many probes this frontier step consumes.',
  'budget': 'Maximum probes allowed for this decision.',
  'spent': 'Probes already used for this decision.',
  'STOP': 'Buy no more probes; play the current best root action.',
};
const symbolNames = Object.keys(symbols).sort((a, b) => b.length - a.length).join('|');
const symbolPattern = new RegExp(`(?<![\\p{L}\\p{N}_])(?:${symbolNames})(?![\\p{L}\\p{N}_])`, 'gu');

function renderSymbols(container, equation) {
  const parts = [];
  let offset = 0;
  for (const {0: symbol, index} of equation.matchAll(symbolPattern)) {
    parts.push(equation.slice(offset, index));
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'equation-symbol';
    button.dataset.symbol = symbol;
    button.textContent = symbol;
    button.title = symbols[symbol];
    parts.push(button);
    offset = index + symbol.length;
  }
  container.replaceChildren(...parts, equation.slice(offset));
}

export function rowEquations(row, edge, frame, settings) {
  const {budget, price} = settings;
  const base = row.base_sd;
  const noise = row.noise_var;
  const variance = Math.max(0, base ** 2 - noise);
  const sample = row.kind === 'sample';
  const sdFormula = sample ? 'σ_base = √(R + Var(b_next))' : 'σ_base = √(hᵀ Σ h + R)';
  const sigma = `σ_base = √(${n(variance)} + ${n(noise)}) ≈ ${n(base)}\nσ_pred = ${n(base)} × √(${scaleTerms(frame)}) ≈ ${n(row.predictive_sd)}`;
  return {
    center: sample
      ? eq('Predicted sample mean', 'ŷ = ((c − n) × μ_prior + ∑(y_w − b_w)) / c + b_next',
        `ŷ = ((${edge.max_worlds} − ${edge.worlds}) × ${n(edge.leaf_mean)} + ∑(y_w − b_w)) / ${edge.max_worlds} + b_next\n→ ${n(row.predicted)}`,
        'Individual observations and world offsets are not saved in this trace.')
      : eq('Predicted expansion mean', 'ŷ = hᵀ μ = μ_leaf', `ŷ = ${n(edge.leaf_mean)} = ${n(row.predicted)}`),
    sd: eq('Predictive standard deviation', `${sdFormula}\nσ_pred = σ_base × √(∑(w_s × s²))`, sigma,
      'The variance term before probe noise is recovered from the recorded base SD.'),
    voi: eq('One-probe value of information',
      'g_s = max(0, E[maxₐ Qₐ(Z)] − maxₐ E[Qₐ(Z)])\nVOI₁ = ∑(w_s × g_s)',
      `VOI₁ = ${weighted(frame.weights, row.gains)} ≈ ${n(row.voi_1)}`,
      'The trace saves each regime’s gain g_s, not the two envelope integrals separately.'),
    residual: eq('Scorer residual', 'residual = r_imm + r_cont', `${n(row.r_imm)} + ${n(row.r_cont)} = ${n(row.r_imm + row.r_cont)}`,
      settings.scorer_mode === 'cold' ? 'Both residuals are zero for the analytical scorer.' : ''),
    score: eq('Probe score', 'score = VOI₁ − λ + r_imm + r_cont',
      `${n(row.voi_1)} − ${n(price)} + ${n(row.r_imm)} + ${n(row.r_cont)} ≈ ${n(row.score)}`),
    budget: eq('Budget check', 'affordable ⇔ cost ≤ budget − spent', `${row.cost} ≤ ${budget} − ${frame.spent} → ${row.affordable ? 'yes' : 'no'}`),
  };
}

export function policyEquation(edge) {
  return eq('Policy prior', 'π(a) = exp(ℓₐ) / ∑ exp(ℓ_b) over all legal moves', `π(${edge.label}) = ${n(edge.prior)}`,
    'The trace saves the full-policy probability, not the network logits. The shortlist does not renormalize it.');
}

export function nodeEquations(node, {initial_sd_cap: cap}) {
  const v = Math.max(0, Math.min(1, node.value));
  return {
    value: eq('Network state value', 'v = Vθ(state)', `Vθ(state) = ${n(node.value)}`, 'This is a network output, not a backed-up Q.'),
    sd: eq('Node prior standard deviation', 'σ₀ = min(0.5, cap × max(0.25, 2√(v(1 − v))))',
      `min(0.5, ${n(cap)} × max(0.25, 2√(${n(v)} × (1 − ${n(v)})))) ≈ ${n(node.prior_sd)}`),
  };
}

export function edgeEquations(edge, prior, frame, nodes) {
  function choice(child) {
    const actions = (nodes.get(child.id) ?? child).edges;
    return actions.length ? Math.max(...actions.map(e => e.q)) : null;
  }
  let q;
  if (edge.chance && edge.worlds) {
    const worlds = edge.children.map(choice);
    const c = edge.max_worlds;
    const count = edge.worlds;
    const allKnown = worlds.length === count && worlds.every(value => value != null);
    q = eq('Chance backup', 'Q = ((c − n) × μ_leaf + ∑ Q(world)) / c',
      `((${c} − ${count}) × ${n(edge.leaf_mean)} + ${allKnown ? sum(worlds) : '∑ Q(world)'}) / ${c} ≈ ${n(edge.q)}`,
      allKnown ? '' : 'Some world values are not serialized separately in this trace.');
  } else if (edge.children.length) {
    const child = edge.children[0];
    const actions = (nodes.get(child.id) ?? child).edges;
    q = eq('Deterministic backup', 'Q = max Q(child action)', `max(${actions.map(e => n(e.q)).join(', ') || 'child actions'}) ≈ ${n(edge.q)}`);
  } else {
    q = eq('Leaf value', 'Q = μ_leaf', `Q = ${n(edge.leaf_mean)} = ${n(edge.q)}`,
      edge.terminal ? 'Terminal leaf.' : 'No child has been evaluated for this action.');
  }
  const scale = Math.sqrt(frame.weights.reduce((total, w, i) => total + w * frame.scales[i] ** 2, 0));
  return {
    q,
    sd: eq('Leaf standard deviation', 'σ_leaf = σ_base,leaf × √(∑(w_s × s²))',
      `${n(edge.sd / scale)} × √(${scaleTerms(frame)}) ≈ ${n(edge.sd)}`,
      'Base leaf SD is recovered from the trace. This is not the SD of backed-up Q.'),
    delta: prior && eq('Change from previous probe', 'ΔQ = Q_now − Q_previous',
      `${n(edge.q)} − ${n(prior.q)} ≈ ${n(edge.q - prior.q)}`),
  };
}

export function createInspector(dialog, escape) {
  const entries = [];
  const part = key => dialog.querySelector(`[data-part="${key}"]`);
  const definition = part('definition');
  function describe(event) {
    const symbol = event.target.closest('[data-symbol]')?.dataset.symbol;
    if (!symbol || symbol === definition.dataset.active) return;
    definition.dataset.active = symbol;
    for (const button of dialog.querySelectorAll('[data-symbol]')) button.classList.toggle('active-symbol', button.dataset.symbol === symbol);
    const name = document.createElement('strong');
    name.textContent = symbol;
    definition.replaceChildren(name, ` — ${symbols[symbol]}`);
    definition.scrollTop = 0;
  }
  function onBackdrop(event) {
    if (event.target !== dialog) return false;
    const {left, right, top, bottom} = dialog.getBoundingClientRect();
    return event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom;
  }
  let pressedBackdrop = false;
  dialog.addEventListener('pointerdown', event => { pressedBackdrop = onBackdrop(event); });
  dialog.addEventListener('pointerover', describe);
  dialog.addEventListener('focusin', describe);
  dialog.addEventListener('click', event => {
    if (pressedBackdrop && onBackdrop(event)) dialog.close();
    else describe(event);
    pressedBackdrop = false;
  });
  document.querySelector('main').addEventListener('click', event => {
    const target = event.target.closest('[data-equation]');
    if (!target) return;
    const entry = entries[Number(target.dataset.equation)];
    pressedBackdrop = false;
    for (const key of ['title', 'note']) part(key).textContent = entry[key];
    for (const key of ['formula', 'populated']) renderSymbols(part(key), entry[key]);
    delete definition.dataset.active;
    definition.textContent = dialog.querySelector('[data-symbol]') ? 'Hover, focus, or tap a symbol.' : '';
    dialog.showModal();
  });
  return {
    reset() { entries.length = 0; },
    button(text, entry) {
      const i = entries.push(entry) - 1;
      return `<button type="button" class="equation-value" aria-label="${escape(entry.title)}: ${escape(text)}" aria-haspopup="dialog" data-equation="${i}">${escape(text)}</button>`;
    },
  };
}
