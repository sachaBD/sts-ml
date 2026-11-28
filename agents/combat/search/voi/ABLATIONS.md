# Value-of-information search: ablation guide

## Executive summary

**Keep analytical VOI as the reference. Test the optional scale mixture first; it needs no search-code changes.** Keep extra complexity only if it improves held-out combat wins at comparable compute. If the data cannot rule out a material regression from removing a component, call the result inconclusive.

The core is buying information that can change the root decision: `VOI = E[max_a Q_a(Z)] − max_a E[Q_a(Z)]`. Buy the best affordable probe only if `VOI − price > 0`, otherwise play the current best move. Decision nodes take a max and chance nodes take a weighted average; shared states remain shared in the DAG. Hold those semantics fixed in the first round. The envelope calculation is exact for the modeled value curves, not for the new topology a probe may reveal.

## Candidates

| Candidate | Simpler comparison | What would justify keeping it? |
| --- | --- | --- |
| **Adaptive scale mixture** | Default single Gaussian vs. opt-in `--adaptive-scale`, both analytical. | More wins at comparable cost from adapting to surprising observations, enough to justify the extra envelope passes. |
| **Immediate and continuation residuals** | Analytical vs. immediate-only, continuation-only, and both, using the same trained scorer with heads disabled as appropriate. Skip if there is no credible frozen artifact. | A held-out gain over analytical VOI. For continuation, also check decisions where a useful probe only pays off after a follow-up. If a head earns its place, test smaller feature groups with refitting on training data only. |
| **Cross-leaf covariance** | With the single Gaussian, compare the current correlated belief with independent leaves. Preserve marginal prior variances, chance sampling, world offsets, and transpositions. | Better allocation of probes because evidence transfers across related actions, not just more probes. This is a modeling change, not a storage refactor. |
| **Value-dependent action uncertainty** | Constant nonterminal prior SD vs. the current value-dependent SD with a floor. Do not substitute zero uncertainty. | Better win–compute trade-off from allocating uncertainty differently near extreme values. Test after settling the covariance model. |

**Not an algorithmic ablation:** the analytical selector can skip stress VOI and flip probability, which it currently computes but does not use. Keep full diagnostics for inspection and compatible learned scorers. Verify exact probe and move parity; measure time rather than wins. Leave chance backup and transpositions alone until there is a specific reason to revisit them.

## Measurement

- Use the [paired-fight benchmark](../../../../apps/voi_combat/README.md) with identical starts, frozen model, backend, and probe cap. For Gaussian vs. mixture, run two journals and join by `fight_id`; the stock report only compares each arm with greedy.
- Sweep probe prices on calibration starts to match mean actual network requests per fight. Lock the operating points before held-out evaluation. Report elapsed fight time under the same benchmark conditions as well: request counts miss Python search overhead.
- Report paired win-rate differences with confidence intervals, number of fights, mean requests, and cap counts. Use the same encounter-stratified paired bootstrap as the stock report, but compare the VOI arms directly. If request counts do not match closely, report the trade-off rather than claiming equal-cost wins.
- Set the acceptable win-rate loss before looking at held-out results. Prefer the simpler variant if the interval rules out a larger loss at comparable cost. Preserve the run settings and journals so the decision is reproducible.
