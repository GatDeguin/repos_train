# T52 independent source discrimination diagnostic

The active T52 run 47039823279 is untouched. This branch contains a post-freeze diagnostic, not a new trained candidate. T51 historical CAL aggregate audit is in T52_INDEPENDENT_DIAGNOSTIC.json. Use `node research/t52_independent_diagnostic.cjs research/T51_STATE.json` from this branch; the JS math fixtures passed 5,187 checks.

The local Python module was executed on CPU PyTorch 2.10.0+cpu with a synthetic two-anchor fixture, not LSA. Exact local file SHA-256: 8bc807f07d57ccfb582f0645945729b1a04b8ee70e596382a3ee778fe8b9e6df. The fetched Git blob matches the locally executed file (1ed4516c8bb9e00c8a878fa2ec186cd1ceff9b86).

For an anchor a and donor b, use the existing T52 pair tensors with identical support and anchor clock. Score both targets under both sources. If L(i,j) is mean complete-target NLL for target i under source j, define f=L(a,b)-L(a,a), r=L(b,a)-L(b,b), interaction=(f+r)/2. Any additive target-only plus source-only NLL offsets cancel exactly, even if one-way ranking prefers a source. This does not cancel target-specific nonsemantic interactions, such as length-dependent source bias, recording context or artifacts encoded in geometry. A different Spanish reference is not a certified semantic contradiction. Report both directional wins and ties, not just interaction; use recording-level summaries and donor reuse counts, no independent-signer claim.

For integration after checkpoints are frozen, call reciprocal(net, positive, negative, cal_y, cal_plan), where positive/negative are torch tensors from the existing pair_tensors and target sequences are complete, unpadded BOS/target/EOS in exactly cal_plan anchor order. Check the ID alignment before invoking; the function cannot infer target IDs from tensors. Use no TEST. Private per-anchor rows must not be published in plaintext. No automatic CI or new training is requested here. The module was not yet run on T52 trained checkpoints or real LSA. This supplementary analysis must not be used to retroactively select T52 checkpoints.

## Local measured fixture results (not LSA)
```json
{
  "scope": "synthetic real PyTorch forward only; no LSA inference or training",
  "torch": "2.10.0+cpu",
  "semantic_fixture": {
    "anchors": 2,
    "forward_credit": 1,
    "backward_credit": 1,
    "interaction_credit": 1,
    "both_correct": 2,
    "interaction_ties": 0,
    "mean_interaction": 3.000000022351742
  },
  "source_only_fixture": {
    "anchors": 2,
    "forward_credit": 0.5,
    "backward_credit": 0.5,
    "interaction_credit": 0.5,
    "both_correct": 0,
    "interaction_ties": 2,
    "mean_interaction": 0
  },
  "identical_source_fixture": {
    "anchors": 2,
    "forward_credit": 0.5,
    "backward_credit": 0.5,
    "interaction_credit": 0.5,
    "both_correct": 0,
    "interaction_ties": 2,
    "mean_interaction": 0
  },
  "unequal_length_fixture": {
    "anchors": 2,
    "forward_credit": 1,
    "backward_credit": 1,
    "interaction_credit": 1,
    "both_correct": 2,
    "interaction_ties": 0,
    "mean_interaction": 3.5000000024835267
  }
}
```
