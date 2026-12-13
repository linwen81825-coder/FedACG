# Historical semantic bias estimation for FedACG experts

Opt-in via `server.expert_semantic_bias=True`. Default False preserves existing methods.
Works with fixed FedACG and equal or active aggregation; no resume because the original checkpoint
does not save server momentum or regression state.

## Algorithm

During successful local training steps collect gate-weighted label histograms for each layer-qualified
expert: all dispatched tokens in earlier layers, CLS routes only in the final layer (classification path).
No additional model forwards. Histograms are returned in the same result as the model update, maintaining
queue-arrival alignment. An expert without label exposure does not become an artificial training observation.

For every expert, independently fit its head (if any) and remaining parameter group. Within each historical round,
center the normalized distributions and raw client deltas on their respective routed-client means. Maintain exponentially
discounted sufficient statistics G = sum(X.T X / n), H = sum(X.T Y / n) and historical profile mean q.
Use ridge regression, B = (G + ridge * effective_rounds * I)^(-1) H, with the prior history only.
A correction is predicted for the current round from the mean distribution shift away from q, with missing profiles
contributing zero correction and the denominator unchanged from equal/active FedACG. Apply the same aggregate
correction to model output, global delta and momentum innovation. No changes to the optimizer, routing, loss,
non-expert parameters or lookahead coefficient. Learn from raw, not corrected deltas after prediction.
For stability, warmup defaults to 10 informative expert rounds and the correction is capped at 50% of the raw
aggregate norm per group. The history decay is applied on rounds observing the group; no observations means no update.

Configs: semantic_scope=all|head, semantic_decay=.95, semantic_ridge=.001, semantic_warmup=10,
semantic_strength=1., semantic_max_ratio=.5, semantic_log_interval=25. Setting strength=0 is diagnostic-only.
Historical reference is not a uniform global label prior: it targets the historical routed distribution of that expert.
This is a testable linear approximation, not proof of causal drift.

## Run

From repository root, matching the original script's 5 clients per round and aux=.01:

    bash scripts/run_expert_semantic_bias.sh equal 0 all
    bash scripts/run_expert_semantic_bias.sh equal 1 baseline
    bash scripts/run_expert_semantic_bias.sh active 0 all

Optional `RATE=0.1` for 10 clients, `AUX=0` for no load balancing, `STRENGTH=0` for diagnostic-only.
Use the same RATE/AUX for comparisons. Scope head is an optional ablation. Log output is under logs/.

## Diagnostics

Two short summary lines (head/other) on round 1, every 25 rounds, and final round:
valid = mean number of routed client observations; history = mean informative prior rounds;
rank = historical class-contrast matrix numerical rank; ready = number of groups eligible for correction;
ref_tv = variation distance of current and historical class distributions; heldout_r2 = prediction R²
for centered CURRENT client updates from PRIOR regression (negative can mean worse than zero prediction);
jsd_cos_r = within-group Pearson correlation of pairwise JSD vs raw update cosine;
raw_cancel = 1 - norm(sum(valid deltas)) / sum(norm(valid deltas));
correction_ratio = actual correction norm / raw aggregate norm; clipped = groups hitting cap;
raw_corrected_cos = cosine between the raw and corrected aggregate.
NA denotes no defined observation. Summary means are across valid groups at that sampled round, not all historical rounds.
The correction and additional diagnostics do not establish improved accuracy; compare against matched baseline.

## Tests

    python tests/test_semantic_regression.py
    python -m unittest discover -s tests -p test_semantic_integration.py

