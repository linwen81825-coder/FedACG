# Expert update diagnostics (read-only)

Based on ab9dd37; fixed-momentum FedACG with equal or active expert aggregation. All original settings
are unchanged. The extended mode is off by default. No client weights, optimizer,
expert momentum, router decisions, or shared parameter updates are changed.

## Run

```bash
bash scripts/run_expert_update_diagnostics.sh 0 equal
bash scripts/run_expert_update_diagnostics.sh 1 active
# All-token expert classification, otherwise identical experiment:
bash scripts/run_expert_update_diagnostics.sh 0 equal all_tokens
bash scripts/run_expert_update_diagnostics.sh 1 active all_tokens
```

The optional third argument selects the classifier pooling. Default `cls` is
the original architecture. `all_tokens` averages the gate-weighted expert-head
logits across all tokens (including CLS), with identical Top-K routing and
parameter names/counts. It gives every dispatched token a task-gradient path
through its expert and head; it does not guarantee nonzero gradients for every
expert in every batch. The extended head-group diagnostic uses all-token
activity and class histograms in this mode. CLS routing metrics remain available.

Uses the original CIFAR-10 alpha=0.1, 100 clients, 5 selected per round,
1000 rounds, 5 local epochs and beta=0.85 experiment. Change the dataset path
in the script if required. For a repeat run set a fresh EXP_NAME before
launching; existing extended CSVs are protected against accidental merging.

The test dataset is **explicitly** selected as an exploratory performance probe
because the existing project exposes train/test but no independent validation
split. Do NOT select methods or tune hyperparameters on the test probe; for
a formal diagnosis use a separate validation split supplied as `validation`
(or `val`) and set `server.expert_functional_dataset=validation`.
To avoid the test probe entirely set `server.expert_functional_log_interval=0`.
The probe uses a fixed seeded 1024-example subset and evaluates four temporary
models on identical inputs. The probe restores Python, NumPy and Torch RNG
states, never loads temporary parameters into the real training model, and
does not change the training dataset.

## CSV files (experiment checkpoint directory)

* Existing `expert_activity_diagnostics.csv`: every round, old momentum quality and routing exposure.
* `expert_diagnostics.csv`: every round per expert: client pair cosine mean/std/negative ratio,
  update norm CV, retention/cancellation, uniform and active-only mean norm, historic client
  cosine statistics, signed parallel/orthogonal components, actual global update norm,
  routed tokens, gate masses, effective exposure/client ratio, class entropy and JS divergences.
* `expert_parameter_diagnostics.csv`: first, every 10th, and last round; FC1/FC2/head or
  projection group, same geometry metrics and actual global update norm. Heads use classifier-pooling activity
  for active-only means (CLS or all tokens); FFNs use token activity.
* `expert_functional_diagnostics.csv`: every 50th and last round, A (old expert/old shared),
  B (new expert/old shared), C (old expert/new shared), D (new expert/new shared),
  accuracy in percent and loss; expert gain D-C and shared gain D-B in percentage points.
  Loss reduction C-D and B-D respectively. These are conditional marginal contributions,
  not additive long-term causal effects.

Only scalar values are stored. Routing histograms are aggregated from successful
optimizer steps; image labels are proxies for the associated patch-token class.
No per-client class histogram or model-update vector is written to disk.
Cross-client distribution JS is an unweighted average over pairs with nonempty
class histograms; temporal JS uses the immediately previous round and is blank if
either round has no observed distribution. JS uses base 2, entropy is in bits.
ESS ratio is (sum counts)^2 / sum(counts^2) / selected_clients.

Cosine valid-client threshold is norm > 1e-8; unavailable values are blank.
Uniform geometry always uses all selected clients in either mode, and active-only
geometry uses only the active cohort; both are recorded side by side. Active-only
retention is computed in its own cohort. For head subgroups the active-only quantity
uses CLS activity in CLS pooling and all-token activity in all-token pooling
(the actual active policy always uses whole-expert token activity). Actual global update is measured separately. For an
entirely inactive expert in active mode, lookahead is proposed but not applied and
server innovation is zero. Retention = norm(mean delta)/mean(norm(delta)).
Local deltas are lookahead-relative; negative alignment alone is not proof of harmful
momentum. Parallel is measured along old momentum; orthogonal is the residual norm.
Actual global update is measured from pre-lookahead model to final aggregated model.
Compare the geometry and probe metrics over early/middle/late rounds and across seeds;
correlations are observational, not causal.

## Tests

```bash
python -m unittest discover -s tests -p 'test_expert*diagnostics.py'
```

## Analyze

```bash
python scripts/analyze_expert_update_diagnostics.py checkpoints/CIFAR10/dirichlet0.1/<experiment>
```

Generates phase-wise and all-round per-expert summaries, Pearson associations
and (if enabled) a table joining each functional probe with mean expert metrics.
`pair_class_js_cos_pearson` is a within-round association across valid client
pairs (requires at least three pairs and variation); pair observations are not
independent. Report it descriptively only.
