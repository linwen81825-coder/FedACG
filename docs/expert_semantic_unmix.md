# Historical-prior semantic update unmixing (experimental)

Separate from the existing historical semantic-bias regression; never enable both.
Preserves the original CLS classifier, four Top-2 experts, local objective,
and fixed FedACG beta. No router or non-expert parameter correction.

## Commands (100 clients, 5 selected, CIFAR-10 alpha=0.1, 1000 x 5 epochs)

```bash
bash scripts/run_expert_semantic_unmix.sh equal 0 baseline
bash scripts/run_expert_semantic_unmix.sh equal 1 all
# Diagnostic-only control: same route collection and memory, no model correction.
STRENGTH=0 bash scripts/run_expert_semantic_unmix.sh equal 2 all
# Optional head-only ablation:
bash scripts/run_expert_semantic_unmix.sh equal 0 head
```

Script accepts `AUX=0`, `RATE=0.05`, `RIDGE=0.1`, `WARMUP=10`,
`MAX_RATIO=0.5`, `LOG_INTERVAL=50`, `HEAD_PROBE=False`, `EXP_NAME`.
Data path matches prior FedACG scripts. Choose a new experiment name for repeats.
Do not resume: unmix history is not checkpointed.

## Method

For eligible clients, P is the row-normalized class gate-mass matrix (K x C)
collected on successful local optimizer steps. The final layer uses CLS routes;
earlier layers use all token routes. Y is the matrix of observed local parameter
deltas relative to the shared FedACG lookahead (K x D). Each expert's FFN/other
parameters and classifier head independently use the same unmix rule, not
different algorithms. Memory G (C x D) is initialized to zero:

    R = Y - P G_prev
    G = G_prev + P^T (P P^T + ridge I)^(-1) R

This is the unique ridge-proximal minimizer of ||PG-Y||^2 + ridge||G-G_prev||^2.
Solve the K x K system, not a parameter-size inverse. Unobserved class rows
remain unchanged. G is an approximate historical class update basis; it is
not an exact class-wise gradient or ten separately accelerated model buffers.

Let pbar be the current mean normalized profile and q the prior-round
running average of these profiles for this expert group. Use the current
fitted G and preserve the raw baseline residual:

    bias = (n_valid / n_cohort) * strength * (pbar-q) G
    delta_corrected = delta_raw - capped_bias

Cap ||bias|| by max_ratio * ||delta_raw|| (0.5 by default). Start corrections
after 10 prior rounds with nonzero centered profile rank, and skip correction
on the first observation of a new class. q is updated only after this round
and is not set to a uniform global label prior. Equal retains all clients;
Active retains the existing active cohort/idle behavior. Unknown/exposure-free
clients are not used for fitting. No correction when all exposure is missing.

Use corrected delta consistently in the returned model and FedACG momentum:
w_new = broadcast_lookahead + delta_corrected,
m_new = beta*m_old + delta_corrected. Non-expert keys are unchanged.

## Compact diagnostics

One line per expert group at round 1, every 50 rounds, and final round:
- valid/cohort, centered profile rank, classes seen, prior informative rounds.
- prior_error, fit_error: relative Frobenius residual on current updates before/after fitting.
- loo_error: exact ridge leave-one-client-out relative residual conditional on
  the prior; loo_mean_error: reference based on the remaining clients' mean.
  NaN with only one valid client. LOO tests reconstruction, not accuracy.
- ref_tv, raw_norm, correction_ratio (applied after cap), clipped, corrected_cos.
- prior_class_ce_cos / fitted_class_ce_cos and valid pair counts: optional
  sampled first-batch negative pure-class CE head gradient versus the
  corresponding historical/updated class-direction memory; at most 3 observed
  classes per client on logged rounds. Compute via autograd.grad on the original
  graph with AMP unscaled; only transient CPU head vectors are sent and only
  scalar diagnostics are persisted. This is a directional check, not an exact
  comparison with a multi-step local update or independent held-out gradient.

Class gate profiles are explanatory proxies; local multi-epoch updates,
routing strength, feature shift, proximal and balance losses prevent exact
linear class gradient recovery. Ridge/warmup/cap are starting settings, not
validated optima. Inspect held-out reconstruction and CE cosine before
interpreting performance or increasing correction strength.

## Tests

```bash
python -m unittest discover -s tests -p 'test_semantic_unmixing.py'
python -m unittest discover -s tests -p 'test_expert_semantic_unmix_integration.py'
```
