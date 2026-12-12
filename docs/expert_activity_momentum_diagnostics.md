# Expert Activity–Momentum Diagnostics

## Purpose

This experiment tests whether an expert's routing exposure is associated with the usefulness of its historical FedACG momentum. It is observational: **the FedACG aggregation rule, momentum update, lookahead, local optimizer, model, and data split are unchanged.**

The diagnostics are opt-in. The default `server.expert_activity_log_interval: 0` disables collection.

## What is recorded

One CSV row is written for every expert in every global round.

- `token_count`: number of tokens dispatched to this expert over all successful local optimizer steps of all participating clients in this round.
- `token_exposure_ratio`: this expert's dispatched-token count divided by the total dispatched-token count of all experts in the same MoE layer and round.
- `active_clients` / `active_client_fraction`: number / fraction of participating clients that routed at least one token to this expert.
- `consecutive_inactive_rounds`: consecutive global rounds with zero dispatched tokens.
- `momentum_update_cosine`: cosine similarity between the pre-aggregation historical momentum \(m^t\) and the current aggregated innovation \(\Delta^t\).
- `momentum_projection_ratio`: signed projection of the lookahead momentum \(\beta m^t\) onto the current innovation, normalized by \(\|\Delta^t\|^2\):
  \[
  \frac{\beta\langle m^t,\Delta^t\rangle}
       {\|\Delta^t\|^2+\epsilon}.
  \]
  Positive values mean historical momentum reinforces the current innovation direction; negative values mean it opposes it.
- `momentum_update_norm_ratio`: \(\beta\|m^t\|/(\|\Delta^t\|+\epsilon)\), the magnitude of the historical lookahead relative to the current innovation.

Momentum is snapshotted **before** the server aggregation step updates it. This avoids accidentally comparing the current update with the already-updated momentum \(m^{t+1}\). A zero cosine is left blank when either vector has negligible norm; the norm ratio remains informative when the current innovation is nearly zero.

## Run

From the repository root:

```bash
bash scripts/run_expert_activity_diagnostics.sh 0
```

The script preserves the fixed-momentum baseline and enables diagnostics every 50 rounds. Change the final argument to select a GPU. It writes the normal training log under `logs/` and the detailed CSV under the experiment checkpoint directory:

`expert_activity_diagnostics.csv`

The script's dataset path is `/home/lw/Project/dataset`; adjust only `dataset.path` if the dataset is stored elsewhere. Do not change the experimental hyperparameters when comparing this diagnostic run with the matching baseline.

## Analyze

After training:

```bash
python scripts/analyze_expert_activity_diagnostics.py \
  checkpoints/CIFAR10/dirichlet0.1/<experiment>/expert_activity_diagnostics.csv
```

The script writes `expert_activity_correlation.csv` beside the input file. It reports:

1. pooled same-round associations within each MoE layer;
2. per-expert time-series associations;
3. lag-one associations between exposure at round \(t-1\) and momentum quality at round \(t\);
4. mean round-wise cross-sectional Spearman correlation across experts.

Both token exposure and active-client fraction are tested against cosine, signed projection ratio, and norm ratio. Pearson and Spearman coefficients are descriptive statistics, not causal evidence. Interpret the lagged and per-expert results alongside the raw time series; a pooled correlation alone can be driven by round-wise training trends.

## Test

```bash
python -m unittest discover -s tests -p 'test_expert_activity_diagnostics.py'
```

The unit tests cover dispatched-token counting, per-expert exposure, pre-update momentum measurement, positive/negative projection, and an inactive expert.
