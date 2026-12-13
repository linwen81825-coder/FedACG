# Expert Training Diagnostics for Federated Switch-MoE

## Objective and invariants

This run is a diagnostic baseline, not a new aggregation method. It observes the existing FedACG + Switch Transformer training path and must not change:

- FedACG lookahead or server momentum update;
- equal-weight aggregation of client model updates;
- local SGD, learning-rate schedule, clipping, AMP, or losses;
- model architecture, router decisions, or dataset partition;
- client participation rate.

The diagnostics callback receives detached routing tensors. Per-batch routing and gradient statistics are committed only after a successful optimizer step. Client update vectors are computed relative to the exact lookahead model broadcast to the client. Diagnostic callback, gradient-collection, and CSV-writing failures are isolated and logged; they must not prevent the ordinary client optimizer step or server aggregation.

## Fixed experiment configuration

The run script preserves the existing participation setting:

- `trainer.num_clients=100`
- `trainer.participation_rate=0.05`
- effective participants per round: `max(int(100 * 0.05), 1) = 5`
- CIFAR-10, Dirichlet `alpha=0.1`, balanced partition
- 1000 global rounds, 5 local epochs, batch size 50
- local learning rate 0.01, decay 0.995
- FedACG momentum 0.85, fixed expert momentum, equal aggregation
- Switch Transformer, expert classifier enabled, four experts, Top-2 routing
- Switch auxiliary loss 0.01, seed 0

The run script uses the dataset path `/home/lw/Project/dataset`. Change only `dataset.path` if the dataset is stored elsewhere. Do not change `trainer.participation_rate=0.05` for this diagnostic reproduction.

## Run

From the repository root:

```bash
bash scripts/run_expert_activity_diagnostics.sh 0 5 1
```

The first argument selects the visible GPU; the second sets the number of rounds; the optional third argument sets the diagnostic sampling interval. A five-round probe defaults to interval 1, so all five rounds are recorded. A 1000-round run defaults to interval 50. To run the full baseline, omit the second argument or pass `1000`:

```bash
bash scripts/run_expert_activity_diagnostics.sh 0
```

The script writes the normal training log under `logs/`. For the default five-round probe, diagnostic outputs are saved under:

`checkpoints/CIFAR10/dirichlet0.1/FedACG_Switch_aux001_expertClassifier_FullDiagnostics_beta085_r5_diag1/diagnostics/`

The default 1000-round run (interval 50) keeps the original experiment directory name without a suffix.

Detailed CSV records are sampled at round 1, every `DIAGNOSTIC_INTERVAL` rounds, and the final round. On unsampled rounds, clients collect only expert dispatch counts; gate, entropy, and gradient diagnostics are computed only on sampled rounds. Current and maximum consecutive expert-inactivity counters are still updated internally on every round, so the sampled inactivity values remain exact.

With the configured four MoE blocks, four experts per block, five participating clients, and 1000 rounds at interval 50, expected row counts are approximately:

- `round_summary.csv`: 21 rows;
- `expert_round.csv`: 336 rows;
- `client_expert.csv`: 1,680 rows;
- `client_layer.csv`: 420 rows;
- `client_round.csv`: 105 rows;
- `client_data_profile.csv`: 100 rows.

For the five-round probe at interval 1, expected row counts are 5 in `round_summary.csv`, 80 in `expert_round.csv`, 400 in `client_expert.csv`, 100 in `client_layer.csv`, and 25 in `client_round.csv`; `client_data_profile.csv` still has 100 rows.

For the five-round probe, expected row counts are 5 in `round_summary.csv`, 80 in `expert_round.csv`, 400 in `client_expert.csv`, 100 in `client_layer.csv`, and 25 in `client_round.csv`; `client_data_profile.csv` still has 100 rows.

## Output files

### `run_config.json`

Resolved Hydra configuration, Git commit and branch, Python/PyTorch/CUDA versions, visible GPU names, total/expert/router/shared parameter counts, configured participation rate, and effective clients per round.

### `client_data_profile.csv`

One row per client. Contains sample count, per-class sample counts, number of represented classes, label entropy, normalized label entropy, and maximum class fraction. It is derived from the existing partition; it does not resample or modify client data.

### `round_summary.csv`

One row per global round. Contains participating-client count, learning rate, local loss mean/std/min/max, test accuracy when evaluation runs, aggregated expert/shared innovation norms relative to the FedACG-lookahead broadcast model, actual expert/shared server parameter-step norms measured from the pre-lookahead global model, their ratios, average expert momentum cosine, average client-pair conflict rate, and round duration.

### `expert_round.csv`

One row per expert per global round. Contains routed-token exposure among the five selected clients, CLS/Patch dispatch counts, gate mass, active-client fraction among participating clients, consecutive inactive rounds, gradient norms, aggregated expert innovation norm relative to the lookahead broadcast, actual server-step norm from the pre-lookahead model, historical momentum norm, momentum/innovation cosine, signed projection ratio, norm ratio, and client-update conflict statistics. With Top-2 routing, each input token contributes two expert-dispatch slots; `token_exposure_ratio` is an expert's share of all dispatch slots in that MoE layer for the selected cohort, so the ratios across experts sum to one. `consecutive_inactive_rounds` increments when none of the five sampled clients routes a token to the expert in a round; it does not establish that the expert was globally inactive across all 100 clients.

It also decomposes the historical momentum correction `beta * m_old` into components parallel and perpendicular to the current-round equal-weight client consensus `Delta`. The component fractions are normalized by `||m_old||`; the perpendicular-to-update ratio is `beta * ||m_perp|| / ||Delta||`.

For a direction-only counterfactual, the historical momentum vector is replaced by a vector with the **same norm** as `m_old` but pointing along `Delta`. The file records the cosine and relative difference between the actual FedACG server step `Delta + beta * m_old` and this same-magnitude consensus-direction step. This isolates directional information in history from a mere momentum-magnitude change. If `Delta` is zero, direction-dependent fields are left blank.

### `client_expert.csv`

One row per participating client, expert, and round. Contains the client ID, routed-token counts, CLS/Patch counts, client-local exposure ratios, gate statistics, router probability, average pre-clipping expert/FFN/classifier-head gradient norms, expert/FFN/head local update norms, cosine to pre-round historical momentum, and cosine to the mean client update.

The classifier-head gradient is recorded separately because the expert classifier uses selected CLS-token expert outputs, while the FFN processes both CLS and Patch tokens. `mean_selected_gate` averages the normalized Top-2 gate assigned to each dispatch slot; `mean_router_probability` averages the full-router softmax probability over all input tokens. Gradient norms are averaged over successful local optimizer steps, with zero contribution for an expert that receives no gradient in a step.

### `client_layer.csv`

One row per participating client, MoE layer, and round. Contains successful optimizer-step count, router entropy, load CV, router-importance CV, router gradient norm, router update norm, and router-update alignment with historical momentum and the mean client router update.

### `client_round.csv`

One row per participating client and global round. Contains local training loss, learning rate, client sample count, and the client's label-heterogeneity profile. This makes client-level loss dynamics directly joinable with the expert-level update records.

## Analyze

After the five-round probe, run:

```bash
python scripts/analyze_expert_training_diagnostics.py \
  checkpoints/CIFAR10/dirichlet0.1/FedACG_Switch_aux001_expertClassifier_FullDiagnostics_beta085_r5_diag1/diagnostics
```

For the full 1000-round run, use the unsuffixed `FedACG_Switch_aux001_expertClassifier_FullDiagnostics_beta085/diagnostics` directory.

The analysis creates:

- `expert_summary.csv`: per-expert exposure, gradient, update and conflict summaries, including absolute/relative parallel-perpendicular momentum components and the same-magnitude consensus-direction counterfactual;
- `layer_summary.csv`: per-layer router behavior;
- `client_heterogeneity.csv`: descriptive associations between client label heterogeneity and client-expert behavior;
- `client_summary.csv`: per-client local-loss statistics and label-profile summaries;
- `diagnostic_report.md`: concise experiment summary, including the historical-momentum perpendicular fraction and comparison with the same-magnitude consensus-direction counterfactual.

Aggregated innovations are client deltas measured from the FedACG-lookahead model; they are not the complete global parameter displacement. Actual server-step norms separately measure the change from the pre-lookahead global model and therefore include the lookahead contribution. Correlations are descriptive, not causal. Pooled correlations can be confounded by training time and layer identity. Inspect per-expert and per-client traces and repeat promising findings across seeds before using them to motivate a new aggregation rule.

## Tests

```bash
python -m unittest discover -s tests -p 'test_expert_activity_diagnostics.py'
```

The tests cover Top-2 dispatch counts, CLS/Patch separation, gate mass, gradient collection, callback-failure isolation, parallel/orthogonal historical-momentum direction probes, per-client update conflicts, unique CSV schemas, consecutive inactivity tracking, subset-class entropy normalization, spawn-pickleable diagnostics state, and the configured five-client participation count.
