#!/usr/bin/env bash
# Run the original fixed-beta FedACG baseline with observational diagnostics.
# From the repository root: bash scripts/run_expert_activity_diagnostics.sh [GPU] [ROUNDS] [DIAGNOSTIC_INTERVAL]
# Pass 5 rounds for the initial probe; short runs default to recording every round.
set -euo pipefail

cd "$(dirname "$0")/.."
gpu="${1:-0}"
rounds="${2:-1000}"
if ! [[ "$rounds" =~ ^[1-9][0-9]*$ ]]; then
  echo "ROUNDS must be a positive integer; got: $rounds" >&2
  exit 2
fi
interval="${3:-}"
if [[ -z "$interval" ]]; then
  if (( rounds <= 10 )); then interval=1; else interval=50; fi
fi
if ! [[ "$interval" =~ ^[1-9][0-9]*$ ]]; then
  echo "DIAGNOSTIC_INTERVAL must be a positive integer; got: $interval" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

name="FedACG_Switch_aux001_expertClassifier_FullDiagnostics_beta085"
if [[ "$rounds" != "1000" || "$interval" != "50" ]]; then
  name="${name}_r${rounds}_diag${interval}"
fi
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | rounds=$rounds | diagnostic_interval=$interval | $name | logs/$name.log"

python -u federated_train.py \
  server=FedACG client=ACG server.momentum=0.85 \
  server.expert_aggregation=equal server.expert_momentum_mode=fixed \
  server.expert_activity_log_interval="$interval" \
  dataset=cifar10 dataset.path=/home/lw/Project/dataset dataset.download=False \
  model=switch_transformer model.expert_classifier=True model.expert_attention_output=False \
  model.moe_output_scale=1.0 ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate=0.05 \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds="$rounds" trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight=0.01 batch_size=50 wandb=False seed=0 \
  > "logs/$name.log" 2>&1
