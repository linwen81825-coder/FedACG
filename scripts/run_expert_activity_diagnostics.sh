#!/usr/bin/env bash
# Run the unchanged fixed-beta FedACG baseline with comprehensive expert diagnostics.
# From the repository root: bash scripts/run_expert_activity_diagnostics.sh [GPU]
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${1:-0}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

name="FedACG_Switch_aux001_expertClassifier_FullExpertDiagnostics_beta085"
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | $name | logs/$name.log"

python -u federated_train.py \
  server=FedACG client=ACG server.momentum=0.85 \
  server.expert_aggregation=equal server.expert_momentum_mode=fixed \
  server.expert_activity_log_interval=50 server.expert_diagnostics_detail_interval=20 \
  dataset=cifar10 dataset.path=/home/lw/Project/dataset dataset.download=False \
  model=switch_transformer model.expert_classifier=True model.expert_attention_output=False \
  model.moe_output_scale=1.0 ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate=0.05 \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds=1000 trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight=0.01 batch_size=50 wandb=False seed=0 \
  > "logs/$name.log" 2>&1
