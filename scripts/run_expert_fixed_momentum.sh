#!/usr/bin/env bash
# From the repository root: bash scripts/run_expert_fixed_momentum.sh 0.4 0
set -euo pipefail
case "${1:-}" in
  0|0.0|0.1|0.2|0.3|0.4|0.5|0.6|0.7|0.8|0.85|0.9|0.95) beta="$1" ;;
  *) echo "Usage: bash $0 <0|0.1|...|0.85|0.9|0.95> [GPU]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${2:-0}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
name="FedACG_Switch_aux001_expertClassifier_fixedExpertBeta${beta}"
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | $name | logs/$name.log"
python -u federated_train.py \
  server=FedACG client=ACG server.momentum=0.85 \
  server.expert_aggregation=equal server.expert_momentum_mode=fixed \
  server.expert_fixed_momentum="$beta" \
  dataset=cifar10 dataset.path=/home/lw/Project/dataset dataset.download=False \
  model=switch_transformer model.expert_classifier=True model.expert_attention_output=False \
  model.moe_output_scale=1.0 ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate=0.05 \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds=1000 trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight=0.01 batch_size=50 wandb=False seed=0 \
  > "logs/$name.log" 2>&1
