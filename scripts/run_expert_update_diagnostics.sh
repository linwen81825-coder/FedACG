#!/usr/bin/env bash
# Run fixed-beta FedACG with extended observational expert diagnostics.
# The existing test dataset is an exploratory probe, not a tuning/validation set.
# From the repository root: bash scripts/run_expert_update_diagnostics.sh [GPU] [equal|active] [cls|all_tokens]
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${1:-0}"
mode="${2:-equal}"
case "$mode" in
  equal|active) ;;
  *) echo "Usage: $0 [GPU] [equal|active] [cls|all_tokens]" >&2; exit 2 ;;
esac
pooling="${3:-cls}"
case "$pooling" in
  cls|all_tokens) ;;
  *) echo "Usage: $0 [GPU] [equal|active] [cls|all_tokens]" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

suffix=""
if [[ "$pooling" == all_tokens ]]; then
  suffix="_all_tokens"
fi
name="${EXP_NAME:-FedACG_Switch_aux001_expertClassifier_ExpertUpdateDiagnostics_${mode}${suffix}_beta085}"
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | $name | logs/$name.log"

python -u federated_train.py \
  server=FedACG client=ACG server.momentum=0.85 \
  server.expert_aggregation="$mode" server.expert_momentum_mode=fixed \
  server.expert_activity_log_interval=50 server.expert_update_diagnostics=True \
  server.expert_parameter_log_interval=10 server.expert_functional_log_interval=50 \
  server.expert_functional_samples=1024 server.expert_functional_dataset=test \
  dataset=cifar10 dataset.path=/home/lw/Project/dataset dataset.download=False \
  model=switch_transformer model.expert_classifier=True model.expert_attention_output=False \
  model.expert_classifier_pooling="$pooling" \
  model.moe_output_scale=1.0 ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate=0.05 \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds=1000 trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight=0.01 batch_size=50 wandb=False seed=0 \
  > "logs/$name.log" 2>&1
