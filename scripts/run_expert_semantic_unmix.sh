#!/usr/bin/env bash
# bash scripts/run_expert_semantic_unmix.sh equal 0 all
# For a matched baseline use scope=baseline; for diagnosis only use STRENGTH=0.
set -euo pipefail
case "${1:-equal}" in equal|active) aggregation="${1:-equal}";; *) exit 2;; esac
scope="${3:-all}"
case "$scope" in
  all|head) enabled=True;;
  baseline) enabled=False; scope=all;;
  *) echo "Expected scope all|head|baseline"; exit 2;;
esac
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${2:-0}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
strength="${STRENGTH:-1.0}"
aux="${AUX:-0.01}"
rate="${RATE:-0.05}"
name="${EXP_NAME:-FedACG_Switch_SemanticUnmix_${aggregation}_${3:-all}_s${strength}_r${RIDGE:-0.1}_w${WARMUP:-10}_cap${MAX_RATIO:-0.5}_aux${aux}_rate${rate}}"
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | $name | logs/$name.log"
python -u federated_train.py \
  server=FedACG client=ACG server.momentum=0.85 \
  server.expert_aggregation="$aggregation" server.expert_momentum_mode=fixed \
  server.expert_fixed_momentum=null server.expert_semantic_bias=False server.expert_semantic_unmix="$enabled" \
  server.unmix_scope="$scope" server.unmix_strength="$strength" \
  server.unmix_ridge="${RIDGE:-0.1}" server.unmix_warmup="${WARMUP:-10}" \
  server.unmix_max_ratio="${MAX_RATIO:-0.5}" server.unmix_log_interval="${LOG_INTERVAL:-50}" \
  server.unmix_head_probe="${HEAD_PROBE:-True}" \
  dataset=cifar10 dataset.path=/home/lw/Project/dataset dataset.download=False \
  model=switch_transformer model.expert_classifier=True model.expert_attention_output=False \
  model.moe_output_scale=1.0 ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate="$rate" \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds=1000 trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight="$aux" batch_size=50 wandb=False seed=0 \
  > "logs/$name.log" 2>&1
