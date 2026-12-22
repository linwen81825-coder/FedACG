#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
method="${1:-}"
case "$method" in
  fedmoe_da|fedvla|ddome) opts=(server=moe_baseline server.method="$method");;
  fedavg) opts=(server=base);;
  *) echo "Usage: bash scripts/run_moe_baseline.sh fedmoe_da|fedvla|ddome|fedavg [GPU] [cifar10|cifar100|tinyimagenet]" >&2; exit 2;;
esac
export CUDA_VISIBLE_DEVICES="${2:-0}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dataset="${3:-cifar10}"
rate="${RATE:-0.05}"
seed="${SEED:-0}"
aux="${AUX:-0.01}"
rounds="${ROUNDS:-1000}"
name="Switch_${method}_${dataset}_rate${rate}_aux${aux}_seed${seed}_r${rounds}"
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | logs/$name.log"
python -u federated_train.py "${opts[@]}" client=moe_baseline \
  dataset="$dataset" dataset.path="${DATA_ROOT:-/home/lw/Project/dataset}" dataset.download=False \
  model=switch_transformer model.expert_classifier=True model.expert_attention_output=False \
  model.moe_output_scale=1.0 ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate="$rate" \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds="$rounds" trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight="$aux" batch_size=50 wandb=False seed="$seed" \
  > "logs/$name.log" 2>&1
