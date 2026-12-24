#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
method=${1:?Usage: bash scripts/run_expert_compare.sh fedmoe_da|fedvla|ddome|fed_moe|equal [Hydra overrides...]}
shift
case "$method" in
    fedmoe_da|fedvla|ddome|fed_moe|equal) ;;
    *) echo "Unknown method $method" >&2; exit 2 ;;
esac
dataset=${DATASET:-cifar10}
seed=${SEED:-0}
options=(server=ExpertCompare server.method="$method" client=SwitchCompare)
if [[ "$method" == equal ]]; then
  options=(server=FedACG client=ACG +server.reserve_size=128)
fi
name="Switch_compare_${method}_${dataset}_s${seed}${TAG:+_${TAG}}"
mkdir -p logs
python -u federated_train.py "${options[@]}" \
  dataset="$dataset" dataset.path="${DATA_ROOT:-/home/lw/Project/dataset}" dataset.download=False \
  model=switch_transformer exp_name="$name" trainer.num_clients=100 \
  trainer.participation_rate=0.05 split.mode=dirichlet split.alpha=0.1 \
  trainer.global_rounds=1000 trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 client.switch_aux_loss.weight=0.01 \
  batch_size=50 wandb=False seed="$seed" "$@" 2>&1 | tee "logs/$name.log"
