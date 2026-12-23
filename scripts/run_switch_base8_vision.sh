#!/usr/bin/env bash
# From the repository root: bash scripts/run_switch_base8_vision.sh active 0
set -euo pipefail
case "${1:-}" in
  active|equal) aggregation="$1" ;;
  *) echo "Usage: bash $0 <active|equal> [GPU]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${2:-0}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
init=scratch
width=384
correction=off
for option in "${@:3}"; do
  case "${option,,}" in
    model.scratch_width=*) width="${option#*=}" ;;
    server.expert_semantic_bias=true) correction=on ;;
    server.expert_semantic_bias=false) correction=off ;;
    model.pretrained=true) init=pretrained ;;
    model.pretrained=false) init=scratch ;;
  esac
done
if [[ "$init" == scratch ]]; then init="scratch_w${width}"; fi
name="FedACG_SwitchBase8Vision_top2_${init}_${aggregation}_bias${correction}"
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | $name | logs/$name.log"
python -u federated_train.py \
  server=FedACG client=ACG server.momentum=0.85 \
  server.expert_aggregation="$aggregation" server.expert_momentum_mode=fixed \
  server.expert_fixed_momentum=null \
  dataset=cifar10 dataset.path="${DATA_ROOT:-./data}" dataset.download=True \
  model=switch_base8 load_model_path=False model.checkpoint="${SWITCH_CHECKPOINT:-google/switch-base-8}" \
  output_model_path=switch_base8_vision.pt ablation.train=all exp_name="$name" \
  trainer.num_clients=100 trainer.participation_rate=0.05 \
  split.mode=dirichlet split.alpha=0.1 split.unbalanced=False \
  trainer.global_rounds=1000 trainer.local_epochs=5 trainer.local_lr=0.01 \
  trainer.local_lr_decay=0.995 trainer.expert_lr_multiplier=1.0 \
  client.switch_aux_loss.weight=0.01 batch_size=8 evaler.batch_size=16 wandb=False seed=0 \
  "${@:3}" 2>&1 | tee "logs/$name.log"
