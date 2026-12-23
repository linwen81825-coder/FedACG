#!/usr/bin/env bash
# bash scripts/run_text_classification.sh proposed dbpedia_14 0
# Optional environment overrides: DATA_PATH, CLIENT_PATH, ROUNDS, EPOCHS, RATE,
# CLIENTS, BATCH, EVAL_BATCH, MODEL, WIDTH, ALPHA, SEED, VOCAB_SIZE, MAX_LENGTH, DECAY, RIDGE, WARMUP,
# STRENGTH, MAX_RATIO, AUX, LR, LR_DECAY. Extra Hydra overrides go after GPU.
set -euo pipefail
method="${1:-proposed}"
dataset="${2:-dbpedia_14}"
gpu="${3:-0}"
case "$dataset" in ag_news|dbpedia_14|yelp_review_full|sst2|emotion) ;; *) echo "Expected dataset ag_news|dbpedia_14|yelp_review_full|sst2|emotion" >&2; exit 2;; esac
case "$method" in proposed|equal|fedavg) ;; *) echo "Expected method proposed|equal|fedavg" >&2; exit 2;; esac
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rate="${RATE:-0.05}"
clients="${CLIENTS:-100}"
rounds="${ROUNDS:-1000}"
epochs="${EPOCHS:-5}"
model="${MODEL:-switch_base8_text}"
model_args=()
case "$model" in
  switch_base8_text)
    width="${WIDTH:-384}"
    for option in "${@:4}"; do
      if [[ "$option" == model.scratch_width=* ]]; then width="${option#*=}"; fi
    done
    case "$width" in 384|768) ;; *) echo "Expected WIDTH=384 or 768" >&2; exit 2 ;; esac
    model_args=("model.scratch_width=$width")
    batch="${BATCH:-8}"; eval_batch="${EVAL_BATCH:-16}"
    prefix="SwitchBase8Text_Scratch_Top2_SharedCLS_W${width}" ;;
  text_switch_transformer) batch="${BATCH:-50}"; eval_batch="${EVAL_BATCH:-128}"; prefix=TextSwitch ;;
  *) echo "Expected MODEL=switch_base8_text or text_switch_transformer" >&2; exit 2 ;;
esac
alpha="${ALPHA:-0.1}"
seed="${SEED:-0}"
aux="${AUX:-0.01}"
strength="${STRENGTH:-1.0}"
cap="${MAX_RATIO:-0.5}"
decay="${DECAY:-0.95}"
ridge="${RIDGE:-0.001}"
warmup="${WARMUP:-10}"
lr="${LR:-0.01}"
lr_decay="${LR_DECAY:-0.995}"
vocab="${VOCAB_SIZE:-16000}"
max_length="${MAX_LENGTH:-128}"
name="${prefix}_${dataset}_${method}_a${alpha}_n${clients}_rate${rate}_R${rounds}_E${epochs}_B${batch}_V${vocab}_L${max_length}_lr${lr}_ld${lr_decay}_aux${aux}_seed${seed}"
if [[ "$method" == fedavg ]]; then
  algorithm=(server=base client=base "+client.switch_aux_loss.weight=$aux")
else
  enabled=False
  if [[ "$method" == proposed ]]; then
    enabled=True
    name="${name}_s${strength}_cap${cap}_d${decay}_r${ridge}_w${warmup}"
  fi
  algorithm=(server=FedACG client=ACG server.momentum=0.85
    server.expert_aggregation=equal server.expert_momentum_mode=fixed
    server.expert_fixed_momentum=null "server.expert_semantic_bias=$enabled"
    server.semantic_scope=all "server.semantic_strength=$strength"
    "server.semantic_max_ratio=$cap" "server.semantic_decay=$decay"
    "server.semantic_ridge=$ridge" "server.semantic_warmup=$warmup"
    "client.switch_aux_loss.weight=$aux")
fi
extra=()
if [[ $# -gt 3 ]]; then extra=("${@:4}"); fi
mkdir -p logs
echo "GPU $CUDA_VISIBLE_DEVICES | $name | logs/$name.log"
python -u federated_train.py "${algorithm[@]}" \
  "dataset=$dataset" "dataset.path=${DATA_PATH:-./data}" \
  "dataset.client_path=${CLIENT_PATH:-./client_data}" dataset.download=False \
  "model=$model" "${model_args[@]}" model.pretrained=False load_model_path=False "model.vocab_size=$vocab" "model.max_length=$max_length" \
  "evaler.batch_size=$eval_batch" "output_model_path=$prefix.pt" \
  ablation.train=all split.mode=dirichlet "split.alpha=$alpha" split.unbalanced=False \
  "trainer.num_clients=$clients" "trainer.participation_rate=$rate" \
  "trainer.global_rounds=$rounds" "trainer.local_epochs=$epochs" \
  "trainer.local_lr=$lr" "trainer.local_lr_decay=$lr_decay" trainer.expert_lr_multiplier=1.0 \
  "batch_size=$batch" wandb=False "seed=$seed" "exp_name=$name" "${extra[@]}" \
  > "logs/$name.log" 2>&1
