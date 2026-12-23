# Switch-Base-8 Top-2 text classification

Install `pip install transformers==4.48.3` in the FedACG environment.
The launcher defaults to `model=switch_base8_text`. All encoder, embedding,
router and classification weights start from scratch. No Hub access is needed.
The classifier uses the encoder only, the local training vocabulary, learned CLS
and relative attention bias. Each valid token is dispatched to two of eight
experts per sparse layer with normalized gates and no capacity dropping.
The original small model is available with `MODEL=text_switch_transformer`.

## Local datasets

The text loader uses local files (no automatic network download). It supports:

| Hydra dataset | Classes | Example folder under DATA_PATH |
| --- | ---: | --- |
| `ag_news` | 4 | `ag_news/` |
| `dbpedia_14` | 14 | `dbpedia_14/` |
| `yelp_review_full` | 5 | `yelp_review_full/` |
| `sst2` | 2 | `sst2/` or `SST-2/` |
| `emotion` | 6 | `emotion/` |

Place the official `train.csv` and `test.csv` in that folder. The usual
headerless CSV format is class number followed by text fields (e.g. title and
description); headered CSV with `label` and `text`/`title`/`content` columns
is also supported. Alternatively provide local `train-*.parquet` and
`test-*.parquet` shards in the folder or its `data/` directory.
Parquet uses the optional `pyarrow` dependency. Set `DATA_PATH` to either the
parent folder or the specific dataset folder. Existing aliases such as
`dbpedia_csv` are accepted.

**Emotion** uses the official split of Hugging Face `dair-ai/emotion`
(`split/` configuration): labelled `train-*.parquet` (16,000 rows),
`validation-*.parquet` (2,000) and `test-*.parquet` (2,000) with 0-based labels
0-5. The trainer uses the official train split for client partitioning and the
official test split for evaluation.

**SST-2 is a special case.** Use the GLUE SST-2 corpus with `train.tsv`
and `dev.tsv` in `DATA_PATH/SST-2/`, or the local Hugging Face
[stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2) format
with `train-*.parquet` and `validation-*.parquet` in `DATA_PATH/sst2/`
(or its `data/` directory). Headered `train.csv` and `validation.csv`
are also understood. The labels are negative=0 and positive=1. The official
test labels are hidden, so evaluation uses the labelled validation/development
split only (the existing evaluator internally calls it "test"). The loader
will not fall back to the unlabelled official test split. Prepare the local
files before running, as with the other datasets.

The loader infers 0-based or 1-based labels from the training split and applies
that offset to both splits. Override `dataset.label_base=0` or `1` only if
necessary. Keep the same dataset files and order across compared runs.

A deterministic lowercase word/punctuation tokenizer builds one shared
frequency vocabulary from **training text only** (16,000 IDs including
PAD=0, UNK=1). The test set is encoded with the training vocabulary and
does not contribute to it. This is simulated-FL preprocessing: a globally
constructed train vocabulary assumes access to training text for preprocessing;
it is not a private cross-client vocabulary protocol. No pretrained weights
or tokenizer downloads are used. Document the preprocessing assumption in
the paper. For a strict data-private deployment use a fixed public vocabulary.

The maximum sequence length is 128 including the model's own CLS token.
The last 127 input positions include real tokens and right-padding as needed.
Padding keys are masked in attention, padding is excluded from expert dispatch
and load balancing, and its routing mass is zero for semantic statistics.
One shared linear classifier maps the final normalized CLS representation to
class logits. Its weight and bias use shared-parameter aggregation. The final
MoE records CLS-only semantic statistics because only CLS feeds the classifier.
Keep semantic_scope=all for Proposed. Start a new run for the shared head,
as older expert-head checkpoints use different parameter names.

## Runs

From the repository root, use the same virtual environment as FedACG:

```bash
export DATA_PATH=/home/lw/Project/dataset

bash scripts/run_text_classification.sh proposed dbpedia_14 0
bash scripts/run_text_classification.sh fedavg dbpedia_14 1
bash scripts/run_text_classification.sh equal dbpedia_14 2
```

Substitute `ag_news`, `yelp_review_full` `emotion` or `sst2` for the dataset. The default
configuration matches the original reference: 100 clients, 5% participation,
Dirichlet 0.1 balanced, 1000 rounds, five local epochs, batch 8 (eval 16), SGD LR 0.01,
LR decay 0.995, auxiliary 0.01, seed 0; 12 layers with MoE in layers 2/4/6/8/10/12,
Top-2, hidden 384, 6 heads, FFN size 1536, dropout 0.1. Proposed uses
FedACG momentum 0.85, semantic strength 1.0, cap 0.5, decay 0.95,
ridge 0.001, warmup 10 and scope all. FedAvg uses no server momentum or
proximal loss, but the same model and auxiliary loss. Equal uses standard
FedACG with semantic correction disabled and is the direct ablation of
Proposed.

Logs are stored under `logs/SwitchBase8Text_Scratch_Top2_SharedCLS_*.log`. Checkpoints use the existing
FedACG path convention. Run the two methods for the same dataset only after
the first has produced its client split; the original split writer is not
concurrency-safe. Re-create partitions if the underlying record order changes.

For a short smoke run, e.g. on a prepared AG News dataset:

```bash
ROUNDS=2 EPOCHS=1 BATCH=16 MAX_LENGTH=32 VOCAB_SIZE=1000 \
  DATA_PATH=/home/lw/Project/dataset \
  bash scripts/run_text_classification.sh proposed ag_news 0
```

The smoke settings are only for validation, not a comparable formal run.
Plan B uses WIDTH=384 by default. For the previous model use WIDTH=768.
The launcher includes the width in log and checkpoint paths. Do not load
checkpoints across widths. Both use a shared CLS head and 48 experts.

Serial Switch training reuses one client, reloading the broadcast state and
resetting its optimizer per participant. CUDA runs keep the client on device
and stage the broadcast once per round. FedAvg skips client deltas and the
reference model. FedACG uses chunked proximal loss. Proposed parallelizes
large expert regression groups and applies lazy decay to cross statistics.
These changes follow image commit b1c1a3c. Server RAM still scales with the
number of participants and, for Proposed, the semantic regression history.
Adjust BATCH and EVAL_BATCH for GPU memory.
Use identical data/architecture/batch settings for all compared methods.
Text and image models are separate initializations; do not load image checkpoints
into the text model.

## Tests

```bash
PYTHONPATH=. python tests/test_switch_base8_text.py
PYTHONPATH=. python tests/test_text_speedups.py
python tests/test_text_corpus.py
PYTHONPATH=. python -m unittest discover -s tests -p 'test_text_switch_transformer.py'
PYTHONPATH=. python -m unittest discover -s tests -p 'test_semantic_integration.py'
PYTHONPATH=. python -m unittest discover -s tests -p 'test_moe_output_scale.py'
```
