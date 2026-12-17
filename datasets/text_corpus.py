"""Local CSV / TSV / Parquet text corpora, with a deterministic train-only vocabulary.

No pretrained model, Hugging Face datasets import, or network download is needed.
Pure corpus reading/tokenization functions; no PyTorch dependency.
"""
import csv
import re
from collections import Counter
from pathlib import Path

TEXT_DATASETS = {
    "AGNews": (4, ("ag_news", "ag_news_csv", "agnews", "AGNews")),
    "DBpedia14": (14, ("dbpedia_14", "dbpedia_csv", "dbpedia", "DBpedia14")),
    "YelpReviewFull": (5, ("yelp_review_full", "yelp_review_full_csv", "YelpReviewFull")),
    "SST2": (2, ("sst2", "SST-2", "sst-2", "SST2", "glue/sst2", "stanfordnlp/sst2")),
    "Emotion": (6, ("emotion", "Emotion", "dair-ai/emotion")),
}
PAD_ID = 0
UNK_ID = 1
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
_TEXT_COLUMNS = ("title", "text", "content", "description", "review", "sentence")
_LABEL_COLUMNS = ("label", "labels", "class", "class_index", "target")


def tokenize(text):
    return _TOKEN_PATTERN.findall(str(text).lower())


def _split_files(directory, split):
    for folder in (directory, directory / "data"):
        for suffix in (".csv", ".tsv"):
            path = folder / (split + suffix)
            if path.is_file():
                return [path]
        parquet = sorted(folder.glob(split + "-*.parquet"))
        if not parquet:
            single = folder / (split + ".parquet")
            parquet = [single] if single.is_file() else []
        if not parquet and (folder / split).is_dir():
            parquet = sorted((folder / split).glob("*.parquet"))
        if parquet:
            return parquet
    return []


def locate_corpus(root, name):
    root = Path(root).expanduser()
    _, aliases = TEXT_DATASETS[name]
    # GLUE SST-2's official test labels are hidden (-1). Never use that
    # split for accuracy; dev.tsv or the labelled validation split is required.
    evaluation_splits = ("validation", "dev") if name == "SST2" else ("test",)
    for directory in [root / alias for alias in aliases] + [root]:
        train = _split_files(directory, "train")
        if not train:
            continue
        for split in evaluation_splits:
            evaluation = _split_files(directory, split)
            if evaluation:
                return train, evaluation
    raise FileNotFoundError(
        "No train/{} CSV, TSV or Parquet pair for {} under {}. "
        "See TEXT_CLASSIFICATION.md for the required directory layout."
        .format("|".join(evaluation_splits), name, root))


def _csv_records(path):
    # Official AG News, DBpedia and Yelp CSV: label first, then text columns.
    # Also accept headered exports with a named label and text column(s).
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t" if path.suffix == ".tsv" else ",")
        first = next(reader, None)
        if first is None:
            raise ValueError("Empty CSV: {}".format(path))
        columns = [column.strip().lower() for column in first]
        label_indices = [i for i, name in enumerate(columns) if name in _LABEL_COLUMNS]
        if label_indices:
            label_idx = label_indices[0]
            text_indices = [i for i, name in enumerate(columns) if name in _TEXT_COLUMNS]
            if not text_indices:
                raise ValueError("CSV header needs a text/title/content column: {}".format(path))
            rows = reader
        else:
            label_idx = 0
            text_indices = list(range(1, len(first)))
            from itertools import chain
            rows = chain([first], reader)
        for row in rows:
            if not row:
                continue
            if not text_indices or len(row) <= max([label_idx] + text_indices):
                raise ValueError("Malformed CSV row in {}".format(path))
            yield " ".join(row[i] for i in text_indices), int(row[label_idx])


def _parquet_records(path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Install pyarrow in your training environment to read Parquet, "
                          "or use train.csv/test.csv instead") from exc
    file = pq.ParquetFile(str(path))
    names = file.schema_arrow.names
    label_col = next((name for name in _LABEL_COLUMNS if name in names), None)
    text_cols = [name for name in _TEXT_COLUMNS if name in names]
    if label_col is None or not text_cols:
        raise ValueError("Parquet requires label and text/title/content columns: {}".format(path))
    for batch in file.iter_batches(batch_size=4096, columns=[label_col] + text_cols):
        data = batch.to_pydict()
        for i, label in enumerate(data[label_col]):
            text = " ".join(str(data[col][i] or "") for col in text_cols)
            yield text, int(label)


def records(paths):
    for path in paths:
        if path.suffix in (".csv", ".tsv"):
            yield from _csv_records(path)
        else:
            yield from _parquet_records(path)


def fit_vocabulary(paths, vocab_size):
    if vocab_size < 3:
        raise ValueError("vocab_size must be at least 3 (PAD, UNK, word)")
    counts, labels, size = Counter(), set(), 0
    for text, label in records(paths):
        counts.update(tokenize(text))
        labels.add(label)
        size += 1
    if not size:
        raise ValueError("Empty training corpus")
    # Explicit tie-break, independent of Python hash iteration and random seed.
    words = sorted(counts, key=lambda word: (-counts[word], word))[:vocab_size - 2]
    return {word: i + 2 for i, word in enumerate(words)}, labels, size


def infer_label_base(labels, num_classes, setting="auto"):
    if str(setting) == "auto":
        if labels == set(range(num_classes)):
            return 0
        if labels == set(range(1, num_classes + 1)):
            return 1
        raise ValueError("Cannot infer 0/1-based labels from training labels {}; "
                         "set dataset.label_base=0 or 1".format(sorted(labels)))
    if str(setting) not in ("0", "1"):
        raise ValueError("dataset.label_base must be auto, 0 or 1")
    base = int(setting)
    if not labels or not all(0 <= label - base < num_classes for label in labels):
        raise ValueError("Training labels do not match dataset.label_base")
    return base
