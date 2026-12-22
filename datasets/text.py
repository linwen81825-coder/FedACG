"""Text dataset tensors for the existing FedACG client/evaler interface."""
import torch
from torch.utils.data import Dataset

from datasets.text_corpus import (TEXT_DATASETS, PAD_ID, UNK_ID, locate_corpus,
                                  records, tokenize, fit_vocabulary, infer_label_base)


class TextClassificationDataset(Dataset):
    def __init__(self, paths, vocabulary, num_classes, max_length, label_base, size=None):
        if max_length < 2:
            raise ValueError("max_length includes CLS and must be >= 2")
        if size is None:
            size = sum(1 for _ in records(paths))
        if not size:
            raise ValueError("Empty text split")
        self.classes = list(range(num_classes))
        self.class_to_idx = {label: label for label in self.classes}
        # int32 storage limits host memory; the model converts batches to long.
        self.input_ids = torch.full((size, max_length - 1), PAD_ID, dtype=torch.int32)
        self.targets = torch.empty(size, dtype=torch.long)
        count = 0
        for i, (text, raw_label) in enumerate(records(paths)):
            label = raw_label - label_base
            if not 0 <= label < num_classes:
                raise ValueError("Label {} is outside the configured class range".format(raw_label))
            ids = [vocabulary.get(word, UNK_ID) for word in tokenize(text)[:max_length - 1]]
            if ids:
                self.input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
            self.targets[i] = label
            count += 1
        if count != size:
            raise RuntimeError("Corpus changed while loading")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.input_ids[index], int(self.targets[index])


def build_text_datasets(args, splits=("train", "test")):
    if args.model.name not in ("TextSwitchTransformer", "SwitchBase8Text"):
        raise ValueError("Text datasets require model=switch_base8_text or model=text_switch_transformer")
    if args.dataset.get("download", False):
        raise ValueError("Text corpora must be prepared locally; see TEXT_CLASSIFICATION.md")
    if int(args.model.pad_token_id) != PAD_ID:
        raise ValueError("Text tokenizer requires model.pad_token_id=0")
    name = args.dataset.name
    num_classes, _ = TEXT_DATASETS[name]
    train_paths, test_paths = locate_corpus(args.dataset.path, name)
    vocab, labels, train_count = fit_vocabulary(train_paths, int(args.model.vocab_size))
    label_base = infer_label_base(labels, num_classes, args.dataset.get("label_base", "auto"))
    length = int(args.model.max_length)
    print("Text dataset {} | train={} | classes={} | vocab={}/{} | max_length={} | label_base={}"
          .format(name, train_count, num_classes, len(vocab) + 2,
                  args.model.vocab_size, length, label_base))
    print("Evaluation split: {}".format("validation/dev (not hidden test)" if name == "SST2" else "test"))
    datasets = {}
    if "train" in splits:
        datasets["train"] = TextClassificationDataset(train_paths, vocab, num_classes,
                                                     length, label_base, train_count)
    if "test" in splits:
        datasets["test"] = TextClassificationDataset(test_paths, vocab, num_classes,
                                                    length, label_base)
    return datasets
