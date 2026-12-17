"""Dependency-free tests for local corpus parsing and deterministic vocabulary."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

# Avoid loading the project's eager vision imports for these pure I/O tests.
spec = importlib.util.spec_from_file_location(
    "fedacg_text_corpus", Path(__file__).resolve().parents[1] / "datasets/text_corpus.py")
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


class TextCorpusTest(unittest.TestCase):
    def test_official_csv_vocabulary_and_one_based_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ag_news_csv"
            folder.mkdir()
            (folder / "train.csv").write_text(
                '1,"Alpha title","alpha common"\n'
                '2,"Beta title","beta common"\n'
                '3,"Gamma title","gamma common"\n'
                '4,"Delta title","delta common"\n', encoding="utf-8")
            (folder / "test.csv").write_text('1,"TESTONLY","unseenword"\n',
                                            encoding="utf-8")
            train, test = corpus.locate_corpus(tmp, "AGNews")
            vocab, labels, count = corpus.fit_vocabulary(train, 16)
            self.assertEqual(count, 4)
            self.assertEqual(corpus.infer_label_base(labels, 4), 1)
            self.assertNotIn("testonly", vocab)
            self.assertNotIn("unseenword", vocab)
            self.assertEqual(list(corpus.records(test)), [("TESTONLY unseenword", 1)])
            self.assertEqual(vocab, corpus.fit_vocabulary(train, 16)[0])
            self.assertEqual(vocab["common"], 2)

    def test_header_export_and_zero_based_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for split in ("train", "test"):
                (folder / (split + ".csv")).write_text(
                    'text,label\n"First, example",0\nSecond,1\nThird,2\nFourth,3\n',
                    encoding="utf-8")
            train, _ = corpus.locate_corpus(folder, "AGNews")
            vocab, labels, count = corpus.fit_vocabulary(train, 4)
            self.assertEqual(count, 4)
            self.assertEqual(corpus.infer_label_base(labels, 4), 0)
            self.assertEqual(len(vocab), 2)
            self.assertEqual(list(corpus.records(train))[0], ("First, example", 0))

    def test_sst2_glue_tsv_uses_dev_and_ignores_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "SST-2"
            folder.mkdir()
            (folder / "train.tsv").write_text(
                "sentence\tlabel\na good movie\t1\na bad movie\t0\n",
                encoding="utf-8")
            (folder / "dev.tsv").write_text(
                "sentence\tlabel\na great movie\t1\n", encoding="utf-8")
            (folder / "test.tsv").write_text(
                "index\tsentence\n0\tunlabelled movie\n", encoding="utf-8")
            train, evaluation = corpus.locate_corpus(tmp, "SST2")
            self.assertEqual(evaluation, [folder / "dev.tsv"])
            self.assertEqual(list(corpus.records(evaluation)), [("a great movie", 1)])
            vocab, labels, size = corpus.fit_vocabulary(train, 16)
            self.assertEqual(corpus.infer_label_base(labels, 2), 0)
            self.assertEqual(size, 2)
            self.assertNotIn("great", vocab)

    def test_emotion_official_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "emotion"
            folder.mkdir()
            for split in ("train", "validation", "test"):
                (folder / (split + "-00000-of-00001.parquet")).touch()
            train, evaluation = corpus.locate_corpus(tmp, "Emotion")
            self.assertEqual(train, [folder / "train-00000-of-00001.parquet"])
            self.assertEqual(evaluation, [folder / "test-00000-of-00001.parquet"])
            self.assertEqual(corpus.TEXT_DATASETS["Emotion"][0], 6)

    def test_sst2_hf_shards_and_no_hidden_test_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sst2" / "data"
            folder.mkdir(parents=True)
            (folder / "train-00000-of-00001.parquet").touch()
            (folder / "test-00000-of-00001.parquet").touch()
            with self.assertRaises(FileNotFoundError):
                corpus.locate_corpus(tmp, "SST2")
            valid = folder / "validation-00000-of-00001.parquet"
            valid.touch()
            _, evaluation = corpus.locate_corpus(tmp, "SST2")
            self.assertEqual(evaluation, [valid])

    def test_label_validation_and_missing_path(self):
        with self.assertRaises(ValueError):
            corpus.infer_label_base({1, 2}, 4)
        self.assertEqual(corpus.infer_label_base({1, 2}, 4, 1), 1)
        with self.assertRaises(ValueError):
            corpus.infer_label_base({4}, 4, 0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                corpus.locate_corpus(tmp, "DBpedia14")


if __name__ == "__main__":
    unittest.main()
