"""Model and semantic-integration checks, to run in the FedACG torch environment."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from clients.expert_semantics import ExpertSemantics
from clients.expert_activity import ExpertActivity
from datasets.text import build_text_datasets
from models.expert_parameters import switch_expert_parameter_groups
from models.switch_transformer import SwitchTransformer, TopKMoE
from models.text_switch_transformer import TextSwitchTransformer
from servers.base import ServerM
from utils import get_dataset, DatasetSplitSubset, get_numclasses


class TextSwitchTest(unittest.TestCase):
    def model(self, attention=False):
        torch.manual_seed(7)
        return TextSwitchTransformer(None, num_classes=4, vocab_size=32,
                                     max_length=12, embed_dim=8, depth=2,
                                     num_heads=2, expert_hidden_dim=16,
                                     expert_classifier=True,
                                     expert_attention_output=attention)

    def test_padding_invariance_and_shapes(self):
        for routed_attention in (False, True):
            model = self.model(routed_attention).eval()
            with torch.no_grad():
                short = model(torch.tensor([[2, 3], [4, 0]]))
                padded = model(torch.tensor([[2, 3, 0, 0], [4, 0, 0, 0]]))
            torch.testing.assert_close(short["logit"], padded["logit"], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(short["aux_loss"], padded["aux_loss"], atol=1e-6, rtol=1e-5)
            self.assertEqual(padded["logit"].shape, (2, 4))
            self.assertEqual(padded["feature"].shape, (2, 8))
            self.assertTrue(torch.isfinite(model(torch.zeros(2, 4, dtype=torch.long))["logit"]).all())

    def test_dispatch_does_not_activate_padding_only_experts(self):
        moe = TopKMoE(embed_dim=2, hidden_dim=4, num_experts=4, top_k=2)
        with torch.no_grad():
            moe.router.weight.copy_(torch.tensor([[1., 0.], [.5, 0.], [-1., 0.], [-.5, 0.]]))
            moe.router.bias.zero_()
        tracker = ExpertActivity(moe)
        tracker.begin_batch()
        tokens = torch.tensor([[[1., 0.], [-10., 0.]]])
        valid = torch.tensor([[True, False]])
        padded, aux = moe(tokens, token_mask=valid)
        tracker.finish_step()
        self.assertEqual(tracker.close(), frozenset({"experts.0", "experts.1"}))
        short, short_aux = moe(tokens[:, :1])
        torch.testing.assert_close(padded[:, :1], short)
        torch.testing.assert_close(aux, short_aux)
        self.assertTrue(torch.equal(padded[:, 1:], torch.zeros_like(padded[:, 1:])))

    def test_semantic_mass_and_classification_gradient(self):
        model = self.model().train()
        groups = switch_expert_parameter_groups(model)
        self.assertEqual(len(groups), 8)
        self.assertFalse(any("token_embed" in key for keys in groups.values() for key in keys))
        for layer in model.modules():
            if isinstance(layer, TopKMoE):
                with torch.no_grad():
                    layer.router.weight.zero_()
                    layer.router.bias.copy_(torch.tensor([4., 3., -3., -4.]))
        tracker = ExpertSemantics(model)
        labels = torch.tensor([0, 1])
        tracker.begin_batch(labels)
        output = model(torch.tensor([[2, 3, 0, 0], [4, 0, 0, 0]]))
        loss = F.cross_entropy(output["logit"], labels) + .01 * output["aux_loss"]
        loss.backward()
        tracker.finish_step()
        masses = tracker.close()
        for label, count in ((0, 3), (1, 2)):
            early = sum(masses[f"blocks.0.moe.experts.{e}"][label] for e in (0, 1))
            final = sum(masses[f"blocks.1.moe.experts.{e}"][label] for e in (0, 1))
            self.assertAlmostEqual(early, count, places=5)
            self.assertAlmostEqual(final, 1., places=5)
        self.assertIsNotNone(model.blocks[-1].moe.experts[0].head.weight.grad)
        self.assertEqual(model.token_embed.weight.grad[0].count_nonzero().item(), 0)

    def test_server_semantic_groups_and_scope(self):
        model = self.model()
        name = "blocks.1.moe.experts.0"
        key = name + ".head.bias"
        shared = "token_embed.weight"

        def server(enabled):
            cfg = OmegaConf.create(dict(FedACG=True, momentum=.85,
                expert_aggregation="equal", expert_momentum_mode="fixed",
                expert_semantic_bias=enabled, semantic_warmup=1,
                semantic_ridge=1e-7, semantic_max_ratio=10, semantic_log_interval=0))
            obj = ServerM(SimpleNamespace(server=cfg, trainer=SimpleNamespace(global_rounds=2)))
            obj.set_momentum(model)
            return obj

        method, baseline = server(True), server(False)
        sent = model.state_dict()

        def step(obj, p, values, t):
            deltas = {k: [torch.ones_like(v) * value for value in values] for k,v in sent.items()}
            weights = {k: [sent[k] + d for d in ds] for k,ds in deltas.items()}
            kwargs = dict(client_class_mass=[{name: profile} for profile in p],
                          round_index=t) if obj.semantic_bias_enabled else {}
            return obj.aggregate(weights, deltas, [0,1], sent, .01, **kwargs)

        p0, p1 = [1.,0.,0.,0.], [0.,1.,0.,0.]
        initial = step(method, [p0,p1], [3.,1.], 0)
        initial_base = step(baseline, [p0,p1], [3.,1.], 0)
        for k in sent:
            torch.testing.assert_close(initial[k], initial_base[k])
        corrected = step(method, [p0,p0], [3.,3.], 1)
        raw = step(baseline, [p0,p0], [3.,3.], 1)
        torch.testing.assert_close(corrected[shared], raw[shared])
        torch.testing.assert_close(raw[key] - corrected[key], torch.ones_like(raw[key]), atol=1e-5, rtol=1e-5)

    def test_local_dataset_matches_existing_interface(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ag_news"
            folder.mkdir()
            rows = "".join(f'{label},"word {label} sample {i}"\n'
                           for label in range(1, 5) for i in range(12))
            (folder / "train.csv").write_text(rows, encoding="utf-8")
            (folder / "test.csv").write_text('1,"testonly"\n', encoding="utf-8")
            args = OmegaConf.create(dict(
                dataset=dict(name="AGNews", path=tmp, client_path=str(Path(tmp)/"splits"), download=False,
                             label_base="auto"),
                model=dict(name="TextSwitchTransformer", vocab_size=32, max_length=12, pad_token_id=0),
                split=dict(mode="dirichlet", alpha=.1, unbalanced=False, create_client_dataset=False),
                trainer=dict(num_clients=4)))
            data = build_text_datasets(args)
            train, test = data["train"], data["test"]
            self.assertEqual(len(train), 48)
            self.assertEqual(test[0][0][0].item(), 1)  # UNK: test-only token
            self.assertEqual(test[0][1], 0)
            partition = get_dataset(args, train, mode="dirichlet")
            self.assertEqual(sum(len(ids) for ids in partition.values()), 48)
            local = DatasetSplitSubset(train, partition[0])
            ids, labels = next(iter(torch.utils.data.DataLoader(local, batch_size=4)))
            self.assertEqual(ids.shape, (4, 11))
            self.assertEqual(self.model()(ids)["logit"].shape, (4, 4))

    def test_sst2_dataset_uses_labelled_dev_split_and_two_class_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "SST-2"
            folder.mkdir()
            (folder / "train.tsv").write_text(
                "sentence\tlabel\na good film\t1\na bad film\t0\n", encoding="utf-8")
            (folder / "dev.tsv").write_text(
                "sentence\tlabel\nan excellent film\t1\n", encoding="utf-8")
            (folder / "test.tsv").write_text(
                "index\tsentence\n0\tunlabelled\n", encoding="utf-8")
            args = OmegaConf.create(dict(
                dataset=dict(name="SST2", path=tmp, download=False, label_base=0),
                model=dict(name="TextSwitchTransformer", vocab_size=32,
                           max_length=12, pad_token_id=0)))
            data = build_text_datasets(args)
            self.assertEqual(get_numclasses(args), 2)
            self.assertEqual(len(data["train"]), 2)
            self.assertEqual(len(data["test"]), 1)
            self.assertEqual(data["test"][0][1], 1)
            ids, labels = next(iter(torch.utils.data.DataLoader(data["test"], batch_size=1)))
            model = TextSwitchTransformer(None, num_classes=get_numclasses(args),
                    vocab_size=32, max_length=12, embed_dim=8, depth=2,
                    num_heads=2, expert_hidden_dim=16, expert_classifier=True)
            self.assertEqual(model(ids)["logit"].shape, (1, 2))

    def test_vision_model_still_accepts_images_and_keeps_expert_groups(self):
        model = SwitchTransformer(None, num_classes=10, embed_dim=8, depth=2,
                                  num_heads=2, expert_hidden_dim=16,
                                  expert_classifier=True)
        out = model(torch.randn(2, 3, 8, 8))
        self.assertEqual(out["logit"].shape, (2, 10))
        self.assertEqual(len(switch_expert_parameter_groups(model)), 8)
        self.assertTrue(any(k.startswith("patch_embed.") for k in model.state_dict()))


if __name__ == "__main__":
    unittest.main()
