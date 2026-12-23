"""Scratch Switch-Base-8 encoder for the branch's local text vocabulary."""
import torch
from torch import nn

from models.build import ENCODER_REGISTRY
from models.switch_transformer import ExpertWithClassifier, TopKMoE


class TextTop2(TopKMoE):
    """Use Switch FFNs with the existing masked dispatch and observer interface."""
    sparse_only = True

    def __init__(self, mlp, *, final_layer, num_classes=None):
        # Reuse the initialized Switch modules instead of creating a second bank.
        nn.Module.__init__(self)
        self.router = mlp.router.classifier
        self.num_experts = len(mlp.experts)
        self.top_k = 2
        self.num_classes = num_classes
        # Only the final CLS output reaches either classifier. Other positions
        # still contribute to load balancing, but not final-layer class mass.
        self.cls_only = final_layer
        experts = [mlp.experts[f"expert_{i}"] for i in range(self.num_experts)]
        if self.num_classes is not None:
            experts = [ExpertWithClassifier(e, self.router.in_features, num_classes)
                       for e in experts]
        self.experts = nn.ModuleList(experts)
        self.mask = self.aux = self.scores = None

    def forward(self, tokens):
        # The HF feed-forward wrapper expects only the residual branch tensor.
        result = super().forward(tokens, token_mask=self.mask)
        self.aux = result[1]
        if self.num_classes is not None:
            self.scores = result[2]
        return result[0]


@ENCODER_REGISTRY.register()
class SwitchBase8Text(nn.Module):
    lazy_clients = True

    def __init__(self, args, num_classes, vocab_size=16000, max_length=128,
                 pad_token_id=0, pretrained=False, num_experts=8, top_k=2,
                 dropout=0.1, name=None, l2_norm=False, expert_classifier=False,
                 scratch_width=384):
        super().__init__()
        if pretrained or num_experts != 8 or top_k != 2 or l2_norm:
            raise ValueError("SwitchBase8Text requires scratch initialization, 8 experts, Top-2 and l2_norm=False")
        if pad_token_id != 0 or vocab_size < 3 or max_length < 2:
            raise ValueError("Require PAD=0, vocab_size>=3 and max_length>=2 including CLS")
        from transformers import SwitchTransformersConfig, SwitchTransformersEncoderModel
        from transformers.models.switch_transformers.modeling_switch_transformers import (
            SwitchTransformersSparseMLP,
        )

        if scratch_width not in (384, 768):
            raise ValueError("scratch_width must be 384 (Plan B) or 768 (original)")
        config = SwitchTransformersConfig(
            vocab_size=vocab_size, pad_token_id=pad_token_id, d_model=scratch_width,
            d_ff=4 * scratch_width, d_kv=64, num_heads=scratch_width // 64, num_layers=12,
            num_sparse_encoder_layers=6, num_experts=8, num_selected_experts=2,
            dropout_rate=dropout, router_jitter_noise=0.0, router_bias=False,
            feed_forward_proj="relu", use_cache=False,
        )
        self.encoder = SwitchTransformersEncoderModel(config).encoder
        self.encoder.embed_tokens.padding_idx = pad_token_id
        with torch.no_grad():
            self.encoder.embed_tokens.weight[pad_token_id].zero_()
        self.cls_token = nn.Parameter(torch.empty(1, 1, config.d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.pad_token_id = pad_token_id
        self.max_length = max_length
        self.num_classes = num_classes
        self.depth = self.num_layers = len(self.encoder.block)
        self.expert_classifier = expert_classifier
        if not expert_classifier:
            self.head = nn.Linear(config.d_model, num_classes)
        for i, block in enumerate(self.encoder.block):
            ff = block.layer[-1]
            if isinstance(ff.mlp, SwitchTransformersSparseMLP):
                classify = expert_classifier and i == self.depth - 1
                ff.mlp = TextTop2(ff.mlp, final_layer=i == self.depth - 1,
                                  num_classes=num_classes if classify else None)
        if len(self.moe_layers) != 6 or self.moe_layers[-1] is not self.encoder.block[-1].layer[-1].mlp:
            raise RuntimeError("Expected six alternating sparse layers ending at layer 12")

    @property
    def moe_layers(self):
        return [b.layer[-1].mlp for b in self.encoder.block
                if isinstance(b.layer[-1].mlp, TextTop2)]

    def forward(self, input_ids):
        if input_ids.ndim != 2 or input_ids.size(1) >= self.max_length:
            raise ValueError("Expected [batch, length] IDs with length < max_length")
        ids = input_ids.long()
        valid = nn.functional.pad(ids.ne(self.pad_token_id), (1, 0), value=True)
        tokens = torch.cat([self.cls_token.expand(ids.size(0), -1, -1),
                            self.encoder.embed_tokens(ids)], dim=1)
        layers = self.moe_layers
        for layer in layers:
            layer.mask = valid
        try:
            encoded = self.encoder(inputs_embeds=tokens, attention_mask=valid,
                                   output_router_logits=False, use_cache=False,
                                   return_dict=True)
            feature = encoded.last_hidden_state[:, 0]
            logits = layers[-1].scores if self.expert_classifier else self.head(feature)
            aux = torch.stack([layer.aux for layer in layers]).mean()
            return {"feature": feature, "logit": logits, "aux_loss": aux}
        finally:
            # Never retain a batch graph on models copied by the trainer.
            for layer in layers:
                layer.mask = layer.aux = layer.scores = None
