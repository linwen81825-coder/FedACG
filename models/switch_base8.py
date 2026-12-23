"""Image classifier using the Switch-Base-8 encoder, with Top-2 dispatch."""
import torch
from torch import nn
from torch.nn import functional as F

from models.build import ENCODER_REGISTRY
from models.switch_transformer import PatchEmbedding, TopKMoE


class SwitchTop2(TopKMoE):
    def __init__(self, sparse):
        # Reuse the encoder weights without allocating a second expert bank.
        nn.Module.__init__(self)
        self.router = sparse.router.classifier
        self.num_experts = len(sparse.experts)
        self.top_k = 2
        self.num_classes = None
        self.experts = nn.ModuleList(
            sparse.experts[f"expert_{i}"] for i in range(self.num_experts)
        )
        self.aux = None

    def forward(self, tokens):
        # HF's FF wrapper expects a tensor. Collect the auxiliary loss separately.
        output, self.aux = super().forward(tokens)
        return output


@ENCODER_REGISTRY.register()
class SwitchBase8Vision(nn.Module):
    lazy_clients = True

    def __init__(self, args, num_classes, checkpoint="google/switch-base-8",
                 patch_size=4, base_grid_size=8, num_experts=8, top_k=2,
                 pretrained=False, name=None, l2_norm=False, scratch_width=384):
        super().__init__()
        if num_experts != 8 or top_k != 2 or l2_norm:
            raise ValueError("Expected Switch-Base-8, Top-2 and a linear head")
        # Optional dependency for this model only.
        from transformers import SwitchTransformersConfig, SwitchTransformersEncoderModel
        from transformers.models.switch_transformers.modeling_switch_transformers import (
            SwitchTransformersSparseMLP,
        )

        if pretrained:
            model, info = SwitchTransformersEncoderModel.from_pretrained(
                checkpoint, output_loading_info=True
            )
            missing = [k for k in info["missing_keys"]
                       if k not in ("shared.weight", "encoder.embed_tokens.weight")]
            if missing or info["mismatched_keys"]:
                raise ValueError(f"Incomplete encoder: {missing}, {info['mismatched_keys']}")
        else:
            # Preserve a 64-dimensional attention head and a 4x FFN expansion.
            if scratch_width not in (384, 768):
                raise ValueError("scratch_width must be 384 (Plan B) or 768 (original)")
            # Build locally, without fetching even a config from the Hub.
            # The unused vocabulary embedding is discarded immediately below.
            config = SwitchTransformersConfig(
                vocab_size=1, d_model=scratch_width, d_ff=4 * scratch_width,
                d_kv=64, num_heads=scratch_width // 64,
                num_layers=12, num_sparse_encoder_layers=6, num_experts=8,
                dropout_rate=0.1, router_jitter_noise=0.0, router_bias=False,
                feed_forward_proj="relu", use_cache=False,
            )
            model = SwitchTransformersEncoderModel(config)
        self.encoder = model.encoder
        self.encoder.embed_tokens = None  # No vocabulary weights in federated updates.
        config = self.encoder.config
        if config.num_experts != 8:
            raise ValueError("Expected eight experts per sparse layer")
        config.num_selected_experts = 2
        for block in self.encoder.block:
            ff = block.layer[-1]
            if isinstance(ff.mlp, SwitchTransformersSparseMLP):
                ff.mlp = SwitchTop2(ff.mlp)
        if not self.routers or len(self.routers) != config.num_sparse_encoder_layers:
            raise ValueError("Unexpected Switch sparse layer layout")
        self.num_classes = num_classes
        self.depth = self.num_layers = len(self.encoder.block)
        self.patch_embed = PatchEmbedding(patch_size, config.d_model)
        self.position = nn.Parameter(torch.empty(1, config.d_model, base_grid_size, base_grid_size))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.head = nn.Linear(config.d_model, num_classes)
        self.train()  # from_pretrained returns the backbone in evaluation mode.

    @property
    def routers(self):
        return [b.layer[-1].mlp for b in self.encoder.block
                if isinstance(b.layer[-1].mlp, SwitchTop2)]

    def forward(self, images):
        tokens, h, w = self.patch_embed(images)
        pos = F.interpolate(self.position, (h, w), mode="bicubic", align_corners=False)
        tokens = tokens + pos.flatten(2).transpose(1, 2)
        layers = self.routers
        try:
            hidden = self.encoder(inputs_embeds=tokens, output_router_logits=False,
                                  use_cache=False, return_dict=True).last_hidden_state
            aux = torch.stack([layer.aux for layer in layers]).mean()
        finally:
            for layer in layers:
                layer.aux = None
        feature = hidden.mean(dim=1)
        return {"feature": feature, "logit": self.head(feature), "aux_loss": aux}
