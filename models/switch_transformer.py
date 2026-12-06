"""Pure Switch-style Transformer for federated image classification.

This implementation uses Top-2 routing over four experts by default.
Unlike the original Switch Transformer paper's Top-1 routing, this is a
Top-2 sparse-MoE variant requested for the FedACG CIFAR-10 experiment.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.build import ENCODER_REGISTRY


class PatchEmbedding(nn.Module):
    """Convert an image into a sequence of patch tokens."""

    def __init__(self, patch_size=4, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, images):
        _, _, height, width = images.shape

        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            images = F.pad(images, (0, pad_w, 0, pad_h))

        patches = self.proj(images)
        grid_h, grid_w = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2)
        return tokens, grid_h, grid_w


class TopKMoE(nn.Module):
    """Sparse Mixture-of-Experts layer with Top-K routing."""

    def __init__(
        self,
        embed_dim=256,
        hidden_dim=512,
        num_experts=4,
        top_k=2,
        dropout=0.0,
    ):
        super().__init__()

        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")

        self.num_experts = num_experts
        self.top_k = top_k
        # Count selected token-to-expert assignments during the current local round.
        # Non-persistent buffers are excluded from state_dict/checkpoints.
        self.register_buffer(
            "_expert_activation_counts",
            torch.zeros(num_experts, dtype=torch.long),
            persistent=False,
        )
        # Sum of router probabilities and number of processed tokens, for diagnostics only.
        self.register_buffer(
            "_router_prob_sums",
            torch.zeros(num_experts, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_router_token_count",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.router = nn.Linear(embed_dim, num_experts)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_experts)
        ])

    @torch.no_grad()
    def reset_activation_counts(self):
        self._expert_activation_counts.zero_()
        self._router_prob_sums.zero_()
        self._router_token_count.zero_()

    def get_activation_counts(self):
        return self._expert_activation_counts.detach().cpu().clone()

    def get_router_stats(self):
        return (
            self._router_prob_sums.detach().cpu().clone(),
            int(self._router_token_count.item()),
        )

    def forward(self, tokens):
        batch_size, num_tokens, embed_dim = tokens.shape

        router_logits = self.router(tokens)
        router_probs = F.softmax(router_logits, dim=-1)

        # Accumulate mean-router-probability statistics without retaining computation graphs.
        with torch.no_grad():
            self._router_prob_sums.add_(
                router_probs.detach().sum(dim=(0, 1)).to(dtype=self._router_prob_sums.dtype)
            )
            self._router_token_count.add_(batch_size * num_tokens)

        # Select two experts per token. Softmax over the selected logits
        # renormalizes the two routing weights so they sum to one.
        topk_logits, topk_indices = torch.topk(
            router_logits, k=self.top_k, dim=-1
        )
        topk_gates = F.softmax(topk_logits, dim=-1)

        # Count every selected expert assignment (Top-2 contributes two counts/token).
        with torch.no_grad():
            self._expert_activation_counts.add_(
                torch.bincount(
                    topk_indices.detach().reshape(-1),
                    minlength=self.num_experts,
                )
            )

        flat_tokens = tokens.reshape(-1, embed_dim)
        flat_indices = topk_indices.reshape(-1, self.top_k)
        flat_gates = topk_gates.reshape(-1, self.top_k)

        combined = torch.zeros_like(flat_tokens)

        # Dispatch each token to each of its selected experts and combine
        # the two expert outputs using the normalized routing weights.
        for expert_id, expert in enumerate(self.experts):
            token_indices, gate_slots = torch.where(flat_indices == expert_id)

            if token_indices.numel() == 0:
                continue

            expert_inputs = flat_tokens.index_select(0, token_indices)
            expert_outputs = expert(expert_inputs)
            expert_gates = flat_gates[token_indices, gate_slots].unsqueeze(-1)
            weighted_outputs = expert_outputs * expert_gates

            combined = combined.index_add(
                0, token_indices, weighted_outputs
            )

        combined = combined.reshape(
            batch_size, num_tokens, embed_dim
        )

        # Top-K load balancing: normalize the selected-expert counts by K,
        # so the per-expert load fractions sum to one.
        selected_mask = F.one_hot(
            topk_indices, num_classes=self.num_experts
        ).to(dtype=router_probs.dtype)

        expert_load = (
            selected_mask.sum(dim=2) / float(self.top_k)
        ).mean(dim=(0, 1))

        router_importance = router_probs.mean(dim=(0, 1))

        aux_loss = self.num_experts * torch.sum(
            expert_load * router_importance
        )

        return combined, aux_loss


class SwitchTransformerBlock(nn.Module):
    """Pre-norm Transformer block with Top-K sparse MoE FFN."""

    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=512,
        dropout=0.0,
        attn_dropout=0.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.moe = TopKMoE(
            embed_dim=embed_dim,
            hidden_dim=expert_hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
        )
        self.moe_dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        normalized = self.norm1(tokens)
        attention_out, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        tokens = tokens + self.attention_dropout(attention_out)

        moe_out, aux_loss = self.moe(self.norm2(tokens))
        tokens = tokens + self.moe_dropout(moe_out)

        return tokens, aux_loss


@ENCODER_REGISTRY.register()
class SwitchTransformer(nn.Module):
    """Pure patch-based Switch Transformer classifier."""

    def __init__(
        self,
        args,
        num_classes=10,
        patch_size=4,
        embed_dim=256,
        depth=4,
        num_heads=8,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=512,
        base_grid_size=8,
        dropout=0.0,
        attn_dropout=0.0,
        l2_norm=False,
        **kwargs,
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if depth < 1:
            raise ValueError("depth must be >= 1")

        self.embed_dim = embed_dim
        self.depth = depth
        self.base_grid_size = base_grid_size
        self.l2_norm = l2_norm
        self.logit_detach = False

        self.patch_embed = PatchEmbedding(
            patch_size=patch_size,
            embed_dim=embed_dim,
        )

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(
                1, base_grid_size * base_grid_size + 1, embed_dim
            )
        )
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

        self.position_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            SwitchTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_experts=num_experts,
                top_k=top_k,
                expert_hidden_dim=expert_hidden_dim,
                dropout=dropout,
                attn_dropout=attn_dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Keep the layer count/output keys expected by the FedACG client.
        self.num_layers = depth + 2

    @torch.no_grad()
    def reset_expert_activation_counts(self):
        for block in self.blocks:
            block.moe.reset_activation_counts()

    def get_expert_activation_counts(self):
        # Shape: [num_moe_layers, num_experts], returned on CPU for client/server transfer.
        return torch.stack(
            [block.moe.get_activation_counts() for block in self.blocks], dim=0
        )

    def get_expert_router_stats(self):
        # Router importance sums and token counts, each indexed by MoE layer.
        layer_stats = [block.moe.get_router_stats() for block in self.blocks]
        return {
            "router_prob_sums": torch.stack([item[0] for item in layer_stats], dim=0),
            "token_counts": torch.tensor([item[1] for item in layer_stats], dtype=torch.long),
        }

    def _get_position_embedding(self, grid_h, grid_w):
        cls_position = self.pos_embed[:, :1, :]
        patch_position = self.pos_embed[:, 1:, :]

        patch_position = patch_position.reshape(
            1,
            self.base_grid_size,
            self.base_grid_size,
            self.embed_dim,
        ).permute(0, 3, 1, 2)

        if (
            grid_h != self.base_grid_size
            or grid_w != self.base_grid_size
        ):
            patch_position = F.interpolate(
                patch_position,
                size=(grid_h, grid_w),
                mode="bicubic",
                align_corners=False,
            )

        patch_position = patch_position.flatten(2).transpose(1, 2)
        return torch.cat([cls_position, patch_position], dim=1)

    def forward(self, images, **kwargs):
        batch_size = images.size(0)

        tokens, grid_h, grid_w = self.patch_embed(images)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        position_embedding = self._get_position_embedding(
            grid_h, grid_w
        )
        tokens = self.position_dropout(
            tokens + position_embedding
        )

        results = {"layer0": tokens}
        auxiliary_losses = []

        for block_index, block in enumerate(self.blocks):
            tokens, aux_loss = block(tokens)
            auxiliary_losses.append(aux_loss)
            results["layer{}".format(block_index + 1)] = tokens

        tokens = self.norm(tokens)
        feature = tokens[:, 0, :]

        classifier_input = (
            feature.detach() if self.logit_detach else feature
        )

        if self.l2_norm:
            classifier_input = F.normalize(classifier_input, dim=-1)
            normalized_weight = F.normalize(self.head.weight, dim=-1)
            logits = F.linear(
                classifier_input,
                normalized_weight,
                self.head.bias,
            )
        else:
            logits = self.head(classifier_input)

        results["feature"] = feature
        results["logit"] = logits
        results["layer{}".format(self.depth + 1)] = logits
        results["aux_loss"] = torch.stack(auxiliary_losses).mean()

        return results
