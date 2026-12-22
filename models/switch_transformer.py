"""Pure Switch-style Transformer for federated image classification.

This implementation uses Top-2 routing over four experts by default.
Unlike the original Switch Transformer paper's Top-1 routing, this is a
Top-2 sparse-MoE variant requested for the FedACG CIFAR-10 experiment.
"""
import math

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


class ExpertWithClassifier(nn.Module):
    """One FFN expert and its own classifier for selected CLS tokens."""

    def __init__(self, ffn, embed_dim, num_classes):
        super().__init__()
        self.ffn = ffn
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, tokens):
        return self.ffn(tokens)

    def classify(self, features, l2_norm=False):
        if l2_norm:
            return F.linear(F.normalize(features, dim=-1),
                            F.normalize(self.head.weight, dim=-1),
                            self.head.bias)
        return self.head(features)


class TopKMoE(nn.Module):
    """Sparse Mixture-of-Experts layer with Top-K routing."""

    def __init__(
        self,
        embed_dim=256,
        hidden_dim=512,
        num_experts=4,
        top_k=2,
        dropout=0.0,
        projection_only=False,
        num_classes=None,
    ):
        super().__init__()

        if projection_only and num_classes is not None:
            raise ValueError("Projection experts cannot have classification heads")
        self.num_classes = num_classes

        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")

        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(embed_dim, num_experts)

        if projection_only:
            self.experts = nn.ModuleList([
                nn.Linear(embed_dim, embed_dim) for _ in range(num_experts)
            ])
        else:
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
            if num_classes is not None:
                self.experts = nn.ModuleList([
                    ExpertWithClassifier(ffn, embed_dim, num_classes)
                    for ffn in self.experts
                ])

    def _has_expert_forward_hooks(self):
        return any(getattr(expert, "_forward_hooks", None) for expert in self.experts)

    def forward(self, tokens, logit_detach=False, l2_norm=False, token_mask=None):
        batch_size, num_tokens, embed_dim = tokens.shape
        if token_mask is not None:
            if token_mask.shape != tokens.shape[:2] or token_mask.dtype != torch.bool:
                raise ValueError("token_mask must be a boolean [batch, tokens] tensor")

        router_logits = self.router(tokens)
        router_probs = F.softmax(router_logits, dim=-1)
        topk_logits, topk_indices = torch.topk(
            router_logits, k=self.top_k, dim=-1
        )
        topk_gates = F.softmax(topk_logits, dim=-1)
        observer = getattr(self, "semantic_route_observer", None)
        if self.training and observer is not None:
            # Raw gates plus the mask let the observer skip needless masking.
            observer(topk_indices.detach(), topk_gates.detach(), token_mask)
        if getattr(self, "sparse_only", False) or self._has_expert_forward_hooks():
            # External expert hooks (e.g. ExpertActivity) require the sparse
            # path so only experts that actually receive tokens are called.
            return self._forward_sparse(router_probs, topk_indices, topk_gates,
                                        tokens, logit_detach, l2_norm, token_mask)
        return self._forward_dense(router_probs, topk_indices, topk_gates,
                                   tokens, logit_detach, l2_norm, token_mask)

    def _forward_sparse(self, router_probs, topk_indices, topk_gates,
                        tokens, logit_detach, l2_norm, token_mask):
        batch_size, num_tokens, embed_dim = tokens.shape
        flat_tokens = tokens.reshape(-1, embed_dim)
        flat_indices = topk_indices.reshape(-1, self.top_k)
        flat_gates = topk_gates.reshape(-1, self.top_k)
        flat_valid = token_mask.reshape(-1, 1) if token_mask is not None else None

        # Attention context may be FP16/BF16 under AMP, while softmax
        # routing gates are FP32. Accumulate in the promoted dtype.
        combined = torch.zeros_like(
            flat_tokens, dtype=torch.promote_types(flat_tokens.dtype, flat_gates.dtype)
        )
        logits = (tokens.new_zeros((batch_size, self.num_classes))
                  if self.num_classes is not None else None)

        for expert_id, expert in enumerate(self.experts):
            selected = flat_indices == expert_id
            if flat_valid is not None:
                selected = selected & flat_valid
            token_indices, gate_slots = torch.where(selected)
            if token_indices.numel() == 0:
                continue
            expert_inputs = flat_tokens.index_select(0, token_indices)
            expert_outputs = expert(expert_inputs)
            expert_gates = flat_gates[token_indices, gate_slots].unsqueeze(-1)
            weighted_outputs = expert_outputs * expert_gates
            combined = combined.index_add(
                0, token_indices, weighted_outputs.to(combined.dtype)
            )
            if logits is not None:
                cls_mask = token_indices.remainder(num_tokens) == 0
                cls_ids = token_indices[cls_mask] // num_tokens
                if cls_ids.numel() > 0:
                    cls_features = expert_outputs[cls_mask]
                    cls_gates = expert_gates[cls_mask]
                    if logit_detach:
                        cls_features = cls_features.detach()
                        cls_gates = cls_gates.detach()
                    scores = expert.classify(cls_features, l2_norm)
                    logits = logits.index_add(
                        0, cls_ids, (scores * cls_gates).to(logits.dtype)
                    )
        combined = combined.reshape(batch_size, num_tokens, embed_dim)
        aux_loss = self._aux_loss(router_probs, topk_indices, token_mask)
        if logits is not None:
            return combined, aux_loss, logits
        return combined, aux_loss

    def _aux_loss(self, router_probs, topk_indices, token_mask):
        # Top-K load balancing: normalize the selected-expert counts by K,
        # so the per-expert load fractions sum to one.
        if token_mask is None:
            rows = topk_indices.reshape(-1)
            counts = torch.bincount(rows, minlength=self.num_experts).to(router_probs.dtype)
            expert_load = (counts / float(self.top_k) /
                           float(router_probs.size(0) * router_probs.size(1)))
            router_importance = router_probs.mean(dim=(0, 1))
        else:
            valid = token_mask.unsqueeze(-1).to(router_probs.dtype)
            count = token_mask.sum().clamp_min(1).to(router_probs.dtype)
            selected = token_mask.unsqueeze(-1).expand_as(topk_indices).reshape(-1).to(router_probs.dtype)
            counts = torch.bincount(topk_indices.reshape(-1), weights=selected,
                                    minlength=self.num_experts).to(router_probs.dtype)
            expert_load = counts / float(self.top_k) / count
            router_importance = (router_probs * valid).sum(dim=(0, 1)) / count
        return self.num_experts * torch.sum(expert_load * router_importance)

    def _forward_dense(self, router_probs, topk_indices, topk_gates,
                       tokens, logit_detach, l2_norm, token_mask):
        batch_size, num_tokens, embed_dim = tokens.shape
        flat_tokens = tokens.reshape(-1, embed_dim)
        flat_indices = topk_indices.reshape(-1, self.top_k)
        flat_gates = topk_gates.reshape(-1, self.top_k)
        flat_valid = token_mask.reshape(-1) if token_mask is not None else None

        combined = torch.zeros_like(
            flat_tokens, dtype=torch.promote_types(flat_tokens.dtype, flat_gates.dtype)
        )
        logits = (tokens.new_zeros((batch_size, self.num_classes))
                  if self.num_classes is not None else None)
        cls_rows = None
        cls_indices = None
        cls_gates = None
        if logits is not None and batch_size > 0:
            cls_rows = torch.arange(batch_size, device=tokens.device) * num_tokens
            cls_indices = flat_indices.index_select(0, cls_rows)
            cls_gates = flat_gates.index_select(0, cls_rows)

        for expert_id, expert in enumerate(self.experts):
            slot_weights = flat_gates * (flat_indices == expert_id)
            weights = slot_weights.sum(dim=1)
            if flat_valid is not None:
                weights = weights.masked_fill(~flat_valid, 0)
            expert_outputs = expert(flat_tokens)
            combined = combined + (expert_outputs * weights.unsqueeze(-1)).to(combined.dtype)
            if logits is not None and batch_size > 0:
                cls_gate = (cls_gates * (cls_indices == expert_id)).sum(dim=1).unsqueeze(-1)
                cls_features = expert_outputs.index_select(0, cls_rows)
                if logit_detach:
                    cls_features = cls_features.detach()
                    cls_gate = cls_gate.detach()
                scores = expert.classify(cls_features, l2_norm)
                logits = logits + (scores * cls_gate).to(logits.dtype)
        combined = combined.reshape(batch_size, num_tokens, embed_dim)
        aux_loss = self._aux_loss(router_probs, topk_indices, token_mask)
        if logits is not None:
            return combined, aux_loss, logits
        return combined, aux_loss

class ExpertOutputAttention(nn.Module):
    """Shared Q/K/V and attention, with a sparse expert output projection."""

    def __init__(self, embed_dim, num_heads, num_experts, top_k, attn_dropout):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.attn_dropout = attn_dropout
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        self.output_moe = TopKMoE(
            embed_dim=embed_dim, num_experts=num_experts, top_k=top_k,
            projection_only=True,
        )

    def forward(self, tokens, token_mask=None):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.num_heads,
                                      self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        dropout = self.attn_dropout if self.training else 0.0
        # SDPA boolean mask: True means the key is valid (opposite of
        # MultiheadAttention's key_padding_mask convention).
        key_mask = token_mask[:, None, None, :] if token_mask is not None else None
        if hasattr(F, "scaled_dot_product_attention"):
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask,
                                                      dropout_p=dropout)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if key_mask is not None:
                scores = scores.masked_fill(~key_mask, float("-inf"))
            weights = F.dropout(F.softmax(scores, dim=-1), p=dropout,
                                training=self.training)
            context = weights @ v
        context = context.transpose(1, 2).reshape(batch, length, dim)
        return self.output_moe(context, token_mask=token_mask)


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
        moe_output_scale=1.0,
        expert_attention_output=False,
        expert_num_classes=None,
    ):
        super().__init__()
        self.expert_attention_output = expert_attention_output
        self.expert_num_classes = expert_num_classes

        self.moe_output_scale = float(moe_output_scale)
        if not math.isfinite(self.moe_output_scale) or self.moe_output_scale <= 0:
            raise ValueError("moe_output_scale must be finite and positive")

        self.norm1 = nn.LayerNorm(embed_dim)
        if expert_attention_output:
            self.attention = ExpertOutputAttention(
                embed_dim, num_heads, num_experts, top_k, attn_dropout
            )
        else:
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
            num_classes=expert_num_classes,
        )
        self.moe_dropout = nn.Dropout(dropout)

    def forward(self, tokens, logit_detach=False, l2_norm=False, token_mask=None):
        normalized = self.norm1(tokens)
        if self.expert_attention_output:
            attention_out, attention_aux = self.attention(normalized, token_mask=token_mask)
        else:
            attention_out, _ = self.attention(
                normalized,
                normalized,
                normalized,
                need_weights=False,
                key_padding_mask=None if token_mask is None else ~token_mask,
            )
        tokens = tokens + self.attention_dropout(attention_out)

        moe_result = self.moe(self.norm2(tokens), logit_detach, l2_norm,
                              token_mask=token_mask)
        moe_out, aux_loss = moe_result[:2]
        if self.expert_attention_output:
            # Same aux coefficient: average over the two routers per block.
            aux_loss = (attention_aux + aux_loss) / 2.0
        moe_branch = self.moe_dropout(moe_out)
        # Scale only the MoE residual branch; preserve the original path at 1.0.
        if self.moe_output_scale != 1.0:
            moe_branch = moe_branch * self.moe_output_scale
        tokens = tokens + moe_branch
        if token_mask is not None:
            tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0)

        if self.expert_num_classes is not None:
            return tokens, aux_loss, moe_result[2]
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
        moe_output_scale=1.0,
        expert_classifier=False,
        expert_attention_output=False,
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
        self.expert_classifier = expert_classifier
        self.num_classes = num_classes

        self._init_embeddings(patch_size, base_grid_size, embed_dim)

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
                moe_output_scale=moe_output_scale,
                expert_attention_output=expert_attention_output,
                expert_num_classes=(num_classes if expert_classifier and
                                    i == depth - 1 else None),
            )
            for i in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = None if expert_classifier else nn.Linear(embed_dim, num_classes)

        # Keep the layer count/output keys expected by the FedACG client.
        self.num_layers = depth + 2

    def _init_embeddings(self, patch_size, base_grid_size, embed_dim):
        self.patch_embed = PatchEmbedding(patch_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, base_grid_size * base_grid_size + 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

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

        return self._forward_tokens(tokens)

    def _forward_tokens(self, tokens, token_mask=None):
        # Both modalities use the same blocks, router, experts and classifier.
        results = {"layer0": tokens}
        auxiliary_losses = []

        for block_index, block in enumerate(self.blocks):
            if self.expert_classifier and block_index == self.depth - 1:
                tokens, aux_loss, expert_logits = block(
                    tokens, self.logit_detach, self.l2_norm,
                    token_mask=token_mask,
                )
            else:
                tokens, aux_loss = block(tokens, token_mask=token_mask)
            auxiliary_losses.append(aux_loss)
            results["layer{}".format(block_index + 1)] = tokens

        tokens = self.norm(tokens)
        feature = tokens[:, 0, :]

        classifier_input = (
            feature.detach() if self.logit_detach else feature
        )

        if self.expert_classifier:
            logits = expert_logits
        elif self.l2_norm:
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
