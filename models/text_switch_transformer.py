"""Scratch text classifier sharing FedACG's existing Switch Transformer blocks."""
import torch
import torch.nn as nn

from models.build import ENCODER_REGISTRY
from models.switch_transformer import SwitchTransformer


@ENCODER_REGISTRY.register()
class TextSwitchTransformer(SwitchTransformer):
    """Only the input embedding differs; index 0 is the learned CLS token.

    Input: padded integer token IDs of shape [batch, length].
    The configured max_length includes the internally prepended CLS token.
    """
    def __init__(self, args, num_classes=4, vocab_size=16000, max_length=128,
                 pad_token_id=0, pretrained=False, **kwargs):
        if pretrained:
            raise ValueError("TextSwitchTransformer is trained from scratch")
        if vocab_size < 3 or max_length < 2 or pad_token_id != 0:
            raise ValueError("Require vocab_size>=3, max_length>=2 and pad_token_id=0")
        self.vocab_size = int(vocab_size)
        self.max_length = int(max_length)
        self.pad_token_id = int(pad_token_id)
        super().__init__(args, num_classes=num_classes, **kwargs)

    def _init_embeddings(self, patch_size, base_grid_size, embed_dim):
        self.token_embed = nn.Embedding(self.vocab_size, embed_dim,
                                        padding_idx=self.pad_token_id)
        nn.init.normal_(self.token_embed.weight, std=0.02)
        with torch.no_grad():
            self.token_embed.weight[self.pad_token_id].zero_()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_length, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, input_ids, **kwargs):
        if input_ids.ndim != 2 or input_ids.size(1) + 1 > self.max_length:
            raise ValueError("Expected [batch, length] token IDs, length < max_length")
        input_ids = input_ids.long()
        batch_size = input_ids.size(0)
        mask = input_ids.ne(self.pad_token_id)
        cls_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=input_ids.device)
        token_mask = torch.cat([cls_mask, mask], dim=1)
        tokens = torch.cat([self.cls_token.expand(batch_size, -1, -1),
                            self.token_embed(input_ids)], dim=1)
        tokens = self.position_dropout(tokens + self.pos_embed[:, :tokens.size(1)])
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0)
        return self._forward_tokens(tokens, token_mask=token_mask)
