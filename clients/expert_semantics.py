"""Gate-weighted label exposure for real training routes, without extra forwards."""
import torch

from models.switch_transformer import TopKMoE


class ExpertSemantics:
    def __init__(self, model):
        self.labels = None
        self.batch = {}
        self.total = {}
        self.layers = []
        self.num_classes = model.num_classes
        for name, layer in model.named_modules():
            if isinstance(layer, TopKMoE):
                if getattr(layer, 'semantic_route_observer', None) is not None:
                    raise RuntimeError('Semantic route observer already installed')
                layer.semantic_route_observer = self._observer(name, layer.num_experts,
                                                                name.startswith(f'blocks.{model.depth - 1}.'))
                self.layers.append(layer)

    def begin_batch(self, labels):
        self.labels = labels.detach().long()
        self.batch.clear()

    def _observer(self, name, num_experts, cls_only):
        @torch.no_grad()
        def record(indices, gates, token_mask=None):
            if self.labels is None:
                return
            if cls_only:
                # Only the CLS position (always valid) contributes.
                indices, gates = indices[:, :1], gates[:, :1]
                if token_mask is not None:
                    gates = gates.masked_fill(~token_mask[:, :1].unsqueeze(-1), 0)
            elif token_mask is not None:
                gates = gates.masked_fill(~token_mask.unsqueeze(-1), 0)
            labels = self.labels[:, None, None].expand_as(indices)
            bins = (indices * self.num_classes + labels).reshape(-1)
            weights = gates.reshape(-1)
            if weights.dtype != torch.float32:
                weights = weights.float()
            mass = torch.bincount(bins, weights=weights, minlength=num_experts * self.num_classes)
            self.batch[name] = mass.reshape(num_experts, self.num_classes)
        return record

    def finish_step(self):
        for name, mass in self.batch.items():
            if name in self.total:
                self.total[name].add_(mass)
            else:
                self.total[name] = mass.clone()

    def close(self):
        for layer in self.layers:
            layer.semantic_route_observer = None
        self.labels = None
        return {f'{name}.experts.{i}': row.tolist()
                for name, mass in self.total.items()
                for i, row in enumerate(mass.cpu()) if row.sum().item() > 0}
