"""Collect task-only gradient mass before the normal combined-loss backward."""
import torch


class RouteMass:
    def __init__(self, model):
        self.layers = [(name, module) for name, module in model.named_modules()
                       if name.endswith(".moe") and hasattr(module, "experts")]
        if not self.layers:
            raise ValueError("E7 requires SwitchTransformer MoE layers")
        self.total = {name: layer.router.weight.new_zeros(layer.num_experts,
                                                        dtype=torch.float32)
                      for name, layer in self.layers}
        self.routes = {}
        self.outputs = {}
        self.handles = []
        for name, layer in self.layers:
            layer.semantic_route_observer = lambda ids, gates, n=name: self.routes.update(
                {n: (ids, gates)})
            # An expert classifier mixes CLS logits directly. Its combined
            # feature tensor is disconnected from CE, so differentiate logits.
            self.handles.append(layer.register_forward_hook(
                lambda m, x, y, n=name: self.outputs.update({n: y[2] if len(y) == 3 else y[0]})))

    def measure(self, ce):
        names = list(self.total)
        grads = torch.autograd.grad(ce, [self.outputs[n] for n in names], retain_graph=True)
        self.outputs.clear()
        self.pending = {}
        for name, grad in zip(names, grads):
            ids, gates = self.routes.pop(name)
            if grad.ndim == 2:
                ids, gates = ids[:, 0], gates[:, 0]
            strength = grad.float().norm(dim=-1) * grad.shape[0]
            values = gates.float() * strength.unsqueeze(-1)
            self.pending[name] = torch.zeros_like(self.total[name]).scatter_add_(
                0, ids.flatten(), values.flatten())

    def commit(self):
        for name, value in self.pending.items():
            self.total[name].add_(value)

    def close(self):
        for handle in self.handles:
            handle.remove()
        for _, layer in self.layers:
            del layer.semantic_route_observer
        return {name: value.tolist() for name, value in self.total.items()}
