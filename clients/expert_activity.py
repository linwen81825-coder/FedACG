"""Collect per-client, per-expert routing exposure and gradient diagnostics.

The collector is observational: it only reads detached router outputs and
parameter gradients. Routing, loss computation, optimizer steps and aggregation
are unchanged. Per-batch observations are committed only after a successful
optimizer step (including AMP overflow handling).
"""
import torch

from models.expert_parameters import named_switch_experts
from models.switch_transformer import TopKMoE


class ExpertActivity:
    """Collect routing and gradient statistics for one client's local training."""

    def __init__(self, model, collect_diagnostics=True):
        self.collect_diagnostics = bool(collect_diagnostics)
        self.layers = {}
        self.experts = dict(named_switch_experts(model))
        self.trainable_experts = {
            name: expert for name, expert in self.experts.items()
            if any(parameter.requires_grad for parameter in expert.parameters())
        }
        self.expert_to_layer = {}

        for module_name, module in model.named_modules():
            if not isinstance(module, TopKMoE):
                continue
            layer_name = module_name or "moe"
            self.layers[layer_name] = module
            module._diagnostic_callback = self._make_route_callback(layer_name)

        for expert_name in self.experts:
            self.expert_to_layer[expert_name] = expert_name.rsplit(".experts.", 1)[0]

        self.begin_batch()
        self.total_expert = {}
        self.total_layer = {}
        self.total_grad = {}
        self.total_router_grad = {}
        self.successful_steps = 0

        self.expert_stats = {}
        self.layer_stats = {}
        self.token_counts = {}
        self.active = set()

    @staticmethod
    def _zero_vector(reference, size):
        return torch.zeros(size, device=reference.device, dtype=torch.float32)

    def _make_route_callback(self, layer_name):
        def record(topk_indices, topk_gates, router_probs):
            indices = topk_indices.reshape(-1).to(dtype=torch.long)
            gates = topk_gates.reshape(-1).float()
            num_experts = router_probs.shape[-1]
            device = indices.device

            token_counts = torch.bincount(indices, minlength=num_experts).float()
            if not self.collect_diagnostics:
                for expert_id in range(num_experts):
                    expert_name = f"{layer_name}.experts.{expert_id}"
                    values = {"token_count": token_counts[expert_id]}
                    if expert_name not in self.batch_expert:
                        self.batch_expert[expert_name] = {
                            key: value.clone() for key, value in values.items()
                        }
                    else:
                        self.batch_expert[expert_name]["token_count"] += values["token_count"]
                return

            gate_mass = self._zero_vector(router_probs, num_experts)
            gate_mass.scatter_add_(0, indices, gates)

            cls_indices = topk_indices[:, 0, :].reshape(-1).long()
            cls_counts = torch.bincount(cls_indices, minlength=num_experts).float()
            cls_gate_mass = self._zero_vector(router_probs, num_experts)
            cls_gate_mass.scatter_add_(
                0, cls_indices, topk_gates[:, 0, :].reshape(-1).float()
            )

            if topk_indices.shape[1] > 1:
                patch_indices = topk_indices[:, 1:, :].reshape(-1).long()
                patch_counts = torch.bincount(
                    patch_indices, minlength=num_experts
                ).float()
                patch_gate_mass = self._zero_vector(router_probs, num_experts)
                patch_gate_mass.scatter_add_(
                    0, patch_indices, topk_gates[:, 1:, :].reshape(-1).float()
                )
            else:
                patch_counts = self._zero_vector(router_probs, num_experts)
                patch_gate_mass = self._zero_vector(router_probs, num_experts)

            detached_probs = router_probs.detach().float()
            router_prob_mass = detached_probs.sum(dim=(0, 1))
            entropy_sum = -(
                detached_probs * detached_probs.clamp_min(1e-12).log()
            ).sum(dim=-1).sum()
            token_positions = torch.tensor(
                router_probs.shape[0] * router_probs.shape[1],
                device=device,
                dtype=torch.float32,
            )

            layer_values = {
                "router_prob_mass": router_prob_mass,
                "router_entropy_sum": entropy_sum,
                "token_positions": token_positions,
            }
            if layer_name not in self.batch_layer:
                self.batch_layer[layer_name] = {
                    key: value.clone() for key, value in layer_values.items()
                }
            else:
                for key, value in layer_values.items():
                    self.batch_layer[layer_name][key] += value

            for expert_id in range(num_experts):
                expert_name = f"{layer_name}.experts.{expert_id}"
                values = {
                    "token_count": token_counts[expert_id],
                    "cls_token_count": cls_counts[expert_id],
                    "patch_token_count": patch_counts[expert_id],
                    "gate_mass": gate_mass[expert_id],
                    "cls_gate_mass": cls_gate_mass[expert_id],
                    "patch_gate_mass": patch_gate_mass[expert_id],
                    "router_prob_mass": router_prob_mass[expert_id],
                }
                if expert_name not in self.batch_expert:
                    self.batch_expert[expert_name] = {
                        key: value.clone() for key, value in values.items()
                    }
                else:
                    for key, value in values.items():
                        self.batch_expert[expert_name][key] += value

        return record

    def begin_batch(self):
        self.batch_expert = {}
        self.batch_layer = {}
        self.batch_grad = {}
        self.batch_router_grad = {}

    @staticmethod
    def _grad_norm(parameters, device):
        squared_norm = None
        for parameter in parameters:
            grad = parameter.grad
            if grad is None:
                continue
            term = grad.detach().float().pow(2).sum()
            squared_norm = term if squared_norm is None else squared_norm + term
        if squared_norm is None:
            return torch.zeros((), device=device, dtype=torch.float32)
        return squared_norm.sqrt()

    def record_gradients(self):
        """Record pre-clipping gradient norms for this optimizer step."""
        if not self.collect_diagnostics:
            return
        for expert_name, expert in self.experts.items():
            parameters = list(expert.named_parameters())
            device = next(expert.parameters()).device
            ffn_params = [
                parameter for name, parameter in parameters
                if not name.startswith("head.")
            ]
            head_params = [
                parameter for name, parameter in parameters
                if name.startswith("head.")
            ]
            self.batch_grad[expert_name] = {
                "grad_norm": self._grad_norm(
                    [parameter for _, parameter in parameters], device
                ),
                "ffn_grad_norm": self._grad_norm(ffn_params, device),
                "head_grad_norm": self._grad_norm(head_params, device),
            }

        for layer_name, module in self.layers.items():
            device = module.router.weight.device
            self.batch_router_grad[layer_name] = self._grad_norm(
                module.router.parameters(), device
            )

    @staticmethod
    def _accumulate_nested(target, source):
        for name, values in source.items():
            if name not in target:
                target[name] = {
                    key: value.detach().clone() for key, value in values.items()
                }
            else:
                for key, value in values.items():
                    target[name][key] += value.detach()

    def finish_step(self):
        """Commit this batch only after its optimizer step succeeds."""
        self._accumulate_nested(self.total_expert, self.batch_expert)
        self._accumulate_nested(self.total_layer, self.batch_layer)

        if self.collect_diagnostics:
            for expert_name, expert in self.experts.items():
                values = self.batch_grad.get(expert_name)
                if values is None:
                    device = next(expert.parameters()).device
                    values = {
                        key: torch.zeros((), device=device)
                        for key in ("grad_norm", "ffn_grad_norm", "head_grad_norm")
                    }
                if expert_name not in self.total_grad:
                    self.total_grad[expert_name] = {
                        key: value.detach().clone() for key, value in values.items()
                    }
                else:
                    for key, value in values.items():
                        self.total_grad[expert_name][key] += value.detach()

            for layer_name, module in self.layers.items():
                value = self.batch_router_grad.get(layer_name)
                if value is None:
                    value = torch.zeros((), device=module.router.weight.device)
                if layer_name not in self.total_router_grad:
                    self.total_router_grad[layer_name] = value.detach().clone()
                else:
                    self.total_router_grad[layer_name] += value.detach()

        self.successful_steps += 1

    @staticmethod
    def _as_float(value):
        return float(value.detach().cpu().item())

    def close(self):
        for module in self.layers.values():
            module._diagnostic_callback = None

        self.active = {
            name for name, values in self.total_expert.items()
            if name in self.trainable_experts
            and self._as_float(values["token_count"]) > 0
        }

        layer_token_positions = {
            layer_name: self._as_float(values["token_positions"])
            for layer_name, values in self.total_layer.items()
        }

        for expert_name in self.experts:
            values = self.total_expert.get(expert_name, {})
            layer_name = self.expert_to_layer[expert_name]
            positions = layer_token_positions.get(layer_name, 0.0)
            grad_values = self.total_grad.get(expert_name, {})
            token_count = self._as_float(
                values.get("token_count", torch.tensor(0.0))
            )
            self.expert_stats[expert_name] = {
                "token_count": int(round(token_count)),
                "cls_token_count": int(round(self._as_float(
                    values.get("cls_token_count", torch.tensor(0.0))
                ))),
                "patch_token_count": int(round(self._as_float(
                    values.get("patch_token_count", torch.tensor(0.0))
                ))),
                "gate_mass": self._as_float(
                    values.get("gate_mass", torch.tensor(0.0))
                ),
                "cls_gate_mass": self._as_float(
                    values.get("cls_gate_mass", torch.tensor(0.0))
                ),
                "patch_gate_mass": self._as_float(
                    values.get("patch_gate_mass", torch.tensor(0.0))
                ),
                "router_prob_mass": self._as_float(
                    values.get("router_prob_mass", torch.tensor(0.0))
                ),
                "mean_selected_gate": (
                    self._as_float(values["gate_mass"]) / token_count
                    if token_count > 0 and "gate_mass" in values else 0.0
                ),
                "mean_router_probability": (
                    self._as_float(values["router_prob_mass"]) / positions
                    if positions > 0 and "router_prob_mass" in values else 0.0
                ),
                "grad_norm_mean": (
                    self._as_float(grad_values["grad_norm"]) / self.successful_steps
                    if self.successful_steps and "grad_norm" in grad_values else 0.0
                ),
                "ffn_grad_norm_mean": (
                    self._as_float(grad_values["ffn_grad_norm"]) / self.successful_steps
                    if self.successful_steps and "ffn_grad_norm" in grad_values else 0.0
                ),
                "head_grad_norm_mean": (
                    self._as_float(grad_values["head_grad_norm"]) / self.successful_steps
                    if self.successful_steps and "head_grad_norm" in grad_values else 0.0
                ),
            }

        for layer_name, module in self.layers.items():
            values = self.total_layer.get(layer_name, {})
            positions = layer_token_positions.get(layer_name, 0.0)
            expert_names = [
                f"{layer_name}.experts.{expert_id}"
                for expert_id in range(module.num_experts)
            ]
            counts = torch.tensor(
                [self.expert_stats[name]["token_count"] for name in expert_names],
                dtype=torch.float32,
            )
            importance = torch.tensor(
                [self.expert_stats[name]["mean_router_probability"] for name in expert_names],
                dtype=torch.float32,
            )

            def coefficient_of_variation(vector):
                mean = float(vector.mean().item()) if vector.numel() else 0.0
                if mean <= 1e-12:
                    return 0.0
                return float((vector.std(unbiased=False) / mean).item())

            entropy_sum = self._as_float(
                values.get("router_entropy_sum", torch.tensor(0.0))
            )
            router_grad = self.total_router_grad.get(layer_name)
            self.layer_stats[layer_name] = {
                "token_positions": int(round(positions)),
                "router_entropy": entropy_sum / positions if positions > 0 else 0.0,
                "router_load_cv": coefficient_of_variation(counts),
                "router_importance_cv": coefficient_of_variation(importance),
                "router_grad_norm_mean": (
                    self._as_float(router_grad) / self.successful_steps
                    if self.successful_steps and router_grad is not None else 0.0
                ),
                "successful_optimizer_steps": self.successful_steps,
            }

        self.token_counts = {
            name: values["token_count"] for name, values in self.expert_stats.items()
        }
        return frozenset(self.active)
