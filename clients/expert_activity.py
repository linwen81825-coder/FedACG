"""Collect committed expert exposure, router and gradient diagnostics.

All statistics are observational. Batch measurements are committed only after
a successful local optimizer step, matching the existing AMP-aware exposure
counter and leaving the training/aggregation path unchanged.
"""
import math
from collections import defaultdict

import torch
import torch.nn.functional as F

from models.expert_parameters import named_switch_experts
from models.switch_transformer import TopKMoE


class ExpertActivity:
    """Observe per-expert dispatch and per-layer router behavior locally."""

    EPS = 1e-12

    def __init__(self, model, diagnostics=False):
        self.diagnostics = bool(diagnostics)
        self.batch = set()
        self.active = set()
        self.batch_token_counts = defaultdict(int)
        self.token_counts = defaultdict(int)
        self.handles = []
        self.router_handles = []

        self.expert_modules = dict(named_switch_experts(model))
        self.layer_modules = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, TopKMoE)
        }
        if not self.expert_modules:
            raise ValueError("Expert activity requires Switch Transformer experts")

        self._reset_batch()
        self._reset_totals()

        # Register every expert, including frozen experts: routing exposure is
        # a forward-pass property, not a gradient-presence property.
        for name, expert in self.expert_modules.items():
            self.handles.append(expert.register_forward_hook(self._expert_hook(name)))

        if self.diagnostics:
            for layer_name, module in self.layer_modules.items():
                self.router_handles.append(
                    module.router.register_forward_hook(
                        self._router_hook(layer_name, module)
                    )
                )

    def _reset_batch(self):
        self.batch.clear()
        self.batch_token_counts.clear()
        self.batch_router = {}
        self.batch_expert_gradients = {}
        self.batch_router_gradients = {}

    def _reset_totals(self):
        self.successful_optimizer_steps = 0
        self.expert_totals = {
            name: {
                "active_optimizer_steps": 0,
                "ffn_grad_norm_sum": 0.0,
                "ffn_grad_observations": 0,
                "head_grad_norm_sum": 0.0,
                "head_grad_observations": 0,
                "total_grad_norm_sum": 0.0,
                "total_grad_observations": 0,
            }
            for name in self.expert_modules
        }
        self.layer_totals = {
            name: {
                "token_positions": 0,
                "entropy_sum": 0.0,
                "normalized_entropy_sum": 0.0,
                "router_probability_mass": [0.0] * module.num_experts,
                "dispatch_counts": [0] * module.num_experts,
                "cls_dispatch_counts": [0] * module.num_experts,
                "patch_dispatch_counts": [0] * module.num_experts,
                "gate_mass": [0.0] * module.num_experts,
                "router_grad_norm_sum": 0.0,
                "router_grad_observations": 0,
            }
            for name, module in self.layer_modules.items()
        }

    def _expert_hook(self, name):
        def record(module, inputs, output):
            if not module.training:
                return
            self.batch.add(name)
            if inputs and hasattr(inputs[0], "shape") and len(inputs[0].shape) > 0:
                self.batch_token_counts[name] += int(inputs[0].shape[0])
        return record

    def _router_hook(self, layer_name, moe_module):
        def record(router, inputs, logits):
            if not moe_module.training or logits is None or logits.ndim != 3:
                return
            with torch.no_grad():
                logits = logits.detach().float()
                batch_size, token_positions, num_experts = logits.shape
                probabilities = F.softmax(logits, dim=-1)
                topk_logits, topk_indices = torch.topk(
                    logits, k=moe_module.top_k, dim=-1
                )
                selected_gates = F.softmax(topk_logits, dim=-1)

                flat_indices = topk_indices.reshape(-1)
                flat_gates = selected_gates.reshape(-1)
                dispatch_counts = torch.bincount(
                    flat_indices, minlength=num_experts
                )
                cls_indices = topk_indices[:, 0, :].reshape(-1)
                patch_indices = topk_indices[:, 1:, :].reshape(-1)
                cls_counts = torch.bincount(cls_indices, minlength=num_experts)
                patch_counts = torch.bincount(
                    patch_indices, minlength=num_experts
                )
                gate_mass = torch.zeros(
                    num_experts, device=logits.device, dtype=torch.float32
                )
                gate_mass.scatter_add_(0, flat_indices, flat_gates)

                entropy = -(
                    probabilities
                    * probabilities.clamp_min(self.EPS).log()
                ).sum(dim=-1)
                stats = self.batch_router.setdefault(
                    layer_name,
                    {
                        "token_positions": 0,
                        "entropy_sum": 0.0,
                        "normalized_entropy_sum": 0.0,
                        "router_probability_mass": [0.0] * num_experts,
                        "dispatch_counts": [0] * num_experts,
                        "cls_dispatch_counts": [0] * num_experts,
                        "patch_dispatch_counts": [0] * num_experts,
                        "gate_mass": [0.0] * num_experts,
                    },
                )
                stats["token_positions"] += int(batch_size * token_positions)
                entropy_sum = float(entropy.sum().item())
                stats["entropy_sum"] += entropy_sum
                stats["normalized_entropy_sum"] += (
                    entropy_sum / math.log(num_experts)
                    if num_experts > 1 else 0.0
                )

                vectors = {
                    "router_probability_mass": probabilities.sum(dim=(0, 1)),
                    "dispatch_counts": dispatch_counts,
                    "cls_dispatch_counts": cls_counts,
                    "patch_dispatch_counts": patch_counts,
                    "gate_mass": gate_mass,
                }
                for key, values in vectors.items():
                    values = values.detach().cpu().tolist()
                    stats[key] = [
                        old + (int(value) if key.endswith("counts") else float(value))
                        for old, value in zip(stats[key], values)
                    ]
        return record

    def begin_batch(self):
        self._reset_batch()

    @staticmethod
    def _gradient_norm(parameters):
        squared_norm = 0.0
        observed = False
        for parameter in parameters:
            if parameter.grad is None:
                continue
            observed = True
            squared_norm += float(
                parameter.grad.detach().float().pow(2).sum().item()
            )
        return math.sqrt(squared_norm) if observed else None

    def record_gradients(self, model=None):
        """Snapshot unscaled, pre-clipping gradients for the current batch."""
        if not self.diagnostics:
            return
        for name, expert in self.expert_modules.items():
            ffn_parameters = []
            head_parameters = []
            for parameter_name, parameter in expert.named_parameters():
                if "head" in parameter_name.split("."):
                    head_parameters.append(parameter)
                else:
                    ffn_parameters.append(parameter)
            ffn_norm = self._gradient_norm(ffn_parameters)
            head_norm = self._gradient_norm(head_parameters)
            available = [value for value in (ffn_norm, head_norm) if value is not None]
            total_norm = (
                math.sqrt(sum(value * value for value in available))
                if available else None
            )
            self.batch_expert_gradients[name] = {
                "ffn": ffn_norm,
                "head": head_norm,
                "total": total_norm,
            }

        for layer_name, module in self.layer_modules.items():
            self.batch_router_gradients[layer_name] = self._gradient_norm(
                module.router.parameters()
            )

    def finish_step(self):
        """Commit this batch's exposure/statistics after a successful step."""
        self.active.update(self.batch)
        self.successful_optimizer_steps += 1

        for name in self.expert_modules:
            self.token_counts[name] += int(self.batch_token_counts.get(name, 0))
            totals = self.expert_totals[name]
            if name in self.batch:
                totals["active_optimizer_steps"] += 1

            gradients = self.batch_expert_gradients.get(name, {})
            if name in self.batch:
                for key, field in (
                    ("ffn", "ffn_grad_norm"),
                    ("head", "head_grad_norm"),
                    ("total", "total_grad_norm"),
                ):
                    value = gradients.get(key)
                    if value is not None and math.isfinite(value):
                        totals[field + "_sum"] += value
                        totals[field + "_observations"] += 1

        if not self.diagnostics:
            return

        for layer_name, batch_stats in self.batch_router.items():
            totals = self.layer_totals[layer_name]
            totals["token_positions"] += batch_stats["token_positions"]
            totals["entropy_sum"] += batch_stats["entropy_sum"]
            totals["normalized_entropy_sum"] += batch_stats[
                "normalized_entropy_sum"
            ]
            for key in (
                "router_probability_mass",
                "dispatch_counts",
                "cls_dispatch_counts",
                "patch_dispatch_counts",
                "gate_mass",
            ):
                totals[key] = [
                    old + new
                    for old, new in zip(totals[key], batch_stats[key])
                ]

            grad_norm = self.batch_router_gradients.get(layer_name)
            if grad_norm is not None and math.isfinite(grad_norm):
                totals["router_grad_norm_sum"] += grad_norm
                totals["router_grad_observations"] += 1

    @staticmethod
    def _coefficient_of_variation(values):
        values = [float(value) for value in values]
        if not values:
            return 0.0
        mean_value = sum(values) / len(values)
        if mean_value <= 0:
            return 0.0
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        return math.sqrt(variance) / mean_value

    @staticmethod
    def _mean(total, count):
        return total / count if count else None

    def summary(self):
        """Return compact Python scalars for queue transport to the server."""
        layer_stats = {}
        for layer_name, totals in self.layer_totals.items():
            token_positions = totals["token_positions"]
            probabilities = [
                value / token_positions if token_positions else 0.0
                for value in totals["router_probability_mass"]
            ]
            layer_stats[layer_name] = {
                "token_positions": token_positions,
                "router_entropy": self._mean(
                    totals["entropy_sum"], token_positions
                ),
                "normalized_router_entropy": self._mean(
                    totals["normalized_entropy_sum"], token_positions
                ),
                "router_load_cv": self._coefficient_of_variation(
                    totals["dispatch_counts"]
                ),
                "router_importance_cv": self._coefficient_of_variation(
                    probabilities
                ),
                "router_grad_norm_mean": self._mean(
                    totals["router_grad_norm_sum"],
                    totals["router_grad_observations"],
                ),
                "router_grad_observations": int(
                    totals["router_grad_observations"]
                ),
                "router_probability_mass": list(
                    totals["router_probability_mass"]
                ),
                "dispatch_counts": list(totals["dispatch_counts"]),
            }

        expert_stats = {}
        for name in self.expert_modules:
            layer_name, expert_id = name.rsplit(".experts.", 1)
            index = int(expert_id)
            layer = self.layer_totals.get(layer_name, {})
            router_probabilities = layer.get("router_probability_mass", [])
            layer_token_positions = layer.get("token_positions", 0)
            probability_mass = (
                router_probabilities[index]
                if index < len(router_probabilities) else 0.0
            )
            dispatch_counts = layer.get("dispatch_counts", [])
            cls_counts = layer.get("cls_dispatch_counts", [])
            patch_counts = layer.get("patch_dispatch_counts", [])
            gate_masses = layer.get("gate_mass", [])
            token_count = int(self.token_counts.get(name, 0))
            totals = self.expert_totals[name]
            expert_stats[name] = {
                "token_count": token_count,
                "cls_dispatch_count": (
                    int(cls_counts[index]) if index < len(cls_counts) else 0
                ),
                "patch_dispatch_count": (
                    int(patch_counts[index]) if index < len(patch_counts) else 0
                ),
                "router_dispatch_count": (
                    int(dispatch_counts[index]) if index < len(dispatch_counts) else 0
                ),
                "gate_mass": (
                    float(gate_masses[index]) if index < len(gate_masses) else 0.0
                ),
                "mean_selected_gate": (
                    float(gate_masses[index]) / token_count if token_count else None
                ),
                "router_probability_mass": float(probability_mass),
                "mean_router_probability": (
                    float(probability_mass) / layer_token_positions
                    if layer_token_positions else None
                ),
                "active_optimizer_steps": int(totals["active_optimizer_steps"]),
                "ffn_grad_norm_mean": self._mean(
                    totals["ffn_grad_norm_sum"],
                    totals["ffn_grad_norm_observations"],
                ),
                "ffn_grad_observations": int(
                    totals["ffn_grad_norm_observations"]
                ),
                "head_grad_norm_mean": self._mean(
                    totals["head_grad_norm_sum"],
                    totals["head_grad_norm_observations"],
                ),
                "head_grad_observations": int(
                    totals["head_grad_norm_observations"]
                ),
                "total_grad_norm_mean": self._mean(
                    totals["total_grad_norm_sum"],
                    totals["total_grad_norm_observations"],
                ),
                "total_grad_observations": int(
                    totals["total_grad_norm_observations"]
                ),
            }

        return {
            "experts": expert_stats,
            "layers": layer_stats,
            "successful_optimizer_steps": int(self.successful_optimizer_steps),
        }

    def close(self):
        for handle in self.handles + self.router_handles:
            handle.remove()
        self.handles.clear()
        self.router_handles.clear()
        return frozenset(self.active)
