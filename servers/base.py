#!/usr/bin/env python
# coding: utf-8
import copy
import logging
import math
import re

import torch

from servers.build import SERVER_REGISTRY

logger = logging.getLogger(__name__)


@SERVER_REGISTRY.register()
class Server():

    def __init__(self, args):
        self.args = args

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        client_count = len(client_ids)
        for param_key in local_weights:
            local_weights[param_key] = sum(local_weights[param_key]) / client_count
        return local_weights


@SERVER_REGISTRY.register()
class ServerM(Server):

    @staticmethod
    def _is_expert_state_key(param_key):
        # ResNet18_MoE: fc.* is Expert 0; expert_heads.* are Experts 1..N-1.
        return (
            param_key.startswith("fc.")
            or param_key.startswith("expert_heads.")
        )

    @staticmethod
    def _expert_index_from_state_key(param_key):
        if param_key.startswith("fc."):
            return 0
        match = re.match(r"^expert_heads\.(\d+)\.", param_key)
        if match is not None:
            return int(match.group(1)) + 1
        return None

    def _is_moe_fedacg(self):
        return (
            bool(self.args.server.get("FedACG", False))
            and bool(self.args.model.get("moe", False))
        )

    def set_momentum(self, model):
        state_dict = model.state_dict()

        self.expert_global_delta = {}
        self.expert_global_momentum = {}
        self.expert_state_keys = {}
        self.expert_momentum_beta = {}
        # Per-Expert EMA of cosine similarity; None means no valid observation yet.
        self.expert_cosine_ema = {}
        self.expert_round = 0
        self.last_expert_stats = {}

        if self._is_moe_fedacg():
            # Expert-specific adaptive coefficients are independent from
            # server.momentum, which remains unchanged for Backbone + Router.
            self.expert_momentum_high = float(
                self.args.server.get(
                    "expert_momentum_high", self.args.server.momentum
                )
            )
            self.expert_momentum_low = float(
                self.args.server.get("expert_momentum_low", 0.3)
            )
            self.expert_momentum_cosine_ema_decay = float(
                self.args.server.get("expert_momentum_cosine_ema_decay", 0.8)
            )
            self.expert_momentum_down_threshold = float(
                self.args.server.get("expert_momentum_down_threshold", -0.2)
            )
            self.expert_momentum_up_threshold = float(
                self.args.server.get("expert_momentum_up_threshold", 0.2)
            )
            self.expert_momentum_eps = float(
                self.args.server.get("expert_momentum_eps", 1e-12)
            )

            if not (
                0.0 <= self.expert_momentum_low
                <= self.expert_momentum_high < 1.0
            ):
                raise ValueError(
                    "Expert momentum must satisfy "
                    "0 <= expert_momentum_low <= expert_momentum_high < 1."
                )
            if not 0.0 <= self.expert_momentum_cosine_ema_decay < 1.0:
                raise ValueError(
                    "expert_momentum_cosine_ema_decay must be in [0, 1)."
                )
            if not (
                -1.0
                <= self.expert_momentum_down_threshold
                < self.expert_momentum_up_threshold
                <= 1.0
            ):
                raise ValueError(
                    "Expert momentum hysteresis thresholds must satisfy "
                    "-1 <= down_threshold < up_threshold <= 1."
                )
            if self.expert_momentum_eps <= 0.0:
                raise ValueError("expert_momentum_eps must be positive.")

            # Backbone + Router retain the original FedACG momentum state.
            shared_keys = [
                key for key in state_dict
                if not self._is_expert_state_key(key)
            ]

            # Each Expert maintains independent delta and momentum tensors.
            for key in state_dict:
                expert_idx = self._expert_index_from_state_key(key)
                if expert_idx is not None:
                    self.expert_state_keys.setdefault(expert_idx, []).append(key)

            if not shared_keys:
                raise RuntimeError(
                    "MoE + FedACG enabled, but no Backbone/Router keys were found."
                )
            if not self.expert_state_keys:
                raise RuntimeError(
                    "MoE + FedACG enabled, but no Expert keys were found."
                )

            self.global_delta = {
                key: torch.zeros_like(state_dict[key])
                for key in shared_keys
            }
            self.global_momentum = {
                key: torch.zeros_like(state_dict[key])
                for key in shared_keys
            }

            for expert_idx, keys in self.expert_state_keys.items():
                self.expert_global_delta[expert_idx] = {
                    key: torch.zeros_like(state_dict[key])
                    for key in keys
                }
                self.expert_global_momentum[expert_idx] = {
                    key: torch.zeros_like(state_dict[key])
                    for key in keys
                }
                # Start each Expert at beta_high. Round 1 has no reliable
                # previous direction observation to justify lowering beta.
                self.expert_momentum_beta[expert_idx] = (
                    self.expert_momentum_high
                )
                self.expert_cosine_ema[expert_idx] = None
        else:
            # Preserve original full-model behavior for non-MoE FedACG / FedAvgM.
            all_keys = list(state_dict.keys())
            self.global_delta = {
                key: torch.zeros_like(state_dict[key])
                for key in all_keys
            }
            self.global_momentum = {
                key: torch.zeros_like(state_dict[key])
                for key in all_keys
            }

    @torch.no_grad()
    def FedACG_lookahead(self, model):
        sending_model_dict = copy.deepcopy(model.state_dict())

        # Original FedACG Lookahead for Backbone + Router: unchanged.
        backbone_router_beta = float(self.args.server.momentum)
        for key in self.global_momentum:
            sending_model_dict[key] += (
                backbone_router_beta * self.global_momentum[key]
            )

        # Each Expert uses its coefficient for THIS round's Lookahead.
        # The exact same coefficient is used in the momentum update below.
        if self._is_moe_fedacg():
            for expert_idx, expert_momentum in self.expert_global_momentum.items():
                beta_used = self.expert_momentum_beta[expert_idx]
                for key, momentum in expert_momentum.items():
                    sending_model_dict[key] += beta_used * momentum

        model.load_state_dict(sending_model_dict)
        return copy.deepcopy(model)

    @staticmethod
    def _tensor_group_norm(tensors):
        squared_norm = 0.0
        for tensor in tensors:
            squared_norm += float(
                torch.sum(tensor.detach().float() ** 2).item()
            )
        return math.sqrt(squared_norm)

    @staticmethod
    def _group_cosine(left_tensors, right_tensors, left_norm, right_norm):
        if left_norm <= 0.0 or right_norm <= 0.0:
            return None

        dot_product = 0.0
        for left, right in zip(left_tensors, right_tensors):
            dot_product += float(
                torch.sum(
                    left.detach().float() * right.detach().float()
                ).item()
            )
        cosine = dot_product / (left_norm * right_norm)
        return max(-1.0, min(1.0, cosine))

    def _next_expert_beta(self, beta_used, cosine_ema):
        """
        Scheme A: EMA-smoothed cosine + state-dependent hysteresis.

        - While beta is high, lower it only when the smoothed cosine crosses
          the negative down-threshold.
        - While beta is low, restore it only when the smoothed cosine crosses
          the positive up-threshold.
        - Between the thresholds, retain the current state.
        The returned beta is used from the NEXT communication round.
        """
        if cosine_ema is None:
            return beta_used

        beta_midpoint = (
            self.expert_momentum_high + self.expert_momentum_low
        ) / 2.0

        if beta_used >= beta_midpoint:
            if cosine_ema < self.expert_momentum_down_threshold:
                return self.expert_momentum_low
            return beta_used

        if cosine_ema > self.expert_momentum_up_threshold:
            return self.expert_momentum_high
        return beta_used

    def _log_expert_adaptation(self):
        # Detailed per-Expert diagnostics every 10 MoE communication rounds.
        if self.expert_round % 10 != 0:
            return

        entries = []
        for expert_idx in sorted(self.last_expert_stats):
            stats = self.last_expert_stats[expert_idx]

            def fmt(value):
                return "NA" if value is None else f"{value:.3e}"

            cosine = stats["cosine"]
            cosine_text = "NA" if cosine is None else f"{cosine:.3f}"
            cosine_ema = stats["cosine_ema"]
            cosine_ema_text = (
                "NA" if cosine_ema is None else f"{cosine_ema:.3f}"
            )
            entries.append(
                f"E{expert_idx}"
                f"(active={stats['active_clients']},"
                f"beta={stats['beta_used']:.2f}->{stats['beta_next']:.2f},"
                f"cos={cosine_text},"
                f"cos_ema={cosine_ema_text},"
                f"delta={fmt(stats['delta_norm'])},"
                f"old_m={fmt(stats['old_momentum_norm'])},"
                f"new_m={fmt(stats['momentum_norm'])},"
                f"upd/m={fmt(stats['update_momentum_ratio'])})"
            )

        logger.info(
            "[ExpertAdaptiveMomentum] Round %d: %s",
            self.expert_round,
            " | ".join(entries),
        )

    def aggregate(
        self,
        local_weights,
        local_deltas,
        client_ids,
        model_dict,
        current_lr,
        local_expert_activations=None,
    ):
        client_count = len(client_ids)
        if client_count == 0:
            return local_weights

        use_activation_aware_expert_fedacg = (
            self._is_moe_fedacg()
            and local_expert_activations is not None
        )

        if use_activation_aware_expert_fedacg:
            if len(local_expert_activations) != client_count:
                raise ValueError(
                    "The number of Expert-activation records does not match "
                    f"selected clients: {len(local_expert_activations)} vs {client_count}."
                )
            local_expert_activations = [
                set(active_experts)
                for active_experts in local_expert_activations
            ]
            self.expert_round += 1

        # Backbone + Router: all selected clients have equal weight.
        # Expert e: only clients that actually activated e have equal weight.
        for param_key in local_weights:
            expert_idx = (
                self._expert_index_from_state_key(param_key)
                if use_activation_aware_expert_fedacg
                else None
            )

            if expert_idx is None:
                local_weights[param_key] = (
                    sum(local_weights[param_key]) / client_count
                )
                continue

            active_positions = [
                client_pos
                for client_pos, active_experts in enumerate(local_expert_activations)
                if expert_idx in active_experts
            ]

            if active_positions:
                active_weights = [
                    local_weights[param_key][client_pos]
                    for client_pos in active_positions
                ]
                local_weights[param_key] = (
                    sum(active_weights) / len(active_weights)
                )
            else:
                # model_dict is the pre-Lookahead global state. An inactive
                # Expert must not retain a temporary Lookahead displacement.
                local_weights[param_key] = model_dict[param_key]

        if self.args.server.momentum > 0:

            if not self.args.server.get("FedACG"):
                # Original FedAvgM behavior (unchanged).
                for param_key in local_weights:
                    local_weights[param_key] += (
                        self.args.server.momentum
                        * self.global_momentum[param_key]
                    )

            # Original FedACG momentum for Backbone + Router (unchanged).
            for param_key in self.global_delta:
                self.global_delta[param_key] = (
                    sum(local_deltas[param_key]) / client_count
                )
                self.global_momentum[param_key] = (
                    self.args.server.momentum
                    * self.global_momentum[param_key]
                    + self.global_delta[param_key]
                )

            self.last_expert_stats = {}
            if use_activation_aware_expert_fedacg:
                for expert_idx, expert_keys in self.expert_state_keys.items():
                    active_positions = [
                        client_pos
                        for client_pos, active_experts in enumerate(local_expert_activations)
                        if expert_idx in active_experts
                    ]

                    beta_used = self.expert_momentum_beta[expert_idx]
                    old_momentum_tensors = [
                        self.expert_global_momentum[expert_idx][key]
                        for key in expert_keys
                    ]
                    old_momentum_norm = self._tensor_group_norm(
                        old_momentum_tensors
                    )

                    if active_positions:
                        delta_tensors = []
                        for key in expert_keys:
                            # Equal average over clients that activated this Expert.
                            expert_delta = (
                                sum(
                                    local_deltas[key][client_pos]
                                    for client_pos in active_positions
                                )
                                / len(active_positions)
                            )
                            delta_tensors.append(expert_delta)
                            self.expert_global_delta[expert_idx][key] = (
                                expert_delta.detach().clone()
                            )

                        delta_norm = self._tensor_group_norm(delta_tensors)
                        cosine = self._group_cosine(
                            delta_tensors,
                            old_momentum_tensors,
                            delta_norm,
                            old_momentum_norm,
                        )

                        # Update the direction signal only when this round
                        # provides a valid cosine observation. Invalid or
                        # missing observations do not trigger beta changes.
                        cosine_ema = self.expert_cosine_ema[expert_idx]
                        if cosine is not None:
                            if cosine_ema is None:
                                cosine_ema = cosine
                            else:
                                decay = self.expert_momentum_cosine_ema_decay
                                cosine_ema = (
                                    decay * cosine_ema
                                    + (1.0 - decay) * cosine
                                )
                            self.expert_cosine_ema[expert_idx] = cosine_ema

                        # Update with beta_used, the SAME coefficient used by
                        # this round's Expert Lookahead.
                        for key, expert_delta in zip(expert_keys, delta_tensors):
                            old_momentum = self.expert_global_momentum[expert_idx][key]
                            self.expert_global_momentum[expert_idx][key] = (
                                beta_used * old_momentum + expert_delta
                            )

                        new_momentum_norm = self._tensor_group_norm([
                            self.expert_global_momentum[expert_idx][key]
                            for key in expert_keys
                        ])

                        effective_history_norm = beta_used * old_momentum_norm
                        if effective_history_norm > self.expert_momentum_eps:
                            update_momentum_ratio = (
                                delta_norm / effective_history_norm
                            )
                        else:
                            update_momentum_ratio = None

                        # Current delta is only available AFTER local training.
                        # Therefore this decision changes beta for NEXT round.
                        beta_next = (
                            self._next_expert_beta(beta_used, cosine_ema)
                            if cosine is not None
                            else beta_used
                        )
                        self.expert_momentum_beta[expert_idx] = beta_next

                        adapted = abs(beta_next - beta_used) > 1e-12
                        self.last_expert_stats[expert_idx] = {
                            "active_clients": len(active_positions),
                            "beta_used": beta_used,
                            "beta_next": beta_next,
                            "adapted": adapted,
                            "delta_norm": delta_norm,
                            "old_momentum_norm": old_momentum_norm,
                            "momentum_norm": new_momentum_norm,
                            "cosine": cosine,
                            "cosine_ema": cosine_ema,
                            "update_momentum_ratio": update_momentum_ratio,
                        }

                        if adapted:
                            logger.info(
                                "[ExpertMomentumAdapt] Round %d Expert %d: "
                                "cosine=%.4f, cosine_ema=%.4f, "
                                "beta %.2f -> %.2f",
                                self.expert_round,
                                expert_idx,
                                cosine,
                                cosine_ema,
                                beta_used,
                                beta_next,
                            )
                    else:
                        # Inactive Expert:
                        # - freeze its parameter at the pre-Lookahead value;
                        # - decay momentum with this round's beta;
                        # - keep beta because no direction observation exists.
                        for key in expert_keys:
                            self.expert_global_delta[expert_idx][key].zero_()
                            old_momentum = self.expert_global_momentum[expert_idx][key]
                            self.expert_global_momentum[expert_idx][key] = (
                                beta_used * old_momentum
                            )

                        decayed_momentum_norm = self._tensor_group_norm([
                            self.expert_global_momentum[expert_idx][key]
                            for key in expert_keys
                        ])
                        self.last_expert_stats[expert_idx] = {
                            "active_clients": 0,
                            "beta_used": beta_used,
                            "beta_next": beta_used,
                            "adapted": False,
                            "delta_norm": None,
                            "old_momentum_norm": old_momentum_norm,
                            "momentum_norm": decayed_momentum_norm,
                            "cosine": None,
                            "cosine_ema": self.expert_cosine_ema[expert_idx],
                            "update_momentum_ratio": None,
                        }

                self._log_expert_adaptation()

        return local_weights


@SERVER_REGISTRY.register()
class ServerAdam(Server):

    def set_momentum(self, model):
        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta:
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum:
            global_momentum[key] = torch.zeros_like(global_momentum[key])

        global_v = copy.deepcopy(model.state_dict())
        for key in global_v:
            global_v[key] = torch.zeros_like(global_v[key]) + (
                self.args.server.tau * self.args.server.tau
            )

        self.global_delta = global_delta
        self.global_momentum = global_momentum
        self.global_v = global_v

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        client_count = len(client_ids)
        server_lr = self.args.trainer.global_lr

        for param_key in local_deltas:
            self.global_delta[param_key] = sum(local_deltas[param_key]) / client_count
            self.global_momentum[param_key] = (
                self.args.server.momentum * self.global_momentum[param_key]
                + (1 - self.args.server.momentum) * self.global_delta[param_key]
            )
            self.global_v[param_key] = (
                self.args.server.beta * self.global_v[param_key]
                + (1 - self.args.server.beta)
                * (self.global_delta[param_key] * self.global_delta[param_key])
            )

        for param_key in model_dict:
            model_dict[param_key] += (
                server_lr * self.global_momentum[param_key]
                / ((self.global_v[param_key] ** 0.5) + self.args.server.tau)
            )

        return model_dict


@SERVER_REGISTRY.register()
class ServerDyn(Server):

    def set_momentum(self, model):
        # global_momentum is h^t in the FedDyn paper.
        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta:
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum:
            global_momentum[key] = torch.zeros_like(global_momentum[key])

        self.global_delta = global_delta
        self.global_momentum = global_momentum

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        for param_key in self.global_momentum:
            self.global_momentum[param_key] -= (
                self.args.client.Dyn.alpha
                / self.args.trainer.num_clients
                * sum(local_deltas[param_key])
            )
            local_weights[param_key] = (
                sum(local_weights[param_key]) / len(client_ids)
                - 1 / self.args.client.Dyn.alpha * self.global_momentum[param_key]
            )
        return local_weights
