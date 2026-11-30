#!/usr/bin/env python
# coding: utf-8
import copy
import re
import time
import math

import matplotlib.pyplot as plt
import torch
import torch.multiprocessing as mp
from sklearn.manifold import TSNE

from utils import *
from utils.metrics import evaluate
from models import build_encoder
from typing import Callable, Dict, Tuple, Union, List

from servers.build import SERVER_REGISTRY


@SERVER_REGISTRY.register()
class Server():

    def __init__(self, args):
        self.args = args
        return

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        C = len(client_ids)
        for param_key in local_weights:
            local_weights[param_key] = sum(local_weights[param_key]) / C
        return local_weights


@SERVER_REGISTRY.register()
class ServerM(Server):

    @staticmethod
    def _is_expert_state_key(param_key):
        """
        ResNet18_MoE parameter naming:
          - fc.*: Expert 0
          - expert_heads.*: remaining Experts
        """
        return (
            param_key.startswith("fc.")
            or param_key.startswith("expert_heads.")
        )

    @staticmethod
    def _expert_index_from_state_key(param_key):
        """
        Map a state_dict key to its Expert index:
          - fc.*              -> Expert 0
          - expert_heads.0.*  -> Expert 1
          - expert_heads.1.*  -> Expert 2
          - ...
        """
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

        if self._is_moe_fedacg():
            # Shared Backbone + Router retain the original FedACG momentum.
            shared_momentum_keys = [
                key for key in state_dict
                if not self._is_expert_state_key(key)
            ]

            # Each Expert gets its own independent FedACG state.
            for key in state_dict:
                expert_idx = self._expert_index_from_state_key(key)
                if expert_idx is not None:
                    self.expert_state_keys.setdefault(expert_idx, []).append(key)

            if not shared_momentum_keys:
                raise RuntimeError(
                    "MoE + FedACG was enabled, but no Backbone/Router "
                    "state-dict keys were found."
                )
            if not self.expert_state_keys:
                raise RuntimeError(
                    "MoE + FedACG was enabled, but no Expert state-dict "
                    "keys (fc.* or expert_heads.*) were found."
                )

            self.global_delta = {
                key: torch.zeros_like(state_dict[key])
                for key in shared_momentum_keys
            }
            self.global_momentum = {
                key: torch.zeros_like(state_dict[key])
                for key in shared_momentum_keys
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
        else:
            # Preserve original full-model behavior for non-MoE FedACG,
            # FedAvgM, and other existing configurations.
            all_keys = list(state_dict.keys())
            self.global_delta = {
                key: torch.zeros_like(state_dict[key])
                for key in all_keys
            }
            self.global_momentum = {
                key: torch.zeros_like(state_dict[key])
                for key in all_keys
            }

        self.last_expert_stats = {}

    @torch.no_grad()
    def FedACG_lookahead(self, model):
        sending_model_dict = copy.deepcopy(model.state_dict())
        momentum_factor = self.args.server.momentum

        # Original FedACG Lookahead for shared Backbone + Router.
        for key in self.global_momentum:
            sending_model_dict[key] += (
                momentum_factor * self.global_momentum[key]
            )

        # Independent FedACG Lookahead for each Expert.
        # The Expert momentum is not mixed with Backbone/Router momentum.
        if self._is_moe_fedacg():
            for expert_idx, expert_momentum in self.expert_global_momentum.items():
                for key, momentum in expert_momentum.items():
                    sending_model_dict[key] += momentum_factor * momentum

        model.load_state_dict(sending_model_dict)
        return copy.deepcopy(model)

    @staticmethod
    def _tensor_group_norm(tensors):
        """L2 norm over a group of state-dict tensors."""
        squared_norm = 0.0
        for tensor in tensors:
            squared_norm += float(
                torch.sum(tensor.detach().float() ** 2).item()
            )
        return math.sqrt(squared_norm)

    def aggregate(
        self,
        local_weights,
        local_deltas,
        client_ids,
        model_dict,
        current_lr,
        local_expert_activations=None,
    ):
        C = len(client_ids)

        use_activation_aware_expert_fedacg = (
            self._is_moe_fedacg()
            and local_expert_activations is not None
        )

        if use_activation_aware_expert_fedacg:
            if len(local_expert_activations) != C:
                raise ValueError(
                    "The number of client Expert-activation records "
                    "does not match the number of selected clients: "
                    f"{len(local_expert_activations)} vs {C}."
                )
            local_expert_activations = [
                set(active_experts)
                for active_experts in local_expert_activations
            ]

        # First aggregate model weights:
        #   Backbone + Router: all selected clients, as original FedACG.
        #   Expert e: only clients that actually activated Expert e.
        for param_key in local_weights:
            expert_idx = (
                self._expert_index_from_state_key(param_key)
                if use_activation_aware_expert_fedacg
                else None
            )

            if expert_idx is None:
                local_weights[param_key] = (
                    sum(local_weights[param_key]) / C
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
                # model_dict is the pre-Lookahead global state supplied by
                # Trainer. An inactive Expert must not move with Lookahead.
                local_weights[param_key] = model_dict[param_key]

        if self.args.server.momentum > 0:

            if not self.args.server.get('FedACG'):
                # Preserve the original FedAvgM behavior.
                for param_key in local_weights:
                    local_weights[param_key] += (
                        self.args.server.momentum
                        * self.global_momentum[param_key]
                    )

            # Original FedACG momentum for shared Backbone + Router.
            for param_key in self.global_delta:
                self.global_delta[param_key] = (
                    sum(local_deltas[param_key]) / C
                )
                self.global_momentum[param_key] = (
                    self.args.server.momentum
                    * self.global_momentum[param_key]
                    + self.global_delta[param_key]
                )

            # Independent Expert FedACG momentum.
            self.last_expert_stats = {}
            if use_activation_aware_expert_fedacg:
                momentum_factor = self.args.server.momentum

                for expert_idx, expert_keys in self.expert_state_keys.items():
                    active_positions = [
                        client_pos
                        for client_pos, active_experts in enumerate(local_expert_activations)
                        if expert_idx in active_experts
                    ]

                    old_momentum_tensors = [
                        self.expert_global_momentum[expert_idx][key]
                        for key in expert_keys
                    ]

                    if active_positions:
                        delta_tensors = []
                        old_momentum_tensors_for_cosine = []

                        for key in expert_keys:
                            # Average only the clients that actually trained
                            # this Expert. Every active client has equal weight.
                            expert_delta = (
                                sum(
                                    local_deltas[key][client_pos]
                                    for client_pos in active_positions
                                )
                                / len(active_positions)
                            )

                            old_momentum = self.expert_global_momentum[expert_idx][key]
                            delta_tensors.append(expert_delta)
                            old_momentum_tensors_for_cosine.append(old_momentum)

                            self.expert_global_delta[expert_idx][key] = (
                                expert_delta.detach().clone()
                            )
                            self.expert_global_momentum[expert_idx][key] = (
                                momentum_factor * old_momentum
                                + expert_delta
                            )

                        delta_norm = self._tensor_group_norm(delta_tensors)
                        old_momentum_norm = self._tensor_group_norm(
                            old_momentum_tensors_for_cosine
                        )
                        new_momentum_norm = self._tensor_group_norm([
                            self.expert_global_momentum[expert_idx][key]
                            for key in expert_keys
                        ])

                        dot_product = 0.0
                        for delta_tensor, old_momentum in zip(
                            delta_tensors, old_momentum_tensors_for_cosine
                        ):
                            dot_product += float(
                                torch.sum(
                                    delta_tensor.detach().float()
                                    * old_momentum.detach().float()
                                ).item()
                            )

                        if delta_norm > 0.0 and old_momentum_norm > 0.0:
                            cosine = dot_product / (
                                delta_norm * old_momentum_norm
                            )
                        else:
                            cosine = None

                        self.last_expert_stats[expert_idx] = {
                            "active_clients": len(active_positions),
                            "delta_norm": delta_norm,
                            "momentum_norm": new_momentum_norm,
                            "cosine": cosine,
                        }
                    else:
                        # No client activated this Expert:
                        #   1. no parameter update (already restored above);
                        #   2. clear current-round delta;
                        #   3. decay its historical momentum.
                        for key in expert_keys:
                            self.expert_global_delta[expert_idx][key].zero_()
                            self.expert_global_momentum[expert_idx][key] = (
                                momentum_factor
                                * self.expert_global_momentum[expert_idx][key]
                            )

                        decayed_momentum_norm = self._tensor_group_norm([
                            self.expert_global_momentum[expert_idx][key]
                            for key in expert_keys
                        ])
                        self.last_expert_stats[expert_idx] = {
                            "active_clients": 0,
                            "delta_norm": None,
                            "momentum_norm": decayed_momentum_norm,
                            "cosine": None,
                        }

        return local_weights


@SERVER_REGISTRY.register()
class ServerAdam(Server):

    def set_momentum(self, model):

        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta.keys():
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum.keys():
            global_momentum[key] = torch.zeros_like(global_momentum[key])

        global_v = copy.deepcopy(model.state_dict())
        for key in global_v.keys():
            global_v[key] = torch.zeros_like(global_v[key]) + (
                self.args.server.tau * self.args.server.tau
            )

        self.global_delta = global_delta
        self.global_momentum = global_momentum
        self.global_v = global_v

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        C = len(client_ids)
        server_lr = self.args.trainer.global_lr

        for param_key in local_deltas:
            self.global_delta[param_key] = sum(local_deltas[param_key]) / C
            self.global_momentum[param_key] = (
                self.args.server.momentum * self.global_momentum[param_key]
                + (1 - self.args.server.momentum) * self.global_delta[param_key]
            )
            self.global_v[param_key] = (
                self.args.server.beta * self.global_v[param_key]
                + (1 - self.args.server.beta)
                * (self.global_delta[param_key] * self.global_delta[param_key])
            )

        for param_key in model_dict.keys():
            model_dict[param_key] += (
                server_lr * self.global_momentum[param_key]
                / ((self.global_v[param_key] ** 0.5) + self.args.server.tau)
            )

        return model_dict


@SERVER_REGISTRY.register()
class ServerDyn(Server):

    def set_momentum(self, model):
        # global_momentum is h^t in FedDyn paper
        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta.keys():
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum.keys():
            global_momentum[key] = torch.zeros_like(global_momentum[key])

        self.global_delta = global_delta
        self.global_momentum = global_momentum

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        C = len(client_ids)
        for param_key in self.global_momentum:
            self.global_momentum[param_key] -= (
                self.args.client.Dyn.alpha
                / self.args.trainer.num_clients
                * sum(local_deltas[param_key])
            )
            local_weights[param_key] = (
                sum(local_weights[param_key]) / C
                - 1 / self.args.client.Dyn.alpha * self.global_momentum[param_key]
            )
        return local_weights
