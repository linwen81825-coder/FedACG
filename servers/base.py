#!/usr/bin/env python
# coding: utf-8
import copy
import re
import time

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
          - fc.*: Expert 0 (the inherited classifier)
          - expert_heads.*: the remaining Experts
        """
        return (
            param_key.startswith("fc.")
            or param_key.startswith("expert_heads.")
        )

    @staticmethod
    def _expert_index_from_state_key(param_key):
        """
        Map a state_dict key to its expert index:
          - fc.*              -> Expert 0
          - expert_heads.0.*  -> Expert 1
          - expert_heads.1.*  -> Expert 2
          - ...
        Return None for Backbone/Router and other non-Expert tensors.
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

        if self._is_moe_fedacg():
            # Original FedACG state is maintained only for Backbone + Router.
            # Expert tensors (fc.* and expert_heads.*) are excluded.
            momentum_keys = [
                key for key in state_dict
                if not self._is_expert_state_key(key)
            ]
            if not momentum_keys:
                raise RuntimeError(
                    "MoE + FedACG was enabled, but no Backbone/Router "
                    "state-dict keys were found."
                )
        else:
            # Preserve the original full-model behavior for non-MoE FedACG,
            # FedAvgM, and other existing configurations.
            momentum_keys = list(state_dict.keys())

        self.global_delta = {
            key: torch.zeros_like(state_dict[key])
            for key in momentum_keys
        }
        self.global_momentum = {
            key: torch.zeros_like(state_dict[key])
            for key in momentum_keys
        }

    @torch.no_grad()
    def FedACG_lookahead(self, model):
        sending_model_dict = copy.deepcopy(model.state_dict())

        # For MoE + FedACG, global_momentum contains Backbone/Router keys only.
        # Experts are therefore sent at their unmodified global parameters.
        for key in self.global_momentum.keys():
            sending_model_dict[key] += (
                self.args.server.momentum * self.global_momentum[key]
            )

        model.load_state_dict(sending_model_dict)
        return copy.deepcopy(model)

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

        # Activation-aware Expert FedAvg is used only for the MoE + FedACG
        # configuration. The activation list is aligned with local_weights:
        # local_expert_activations[i] contains the Expert indices actually
        # selected at least once during selected client's local training.
        use_activation_aware_expert_avg = (
            self._is_moe_fedacg()
            and local_expert_activations is not None
        )

        if use_activation_aware_expert_avg:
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

        # Backbone and Router: ordinary original FedACG aggregation.
        # Experts: average only clients that actually activated that Expert.
        for param_key in local_weights:
            expert_idx = (
                self._expert_index_from_state_key(param_key)
                if use_activation_aware_expert_avg
                else None
            )

            if expert_idx is None:
                # All selected clients participate in Backbone/Router
                # aggregation, as in the original FedACG implementation.
                local_weights[param_key] = (
                    sum(local_weights[param_key]) / C
                )
                continue

            active_client_positions = [
                client_pos
                for client_pos, active_experts in enumerate(local_expert_activations)
                if expert_idx in active_experts
            ]

            if active_client_positions:
                # Equal weight for every client that actually trained this
                # Expert. No activation-count or sample-count weighting.
                active_weights = [
                    local_weights[param_key][client_pos]
                    for client_pos in active_client_positions
                ]
                local_weights[param_key] = (
                    sum(active_weights) / len(active_weights)
                )
            else:
                # No selected client activated this Expert in this round:
                # keep its current global parameter unchanged.
                # Experts are excluded from Lookahead, so model_dict holds
                # the unmodified global Expert parameter.
                local_weights[param_key] = model_dict[param_key]

        if self.args.server.momentum > 0:

            if not self.args.server.get('FedACG'):
                # Preserve the original FedAvgM behavior.
                for param_key in local_weights:
                    local_weights[param_key] += (
                        self.args.server.momentum
                        * self.global_momentum[param_key]
                    )

            # Update momentum only for keys initialized by set_momentum().
            # For MoE + FedACG these are Backbone/Router keys only.
            # Experts use activation-aware FedAvg and never receive momentum.
            for param_key in self.global_delta:
                self.global_delta[param_key] = (
                    sum(local_deltas[param_key]) / C
                )
                self.global_momentum[param_key] = (
                    self.args.server.momentum
                    * self.global_momentum[param_key]
                    + self.global_delta[param_key]
                )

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
