#!/usr/bin/env python
# coding: utf-8
import copy
import time

import matplotlib.pyplot as plt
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

    @staticmethod
    def _expert_parameter_indices(param_key):
        """Return (MoE layer, expert id) for an expert tensor, else None."""
        parts = param_key.split(".")
        try:
            block_pos = parts.index("blocks")
            if parts[block_pos + 2] == "moe" and parts[block_pos + 3] == "experts":
                return int(parts[block_pos + 1]), int(parts[block_pos + 4])
        except (ValueError, IndexError):
            pass
        return None

    def _expert_client_weights(self, param_key, client_ids, expert_activation_counts):
        """Normalize activation counts for the expert referenced by param_key."""
        if not self.args.server.get("expert_activation_aggregation", False):
            return None
        indices = self._expert_parameter_indices(param_key)
        if indices is None:
            return None
        if expert_activation_counts is None or len(expert_activation_counts) != len(client_ids):
            return None

        layer_idx, expert_idx = indices
        counts_per_client = []
        for client_counts in expert_activation_counts:
            if client_counts is None:
                counts_per_client.append(0.0)
                continue
            counts = torch.as_tensor(client_counts)
            if counts.ndim != 2 or layer_idx >= counts.shape[0] or expert_idx >= counts.shape[1]:
                return None
            counts_per_client.append(max(float(counts[layer_idx, expert_idx].item()), 0.0))

        total = sum(counts_per_client)
        if total <= 0:
            # No client activated this expert: do not average stale local copies.
            return []
        return [count / total for count in counts_per_client]

    def _aggregate_parameter_values(
        self, param_key, client_values, client_ids, expert_activation_counts, fallback=None
    ):
        expert_weights = self._expert_client_weights(
            param_key, client_ids, expert_activation_counts
        )
        if expert_weights is None:
            # All non-expert parameters (and disabled/missing-stat fallback) stay equal-weighted.
            return sum(client_values) / len(client_ids)
        if not expert_weights:
            return fallback if fallback is not None else torch.zeros_like(client_values[0])
        return sum(value * weight for value, weight in zip(client_values, expert_weights))

    def _aggregate_local_weights(
        self, local_weights, client_ids, model_dict, expert_activation_counts
    ):
        for param_key in local_weights:
            local_weights[param_key] = self._aggregate_parameter_values(
                param_key,
                local_weights[param_key],
                client_ids,
                expert_activation_counts,
                fallback=model_dict[param_key],
            )

    def aggregate(
        self, local_weights, local_deltas, client_ids, model_dict, current_lr,
        expert_activation_counts=None
    ):
        self._aggregate_local_weights(
            local_weights, client_ids, model_dict, expert_activation_counts
        )
        return local_weights
    

@SERVER_REGISTRY.register()
class ServerM(Server):    
    
    def set_momentum(self, model):

        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta.keys():
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum.keys():
            global_momentum[key] = torch.zeros_like(global_momentum[key])

        self.global_delta = global_delta
        self.global_momentum = global_momentum


    @torch.no_grad()
    def FedACG_lookahead(self, model):
        sending_model_dict = copy.deepcopy(model.state_dict())
        for key in self.global_momentum.keys():
            sending_model_dict[key] += self.args.server.momentum * self.global_momentum[key]

        model.load_state_dict(sending_model_dict)
        return copy.deepcopy(model)
    

    def aggregate(
        self, local_weights, local_deltas, client_ids, model_dict, current_lr,
        expert_activation_counts=None
    ):
        self._aggregate_local_weights(
            local_weights, client_ids, model_dict, expert_activation_counts
        )
        if self.args.server.momentum>0:

            if not self.args.server.get('FedACG'): 
                for param_key in local_weights:               
                    local_weights[param_key] += self.args.server.momentum * self.global_momentum[param_key]
                    
            for param_key in local_deltas:
                self.global_delta[param_key] = self._aggregate_parameter_values(
                    param_key,
                    local_deltas[param_key],
                    client_ids,
                    expert_activation_counts,
                    fallback=torch.zeros_like(local_deltas[param_key][0]),
                )
                self.global_momentum[param_key] = self.args.server.momentum * self.global_momentum[param_key] + self.global_delta[param_key]
            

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
            global_v[key] = torch.zeros_like(global_v[key]) + (self.args.server.tau * self.args.server.tau)

        self.global_delta = global_delta
        self.global_momentum = global_momentum
        self.global_v = global_v

    
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr, expert_activation_counts=None):
        C = len(client_ids)
        server_lr = self.args.trainer.global_lr
        
        for param_key in local_deltas:
            self.global_delta[param_key] = sum(local_deltas[param_key])/C
            self.global_momentum[param_key] = self.args.server.momentum * self.global_momentum[param_key] + (1-self.args.server.momentum) * self.global_delta[param_key]
            self.global_v[param_key] = self.args.server.beta * self.global_v[param_key] + (1-self.args.server.beta) * (self.global_delta[param_key] * self.global_delta[param_key])

        for param_key in model_dict.keys():
            model_dict[param_key] += server_lr *  self.global_momentum[param_key] / ( (self.global_v[param_key]**0.5) + self.args.server.tau)
            
        return model_dict

@SERVER_REGISTRY.register()
class ServerDyn(Server):    
    
    def set_momentum(self, model):
        #global_momentum is h^t in FedDyn paper
        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta.keys():
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum.keys():
            global_momentum[key] = torch.zeros_like(global_momentum[key])


        self.global_delta = global_delta
        self.global_momentum = global_momentum

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr, expert_activation_counts=None):
        C = len(client_ids)
        for param_key in self.global_momentum:
            self.global_momentum[param_key] -= self.args.client.Dyn.alpha / self.args.trainer.num_clients * sum(local_deltas[param_key])
            local_weights[param_key] = sum(local_weights[param_key])/C - 1/self.args.client.Dyn.alpha * self.global_momentum[param_key]
        return local_weights