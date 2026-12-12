#!/usr/bin/env python
# coding: utf-8
import copy
import math
import time

import matplotlib.pyplot as plt
import torch.multiprocessing as mp
from sklearn.manifold import TSNE

from utils import *
from utils.metrics import evaluate
from models import build_encoder
from typing import Callable, Dict, Tuple, Union, List


from servers.build import SERVER_REGISTRY
from servers.expert_momentum import ExpertMomentum
from servers.expert_consensus import ExpertConsensus
from models.expert_parameters import (
    switch_expert_parameter_keys,
    switch_expert_parameter_groups,
)
import logging

logger = logging.getLogger(__name__)

@SERVER_REGISTRY.register()
class Server():

    def __init__(self, args):
        self.args = args
        return
    
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  expert_activation_counts=None, pre_lookahead_model_dict=None):
        C = len(client_ids)
        for param_key in local_weights:
            local_weights[param_key] = sum(local_weights[param_key])/C
        return local_weights
    

@SERVER_REGISTRY.register()
class ServerM(Server):    

    def __init__(self, args):
        super().__init__(args)
        self.expert_momentum_mode = args.server.get('expert_momentum_mode', 'fixed')
        aggregation = args.server.get('expert_aggregation', 'equal')
        if aggregation not in ('equal', 'consensus'):
            raise ValueError('expert_aggregation must be equal or consensus')
        if aggregation == 'consensus' and self.expert_momentum_mode not in ('fixed', 'consensus'):
            raise ValueError('consensus aggregation requires fixed or consensus momentum')
        self.consensus = aggregation == 'consensus' or self.expert_momentum_mode == 'consensus'
        if self.expert_momentum_mode not in ('fixed', 'direct', 'ema', 'fedavg', 'consensus'):
            raise ValueError('expert_momentum_mode must be fixed, direct, ema, fedavg or consensus')
        if (self.consensus or self.expert_momentum_mode != 'fixed') and (
            not args.server.get('FedACG') or not args.server.momentum > 0
        ):
            raise ValueError('Adaptive or hybrid expert modes require FedACG with positive momentum')
        self.expert_momentum = None
        self.expert_fedavg_keys = frozenset()
        # None inherits the shared beta, preserving all existing algorithms.
        self.fixed_expert_momentum = args.server.get('expert_fixed_momentum', None)
        self.fixed_expert_keys = frozenset()
        self.expert_active_client_aggregation = bool(
            args.server.get('expert_active_client_aggregation', False)
        )
        self.expert_active_client_log_interval = int(
            args.server.get('expert_active_client_log_interval', 50)
        )
        if self.expert_active_client_log_interval < 0:
            raise ValueError('expert_active_client_log_interval must be nonnegative')
        self.expert_parameters_by_expert = {}
        self.expert_by_parameter = {}
        self.expert_active_round = 0
        if self.expert_active_client_aggregation:
            if self.expert_momentum_mode == 'fedavg':
                raise ValueError(
                    'Expert active-client aggregation requires expert momentum; fedavg mode has none'
                )
            if not args.server.get('FedACG') or not args.server.momentum > 0:
                raise ValueError(
                    'Expert active-client aggregation requires FedACG with positive momentum'
                )
        if self.fixed_expert_momentum is not None:
            self.fixed_expert_momentum = float(self.fixed_expert_momentum)
            if not math.isfinite(self.fixed_expert_momentum) or not 0 <= self.fixed_expert_momentum < 1:
                raise ValueError('expert_fixed_momentum must be in [0, 1)')
            if self.expert_momentum_mode != 'fixed' or aggregation != 'equal':
                raise ValueError('expert_fixed_momentum requires fixed momentum and equal aggregation')
            if not args.server.get('FedACG') or not args.server.momentum > 0:
                raise ValueError('expert_fixed_momentum requires FedACG with positive shared momentum')

    def set_momentum(self, model):

        if self.expert_active_client_aggregation:
            self.expert_parameters_by_expert = switch_expert_parameter_groups(model)
            self.expert_by_parameter = {
                key: expert_name
                for expert_name, keys in self.expert_parameters_by_expert.items()
                for key in keys
            }

        if self.fixed_expert_momentum is not None:
            self.fixed_expert_keys = switch_expert_parameter_keys(model)
            logger.info(
                'Fixed expert momentum: beta=%.4f shared_beta=%.4f expert_tensors=%d',
                self.fixed_expert_momentum, self.args.server.momentum,
                len(self.fixed_expert_keys),
            )

        if self.expert_momentum_mode == 'fedavg':
            self.expert_fedavg_keys = switch_expert_parameter_keys(model)
            # FedAvg experts have neither a server momentum buffer nor lookahead.
            shared_state = {
                key: value for key, value in model.state_dict().items()
                if key not in self.expert_fedavg_keys
            }
            self.global_delta = {key: torch.zeros_like(value)
                                 for key, value in shared_state.items()}
            self.global_momentum = {key: torch.zeros_like(value)
                                    for key, value in shared_state.items()}
            logger.info(
                'Hybrid FedACG/FedAvg: expert_tensors=%d shared_state_tensors=%d shared_beta=%.4f',
                len(self.expert_fedavg_keys), len(shared_state), self.args.server.momentum,
            )
            return

        global_delta = copy.deepcopy(model.state_dict())
        for key in global_delta.keys():
            global_delta[key] = torch.zeros_like(global_delta[key])

        global_momentum = copy.deepcopy(model.state_dict())
        for key in global_momentum.keys():
            global_momentum[key] = torch.zeros_like(global_momentum[key])

        self.global_delta = global_delta
        self.global_momentum = global_momentum

        if self.consensus:
            self.expert_momentum = ExpertConsensus(model, self.args.server, self.args.trainer.global_rounds)
        elif self.expert_momentum_mode != 'fixed':
            self.expert_momentum = ExpertMomentum(
                model, self.args.server,
                total_rounds=self.args.trainer.global_rounds,
            )

    def _momentum_coefficient(self, param_key):
        if param_key in self.expert_fedavg_keys:
            return 0.0
        if param_key in self.fixed_expert_keys:
            return self.fixed_expert_momentum
        if self.expert_momentum is None:
            return self.args.server.momentum
        return self.expert_momentum.coefficient(param_key)


    def _active_indices_for_expert_parameter(self, param_key, activation_counts, client_count):
        expert_name = self.expert_by_parameter[param_key]
        count_field = 'cls_tokens' if '.head.' in param_key else 'tokens'
        return [
            client_index
            for client_index, client_counts in enumerate(activation_counts)
            if int(client_counts.get(expert_name, {}).get(count_field, 0)) > 0
        ]

    def _aggregate_active_client_updates(
        self, local_weights, local_deltas, client_ids, model_dict, current_lr,
        expert_activation_counts, pre_lookahead_model_dict=None,
    ):
        client_count = len(client_ids)
        if expert_activation_counts is None:
            raise ValueError(
                'expert_active_client_aggregation is enabled, but clients returned no activation counts'
            )
        if len(expert_activation_counts) != client_count:
            raise ValueError(
                f'Expected activation counts from {client_count} clients, '
                f'got {len(expert_activation_counts)}'
            )

        inactive_fallback = (
            pre_lookahead_model_dict
            if pre_lookahead_model_dict is not None else model_dict
        )
        active_indices_by_expert = {
            expert_name: [
                client_index
                for client_index, client_counts in enumerate(expert_activation_counts)
                if int(client_counts.get(expert_name, {}).get('tokens', 0)) > 0
            ]
            for expert_name in self.expert_parameters_by_expert
        }
        active_parameter_indices = {
            key: self._active_indices_for_expert_parameter(
                key, expert_activation_counts, client_count
            )
            for key in self.expert_by_parameter
            if key in local_weights
        }
        active_parameter_keys = {
            key for key, indices in active_parameter_indices.items() if indices
        }
        active_experts = {
            name for name, indices in active_indices_by_expert.items() if indices
        }

        self.expert_active_round += 1
        if (self.expert_active_client_log_interval
                and self.expert_active_round % self.expert_active_client_log_interval == 0):
            summary = ' | '.join(
                f'{name}: {len(indices)}/{client_count}'
                for name, indices in active_indices_by_expert.items()
            )
            logger.info(
                '[ExpertActiveClients round=%d] %s',
                self.expert_active_round, summary,
            )

        if self.consensus:
            weights = self.expert_momentum.client_weights(
                local_deltas,
                self.global_momentum,
                active_indices_by_expert=active_indices_by_expert,
                active_parameter_keys=active_parameter_keys,
            )
            for param_key, tensors in local_weights.items():
                if param_key in self.expert_by_parameter:
                    indices = active_parameter_indices.get(param_key, [])
                    if not indices:
                        # Undo lookahead for an expert parameter with no local updater.
                        local_weights[param_key] = inactive_fallback[param_key]
                        continue

                    delta = None
                    if param_key in weights:
                        weight_info = weights[param_key]
                        weight_lookup = dict(zip(weight_info['indices'], weight_info['weights']))
                        pairs = [(i, weight_lookup[i]) for i in indices if i in weight_lookup]
                        weight_sum = sum(weight for _, weight in pairs)
                        if pairs and weight_sum > 0:
                            delta = sum(
                                (weight / weight_sum) * local_deltas[param_key][i]
                                for i, weight in pairs
                            )
                    if delta is None:
                        delta = torch.stack(
                            [local_deltas[param_key][i] for i in indices], dim=0
                        ).mean(dim=0)
                    local_weights[param_key] = model_dict[param_key] + delta
                else:
                    local_weights[param_key] = sum(tensors) / client_count
                    delta = sum(local_deltas[param_key]) / client_count

                self.global_delta[param_key] = delta
                coefficient = self._momentum_coefficient(param_key)
                self.global_momentum[param_key] = (
                    coefficient * self.global_momentum[param_key] + delta
                )
            return local_weights

        # Shared parameters retain the original all-client FedACG average.
        # Each expert parameter is averaged only over clients that routed tokens
        # to that expert (CLS-only classifier heads use their own CLS exposure).
        for param_key, tensors in local_weights.items():
            if param_key in self.expert_by_parameter:
                indices = active_parameter_indices.get(param_key, [])
                if not indices:
                    # No local updater: preserve the pre-lookahead expert value and history.
                    local_weights[param_key] = inactive_fallback[param_key]
                    continue
                delta = torch.stack(
                    [local_deltas[param_key][i] for i in indices], dim=0
                ).mean(dim=0)
                local_weights[param_key] = model_dict[param_key] + delta
            else:
                local_weights[param_key] = sum(tensors) / client_count
                delta = sum(local_deltas[param_key]) / client_count
            self.global_delta[param_key] = delta

        if self.args.server.momentum > 0:
            if not self.args.server.get('FedACG'):
                for param_key in local_weights:
                    if (param_key in self.expert_by_parameter
                            and not active_parameter_indices.get(param_key)):
                        continue
                    local_weights[param_key] += (
                        self.args.server.momentum * self.global_momentum[param_key]
                    )

            if self.expert_momentum is not None:
                self.expert_momentum.update(
                    self.global_delta,
                    self.global_momentum,
                    active_experts=active_experts,
                    active_parameter_keys=active_parameter_keys,
                )

            for param_key in local_deltas:
                if (param_key in self.expert_by_parameter
                        and not active_parameter_indices.get(param_key)):
                    # Keep both the expert parameter and its momentum unchanged.
                    continue
                if param_key in self.expert_fedavg_keys:
                    continue
                coefficient = self._momentum_coefficient(param_key)
                self.global_momentum[param_key] = (
                    coefficient * self.global_momentum[param_key]
                    + self.global_delta[param_key]
                )

        return local_weights

    @torch.no_grad()
    def FedACG_lookahead(self, model):
        sending_model_dict = copy.deepcopy(model.state_dict())
        for key in self.global_momentum.keys():
            sending_model_dict[key] += self._momentum_coefficient(key) * self.global_momentum[key]

        model.load_state_dict(sending_model_dict)
        return copy.deepcopy(model)
    

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  expert_activation_counts=None, pre_lookahead_model_dict=None):
        if self.expert_active_client_aggregation:
            return self._aggregate_active_client_updates(
                local_weights, local_deltas, client_ids, model_dict, current_lr,
                expert_activation_counts, pre_lookahead_model_dict,
            )

        C = len(client_ids)
        if self.consensus:
            weights = self.expert_momentum.client_weights(local_deltas, self.global_momentum)
            for key, tensors in local_weights.items():
                if key in weights:
                    # Same weights for the returned model and the momentum innovation.
                    # model_dict is the broadcast model, already including lookahead.
                    delta = sum(w * d for w, d in zip(weights[key], local_deltas[key]))
                    local_weights[key] = model_dict[key] + delta
                else:
                    local_weights[key] = sum(tensors) / C
                    delta = sum(local_deltas[key]) / C
                self.global_delta[key] = delta
                self.global_momentum[key] = self._momentum_coefficient(key) * self.global_momentum[key] + delta
            return local_weights

        for param_key in local_weights:
            local_weights[param_key] = sum(local_weights[param_key])/C
        if self.args.server.momentum>0:

            if not self.args.server.get('FedACG'): 
                for param_key in local_weights:               
                    local_weights[param_key] += self.args.server.momentum * self.global_momentum[param_key]
                    
            # For Direct/EMA, detect conflict against the previous-round
            # momentum before any momentum tensor is updated.
            if self.expert_momentum is not None:
                for param_key in local_deltas:
                    self.global_delta[param_key] = sum(local_deltas[param_key])/C
                self.expert_momentum.update(self.global_delta, self.global_momentum)

            for param_key in local_deltas:
                if param_key in self.expert_fedavg_keys:
                    # Already averaged in local_weights; no server momentum.
                    continue
                if self.expert_momentum is None:
                    self.global_delta[param_key] = sum(local_deltas[param_key])/C
                # The adjusted expert coefficient is used for this momentum
                # update and the next round's lookahead. Shared keys still
                # use the original base momentum.
                coefficient = self._momentum_coefficient(param_key)
                self.global_momentum[param_key] = (
                    coefficient * self.global_momentum[param_key] + self.global_delta[param_key]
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
            global_v[key] = torch.zeros_like(global_v[key]) + (self.args.server.tau * self.args.server.tau)

        self.global_delta = global_delta
        self.global_momentum = global_momentum
        self.global_v = global_v

    
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  expert_activation_counts=None, pre_lookahead_model_dict=None):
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

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  expert_activation_counts=None, pre_lookahead_model_dict=None):
        C = len(client_ids)
        for param_key in self.global_momentum:
            self.global_momentum[param_key] -= self.args.client.Dyn.alpha / self.args.trainer.num_clients * sum(local_deltas[param_key])
            local_weights[param_key] = sum(local_weights[param_key])/C - 1/self.args.client.Dyn.alpha * self.global_momentum[param_key]
        return local_weights
