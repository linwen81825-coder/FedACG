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
from servers.expert_semantic_bias import ExpertSemanticBias
from servers.expert_semantic_unmix import ExpertSemanticUnmix
from models.expert_parameters import switch_expert_parameter_keys, switch_expert_parameter_groups
import logging

logger = logging.getLogger(__name__)

@SERVER_REGISTRY.register()
class Server():

    def __init__(self, args):
        self.args = args
        return
    
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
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
        if aggregation not in ('equal', 'consensus', 'active'):
            raise ValueError('expert_aggregation must be equal, consensus or active')
        self.active_expert_aggregation = aggregation == 'active'
        self.semantic_bias_enabled = bool(args.server.get('expert_semantic_bias', False))
        self.semantic_bias = None
        self.semantic_unmix_enabled = bool(args.server.get('expert_semantic_unmix', False))
        self.semantic_unmix = None
        if self.semantic_bias_enabled and self.semantic_unmix_enabled:
            raise ValueError('Enable either semantic bias or semantic unmix, not both')
        self.semantic_metadata_enabled = self.semantic_bias_enabled or self.semantic_unmix_enabled
        if self.semantic_metadata_enabled and (aggregation not in ('equal', 'active') or
                self.expert_momentum_mode != 'fixed' or not args.server.get('FedACG') or
                not args.server.momentum > 0):
            raise ValueError('Semantic aggregation requires equal/active aggregation and fixed FedACG momentum')
        if self.semantic_metadata_enabled and getattr(args, 'load_model_path', False):
            raise ValueError('Semantic history is not checkpointed; start a fresh run')
        self.expert_groups = {}
        if self.active_expert_aggregation and (
            self.expert_momentum_mode != 'fixed' or
            not args.server.get('FedACG') or not args.server.momentum > 0
        ):
            raise ValueError('active expert aggregation requires fixed FedACG momentum > 0')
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
        if self.fixed_expert_momentum is not None:
            self.fixed_expert_momentum = float(self.fixed_expert_momentum)
            if not math.isfinite(self.fixed_expert_momentum) or not 0 <= self.fixed_expert_momentum < 1:
                raise ValueError('expert_fixed_momentum must be in [0, 1)')
            if self.expert_momentum_mode != 'fixed' or aggregation not in ('equal', 'active'):
                raise ValueError('expert_fixed_momentum requires fixed momentum and equal or active aggregation')
            if not args.server.get('FedACG') or not args.server.momentum > 0:
                raise ValueError('expert_fixed_momentum requires FedACG with positive shared momentum')

    def set_momentum(self, model):
        if self.semantic_bias_enabled:
            self.semantic_bias = ExpertSemanticBias(model, self.args.server, self.args.trainer.global_rounds)
        if self.semantic_unmix_enabled:
            self.semantic_unmix = ExpertSemanticUnmix(model, self.args.server, self.args.trainer.global_rounds)
        if self.active_expert_aggregation:
            self.expert_groups = switch_expert_parameter_groups(model)
            logger.info('Active expert FedACG: experts=%d shared_beta=%.4f',
                        len(self.expert_groups), self.args.server.momentum)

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

    @torch.no_grad()
    def FedACG_lookahead(self, model):
        sending_model_dict = copy.deepcopy(model.state_dict())
        for key in self.global_momentum.keys():
            sending_model_dict[key] += self._momentum_coefficient(key) * self.global_momentum[key]

        model.load_state_dict(sending_model_dict)
        return copy.deepcopy(model)
    

    def _aggregate_active_experts(self, local_weights, local_deltas, client_ids,
                                  previous_model_dict, client_active_experts):
        """Use an equal-weight cohort per expert, with its own momentum.

        Each client mask is aligned with its local weights and deltas in
        result-queue arrival order (not selected-client order). The broadcast
        model already includes FedACG lookahead. When no client uses an expert,
        restore its pre-lookahead parameters and keep its historical momentum.
        """
        C = len(client_ids)
        if C == 0 or client_active_experts is None or len(client_active_experts) != C:
            raise ValueError('active expert aggregation needs one dispatch mask per client')
        if previous_model_dict is None:
            raise ValueError('active expert aggregation needs the pre-lookahead model')
        if any(set(mask) - self.expert_groups.keys() for mask in client_active_experts):
            raise ValueError('unknown expert name in client dispatch mask')

        contributors = {
            name: [i for i, mask in enumerate(client_active_experts) if name in mask]
            for name in self.expert_groups
        }
        by_key = {key: contributors[name] for name, keys in self.expert_groups.items()
                  for key in keys}
        for key, tensors in local_weights.items():
            if key not in by_key:
                # Keep non-expert FedACG exactly as in the original baseline.
                local_weights[key] = sum(tensors) / C
                delta = sum(local_deltas[key]) / C
            else:
                indices = by_key[key]
                if not indices:
                    local_weights[key] = previous_model_dict[key]
                    self.global_delta[key] = torch.zeros_like(self.global_delta[key])
                    # No observation: neither decay nor apply the old momentum.
                    continue
                local_weights[key] = sum(tensors[i] for i in indices) / len(indices)
                delta = sum(local_deltas[key][i] for i in indices) / len(indices)
            self.global_delta[key] = delta
            self.global_momentum[key] = (
                self._momentum_coefficient(key) * self.global_momentum[key] + delta
            )
        return local_weights

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  client_active_experts=None, previous_model_dict=None,
                  client_class_mass=None, round_index=0):
        corrections = {}
        if self.semantic_metadata_enabled:
            if self.active_expert_aggregation and client_active_experts is None:
                raise ValueError('Active semantic aggregation requires dispatch masks')
            semantic = self.semantic_unmix if self.semantic_unmix_enabled else self.semantic_bias
            corrections = semantic.corrections(
                local_deltas, client_class_mass, len(client_ids),
                masks=client_active_experts if self.active_expert_aggregation else None,
                round_index=round_index)
        if self.active_expert_aggregation:
            result = self._aggregate_active_experts(local_weights, local_deltas, client_ids,
                                                   previous_model_dict, client_active_experts)
            return self._apply_semantic_corrections(result, corrections)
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
            

        return self._apply_semantic_corrections(local_weights, corrections)

    def _apply_semantic_corrections(self, local_weights, corrections):
        # FedACG model output and momentum innovation must use the same corrected delta.
        # The previous momentum/lookahead and all other parameters are unchanged.
        for key, bias in corrections.items():
            local_weights[key] = local_weights[key] - bias
            self.global_delta[key] = self.global_delta[key] - bias
            self.global_momentum[key] = self.global_momentum[key] - bias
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

    
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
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

    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        C = len(client_ids)
        for param_key in self.global_momentum:
            self.global_momentum[param_key] -= self.args.client.Dyn.alpha / self.args.trainer.num_clients * sum(local_deltas[param_key])
            local_weights[param_key] = sum(local_weights[param_key])/C - 1/self.args.client.Dyn.alpha * self.global_momentum[param_key]
        return local_weights
