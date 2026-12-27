from __future__ import annotations
import time
import argparse
import multiprocessing as mp
import os
import torch
import torch as T
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy
from functools import partial
from torch import nn as nn, Tensor
from torch.nn import init
from math import sqrt
import math
import matplotlib.pyplot as plt
from DolphinEnv import DolphinEnv

"""
This is the Beyond The Rainbow algorithm from ICML 2025 (https://arxiv.org/abs/2411.03820)
This is setup to play Mario Kart Wii.
"""

############################################## Networks Section

class FactorizedNoisyLinear(nn.Module):
    """ The factorized Gaussian noise layer for noisy-nets dqn. """
    def __init__(self, in_features: int, out_features: int, sigma_0=0.5, self_norm=False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_0 = sigma_0

        # weight: w = \mu^w + \sigma^w . \epsilon^w
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))

        # bias: b = \mu^b + \sigma^b . \epsilon^b
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))

        if self_norm:
            self.reset_parameters_self_norm()
        else:
            self.reset_parameters()
        self.reset_noise()

        self.disable_noise()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # initialization is similar to Kaiming uniform (He. initialization) with fan_mode=fan_in
        scale = 1 / sqrt(self.in_features)

        init.uniform_(self.weight_mu, -scale, scale)
        init.uniform_(self.bias_mu, -scale, scale)

        init.constant_(self.weight_sigma, self.sigma_0 * scale)
        init.constant_(self.bias_sigma, self.sigma_0 * scale)

    @torch.no_grad()
    def reset_parameters_self_norm(self) -> None:
        # initialization is similar to Kaiming uniform (He. initialization) with fan_mode=fan_in

        nn.init.normal_(self.weight_mu, std=1 / math.sqrt(self.out_features))
        if self.bias_mu is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_mu)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_mu, -bound, bound)

    @torch.no_grad()
    def _get_noise(self, size: int) -> Tensor:
        noise = torch.randn(size, device=self.weight_mu.device)
        # f(x) = sgn(x)sqrt(|x|)
        return noise.sign().mul_(noise.abs().sqrt_())

    @torch.no_grad()
    def reset_noise(self) -> None:
        # like in eq 10 and 11 of the paper
        epsilon_in = self._get_noise(self.in_features)
        epsilon_out = self._get_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    @torch.no_grad()
    def disable_noise(self) -> None:
        self.weight_epsilon[:] = 0
        self.bias_epsilon[:] = 0

    def forward(self, input: Tensor) -> Tensor:
        # y = wx + d, where
        # w = \mu^w + \sigma^w * \epsilon^w
        # b = \mu^b + \sigma^b * \epsilon^b
        return F.linear(input,
                        self.weight_mu + self.weight_sigma*self.weight_epsilon,
                        self.bias_mu + self.bias_sigma*self.bias_epsilon)


class Dueling(nn.Module):
    """ The dueling branch used in all nets that use dueling-dqn. """
    def __init__(self, value_branch, advantage_branch):
        super().__init__()
        self.flatten = nn.Flatten()
        self.value_branch = value_branch
        self.advantage_branch = advantage_branch

    def forward(self, x, advantages_only=False):
        x = self.flatten(x)
        advantages = self.advantage_branch(x)
        if advantages_only:
            return advantages

        value = self.value_branch(x)
        return value + (advantages - torch.mean(advantages, dim=1, keepdim=True))


class ImpalaCNNResidual(nn.Module):
    """
    Simple residual block used in the large IMPALA CNN.
    """
    def __init__(self, depth, norm_func, activation=nn.ReLU):
        super().__init__()

        self.activation = activation()

        self.conv_0 = norm_func(nn.Conv2d(in_channels=depth, out_channels=depth, kernel_size=3, stride=1, padding=1))
        self.conv_1 = norm_func(nn.Conv2d(in_channels=depth, out_channels=depth, kernel_size=3, stride=1, padding=1))

    #@torch.autocast('cuda')
    def forward(self, x):

        x_ = self.conv_0(self.activation(x))

        x_ = self.conv_1(self.activation(x_))
        return x + x_


class ImpalaCNNBlock(nn.Module):
    """
    Three of these blocks are used in the large IMPALA CNN.
    """
    def __init__(self, depth_in, depth_out, norm_func, activation=nn.ReLU, layer_norm=False,
                 layer_norm_shapes=False):
        super().__init__()
        self.layer_norm = layer_norm

        self.conv = nn.Conv2d(in_channels=depth_in, out_channels=depth_out, kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(3, 2, padding=1)

        if self.layer_norm:
            self.norm_layer1 = nn.LayerNorm(layer_norm_shapes[0])

        self.residual_0 = ImpalaCNNResidual(depth_out, norm_func=norm_func, activation=activation)
        self.residual_1 = ImpalaCNNResidual(depth_out, norm_func=norm_func, activation=activation)

    def forward(self, x):
        x = self.conv(x)

        if self.layer_norm:
            x = self.norm_layer1(x)

        x = self.max_pool(x)

        x = self.residual_0(x)

        x = self.residual_1(x)

        return x


class ImpalaCNNLargeIQN(nn.Module):
    """
    Implementation of the large variant of the IMPALA CNN introduced in Espeholt et al. (2018).
    """
    def __init__(self, in_depth, actions, model_size=2, spectral=True, device='cuda:0', num_tau=8, maxpool_size=6,
                 linear_size=512, ncos=64, layer_norm=True):
        super().__init__()

        self.start = time.time()
        self.model_size = model_size
        self.actions = actions
        self.device = device

        self.in_depth = in_depth

        conv_activation = nn.ReLU
        activation = nn.ReLU

        self.linear_size = linear_size
        self.num_tau = num_tau

        self.maxpool_size = maxpool_size

        self.layer_norm = layer_norm

        self.n_cos = ncos
        #self.pis = torch.FloatTensor([np.pi * i for i in range(self.n_cos)]).view(1, 1, self.n_cos).to(device)
        self.register_buffer('pis', torch.tensor([np.pi * i for i in range(self.n_cos)], dtype=torch.float32).view(1, 1,
                                                                                                                   self.n_cos))

        linear_layer = FactorizedNoisyLinear

        def identity(p): return p

        if spectral:
            norm_func = torch.nn.utils.parametrizations.spectral_norm
        else:
            norm_func = identity

        self.conv = nn.Sequential(
            ImpalaCNNBlock(in_depth, int(16*model_size), norm_func=norm_func, activation=conv_activation,),
            ImpalaCNNBlock(int(16*model_size), int(32*model_size), norm_func=norm_func, activation=conv_activation),
            ImpalaCNNBlock(int(32 * model_size), int(32 * model_size), norm_func=norm_func, activation=conv_activation),
            torch.nn.AdaptiveMaxPool2d((6, 6))
        )

        self.conv.add_module('conv_activation', activation())

        self.conv_out_size = int(32 * model_size * 6 * 6)

        self.cos_embedding = nn.Linear(self.n_cos, self.conv_out_size)

        self.linear_layersV = nn.Sequential()
        self.linear_layersA = nn.Sequential()

        self.linear_layersV.add_module('fc1V', linear_layer(self.conv_out_size, self.linear_size))
        self.linear_layersA.add_module('fc1A', linear_layer(self.conv_out_size, self.linear_size))

        if self.layer_norm:
            self.linear_layersV.add_module('LN_V', nn.LayerNorm(self.linear_size))
            self.linear_layersA.add_module('LN_A', nn.LayerNorm(self.linear_size))

        self.linear_layersV.add_module('actV', activation())
        self.linear_layersA.add_module('actA', activation())

        self.linear_layersV.add_module('fc2V', linear_layer(self.linear_size, 1))
        self.linear_layersA.add_module('fc2A', linear_layer(self.linear_size, actions))

        self.linear_layers = Dueling(self.linear_layersV, self.linear_layersA)

        self.to(device)

    def _get_conv_out(self, shape):
        o = self.conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, inputt, advantages_only=False):
        """
        Quantile Calculation depending on the number of tau

        Return:
        quantiles [ shape of (batch_size, num_tau, action_size)]
        taus [shape of ((batch_size, num_tau, 1))]

        """
        batch_size = inputt.size()[0]

        #print("Forward Func")
        inputt = inputt.float() / 255
        #print(input.abs().sum().item())

        x = self.conv(inputt)

        #print(x.device)
        x = x.view(batch_size, -1)

        cos, taus = self.calc_cos(batch_size, self.num_tau)  # cos shape (batch, num_tau, layer_size)
        cos = cos.view(batch_size * self.num_tau, self.n_cos)
        cos_x = torch.relu(self.cos_embedding(cos)).view(batch_size, self.num_tau, self.conv_out_size)  # (batch, n_tau, layer)

        # x has shape (batch, layer_size) for multiplication –> reshape to (batch, 1, layer)
        x = (x.unsqueeze(1) * cos_x).view(batch_size * self.num_tau, self.conv_out_size)

        out = self.linear_layers(x, advantages_only=advantages_only)

        #print(out.device)
        return out.view(batch_size, self.num_tau, self.actions), taus

    def qvals(self, inputs, advantages_only=False):
        quantiles, _ = self.forward(inputs, advantages_only)

        actions = quantiles.mean(dim=1)

        return actions

    def calc_cos(self, batch_size, n_tau=8):
        """
        Calculating the cosinus values depending on the number of tau samples
        """
        taus = torch.rand(batch_size, n_tau, 1, device=self.pis.device)#(batch_size, n_tau, 1)

        #taus = torch.linspace(0.01, 1.0, 100).unsqueeze(0).repeat(batch_size, 1).unsqueeze(-1)

        cos = torch.cos(taus*self.pis)

        #assert cos.shape == (batch_size, n_tau, self.n_cos), "cos shape is incorrect"
        return cos, taus

    def save_checkpoint(self, name):
        #print('... saving checkpoint ...')
        torch.save(self.state_dict(), name + ".model")

    def load_checkpoint(self, name):
        #print('... loading checkpoint ...')
        self.load_state_dict(torch.load(name, map_location=self.device))


################# Now Entering the Prioritized Experience Replay Section

# SumTree
# a binary tree data structure where the parent’s value is the sum of its children
class SumTree():
  def __init__(self, size, procgen=False):
    self.index = 0
    self.size = size
    self.full = False  # Used to track actual capacity
    self.tree_start = 2**(size-1).bit_length()-1  # Put all used node leaves on last tree level
    self.sum_tree = np.zeros((self.tree_start + self.size,), dtype=np.float32)
    self.max = 1  # Initial max value to return (1 = 1^ω)

  # Updates nodes values from current tree
  def _update_nodes(self, indices):
    children_indices = indices * 2 + np.expand_dims([1, 2], axis=1)
    self.sum_tree[indices] = np.sum(self.sum_tree[children_indices], axis=0)

  # Propagates changes up tree given tree indices
  def _propagate(self, indices):
    parents = (indices - 1) // 2
    unique_parents = np.unique(parents)
    self._update_nodes(unique_parents)
    if parents[0] != 0:
      self._propagate(parents)

  # Propagates single value up tree given a tree index for efficiency
  def _propagate_index(self, index):
    parent = (index - 1) // 2
    left, right = 2 * parent + 1, 2 * parent + 2
    self.sum_tree[parent] = self.sum_tree[left] + self.sum_tree[right]
    if parent != 0:
      self._propagate_index(parent)

  # Updates values given tree indices
  def update(self, indices, values):
    self.sum_tree[indices] = values  # Set new values
    self._propagate(indices)  # Propagate values
    current_max_value = np.max(values)
    self.max = max(current_max_value, self.max)

  # Updates single value given a tree index for efficiency
  def _update_index(self, index, value):
    self.sum_tree[index] = value  # Set new value
    self._propagate_index(index)  # Propagate value
    self.max = max(value, self.max)

  def append(self, value):
    self._update_index(self.index + self.tree_start, value)  # Update tree
    self.index = (self.index + 1) % self.size  # Update index
    self.full = self.full or self.index == 0  # Save when capacity reached
    self.max = max(value, self.max)

  # Searches for the location of values in sum tree
  def _retrieve(self, indices, values):
    children_indices = (indices * 2 + np.expand_dims([1, 2], axis=1)) # Make matrix of children indices
    # If indices correspond to leaf nodes, return them
    if children_indices[0, 0] >= self.sum_tree.shape[0]:
      return indices
    # If children indices correspond to leaf nodes, bound rare outliers in case total slightly overshoots
    elif children_indices[0, 0] >= self.tree_start:
      children_indices = np.minimum(children_indices, self.sum_tree.shape[0] - 1)
    left_children_values = self.sum_tree[children_indices[0]]
    successor_choices = np.greater(values, left_children_values).astype(np.int32)  # Classify which values are in left or right branches
    successor_indices = children_indices[successor_choices, np.arange(indices.size)] # Use classification to index into the indices matrix
    successor_values = values - successor_choices * left_children_values  # Subtract the left branch values when searching in the right branch
    return self._retrieve(successor_indices, successor_values)

  # Searches for values in sum tree and returns values, data indices and tree indices
  def find(self, values):
    indices = self._retrieve(np.zeros(values.shape, dtype=np.int32), values)
    data_index = indices - self.tree_start
    return (self.sum_tree[indices], data_index, indices)  # Return values, data indices, tree indices

  def total(self):
    return self.sum_tree[0]


class PER:
    def __init__(self, size, device, n, envs, gamma, alpha=0.2, beta=0.4, framestack=4, imagex=84, imagey=84, rgb=False):

        self.st = SumTree(size)
        self.index = 0
        self.size = size

        # this is the number of frames, not the number of transitions
        if rgb:
            self.storage_size = int(size * 4)
        else:
            self.storage_size = int(size * 1.25)
        self.gamma = gamma
        self.capacity = 0

        self.point_mem_idx = 0

        self.state_mem_idx = 0
        self.reward_mem_idx = 0

        self.imagex = imagex
        self.imagey = imagey

        self.max_prio = 1

        self.framestack = framestack

        self.alpha = alpha
        self.beta = beta
        self.eps = 1e-6  # small constant to stop 0 probability
        self.device = device

        self.last_terminal = [True for i in range(envs)]
        self.tstep_counter = [0 for i in range(envs)]

        self.n_step = n
        self._n_step_discounts = (self.gamma ** np.arange(self.n_step)).astype(np.float32)
        self.state_buffer = [[] for i in range(envs)]
        self.reward_buffer = [[] for i in range(envs)]

        if rgb:
            self.state_mem = np.zeros((self.storage_size, 3, self.imagey, self.imagex), dtype=np.uint8)
        else:
            self.state_mem = np.zeros((self.storage_size, self.imagey, self.imagex), dtype=np.uint8)
        self.action_mem = np.zeros(self.storage_size, dtype=np.int64)
        self.reward_mem = np.zeros(self.storage_size, dtype=np.float32)
        self.done_mem = np.zeros(self.storage_size, dtype=bool)
        self.trun_mem = np.zeros(self.storage_size, dtype=bool)

        # everything here is stored as int32 pointers to the actual memory
        self.trans_dtype = np.dtype([('state', np.int32, self.framestack),
                                     ('n_state', np.int32, self.framestack),
                                     ('reward', np.int32, self.n_step)])

        self.pointer_mem = np.zeros(size, dtype=self.trans_dtype)

        self.overlap = self.framestack - self.n_step

        # the "technically correct" way to do this is to use the min priority in the whole buffer. However,
        # we instead just use the min from each batch. In our experience, this makes effectively no difference
        # and is significantly faster. The code is still here, but has been commented out
        #self.priority_min = [float('inf') for _ in range(2 * self.size)]

    def append(self, state, action, reward, n_state, done, trun, stream, prio=True):

        # append to memory
        self.append_memory(state, action, reward, n_state, done, trun, stream)

        # append to pointer
        self.append_pointer(stream, prio)

        if done or trun:
            self.finalize_experiences(stream)
            self.state_buffer[stream] = []
            self.reward_buffer[stream] = []

        self.last_terminal[stream] = done or trun

    # def _set_priority_min(self, idx, priority_alpha):
    #     idx += self.size
    #     self.priority_min[idx] = priority_alpha
    #     while idx >= 2:
    #         idx //= 2
    #         self.priority_min[idx] = min(self.priority_min[2 * idx], self.priority_min[2 * idx + 1])

    def append_pointer(self, stream, prio):

        while len(self.state_buffer[stream]) >= self.framestack + self.n_step and len(self.reward_buffer[stream]) >= self.n_step:
            # First array in the experience
            state_array = self.state_buffer[stream][:self.framestack]

            # Second array in the experience (starts after N frames)
            n_state_array = self.state_buffer[stream][self.n_step:self.n_step + self.framestack]

            # Reward array (first N rewards)
            reward_array = self.reward_buffer[stream][:self.n_step]

            # Add the experience to the list
            self.pointer_mem[self.point_mem_idx] = (state_array, n_state_array, reward_array)

            #self._set_priority_min(self.point_mem_idx, sqrt(self.max_prio))
            self.st.append(self.max_prio ** self.alpha)

            self.capacity = min(self.size, self.capacity + 1)
            self.point_mem_idx = (self.point_mem_idx + 1) % self.size

            # Remove the first state and reward from the buffers to slide the window
            self.state_buffer[stream].pop(0)
            self.reward_buffer[stream].pop(0)

    def finalize_experiences(self, stream):
        # Process remaining states and rewards at the end of an episode
        while len(self.state_buffer[stream]) >= self.framestack and len(self.reward_buffer[stream]) > 0:
            # First array in the experience
            first_array = self.state_buffer[stream][:self.framestack]

            # Second array in the experience (Final `framestack` elements)
            second_array = self.state_buffer[stream][-self.framestack:]

            # Reward array
            reward_array = self.reward_buffer[stream][:]
            while len(reward_array) < self.n_step:
                reward_array.extend([0])

            # Add the experience
            self.pointer_mem[self.point_mem_idx] = (first_array, second_array, reward_array)

            #self._set_priority_min(self.point_mem_idx, sqrt(self.max_prio))
            self.st.append(self.max_prio ** self.alpha)

            self.point_mem_idx = (self.point_mem_idx + 1) % self.size
            self.capacity = min(self.size, self.capacity + 1)

            # Remove the first state and reward from the buffers to slide the window
            self.state_buffer[stream].pop(0)
            if len(self.reward_buffer[stream]) > 0:
                self.reward_buffer[stream].pop(0)

    def append_memory(self, state, action, reward, n_state, done, trun, stream):

        if self.last_terminal[stream]:
            # add full transition
            for i in range(self.framestack):
                self.state_mem[self.state_mem_idx] = state[i]
                self.state_buffer[stream].append(self.state_mem_idx)
                self.state_mem_idx = (self.state_mem_idx + 1) % self.storage_size

            # remember n_step is not applied in this memory
            self.state_mem[self.state_mem_idx] = n_state[self.framestack - 1]
            self.state_buffer[stream].append(self.state_mem_idx)
            self.state_mem_idx = (self.state_mem_idx + 1) % self.storage_size

            self.action_mem[self.reward_mem_idx] = action
            self.reward_mem[self.reward_mem_idx] = reward
            self.done_mem[self.reward_mem_idx] = done
            self.trun_mem[self.reward_mem_idx] = trun

            self.reward_buffer[stream].append(self.reward_mem_idx)
            self.reward_mem_idx = (self.reward_mem_idx + 1) % self.storage_size

            self.tstep_counter[stream] = 0

        else:
            # just add relevant info
            self.state_mem[self.state_mem_idx] = n_state[self.framestack - 1]
            self.state_buffer[stream].append(self.state_mem_idx)
            self.state_mem_idx = (self.state_mem_idx + 1) % self.storage_size

            self.action_mem[self.reward_mem_idx] = action
            self.reward_mem[self.reward_mem_idx] = reward
            self.done_mem[self.reward_mem_idx] = done
            self.trun_mem[self.reward_mem_idx] = trun

            self.reward_buffer[stream].append(self.reward_mem_idx)
            self.reward_mem_idx = (self.reward_mem_idx + 1) % self.storage_size

    def sample(self, batch_size, count=0):

        # get total sumtree priority
        p_total = self.st.total()

        # first use sumtree prios to get the indices
        segment_length = p_total / batch_size
        segment_starts = np.arange(batch_size) * segment_length

        samples = np.random.uniform(0.0, segment_length, [batch_size]) + segment_starts

        prios, idxs, tree_idxs = self.st.find(samples)

        probs = prios / p_total

        # Compute importance-sampling weights on CPU first (avoids GPU->CPU sync for NaN check)
        weights = (self.capacity * probs) ** -self.alpha
        w_max = weights.max()
        if not np.isfinite(w_max) or w_max == 0 or np.isnan(weights).any():
            if count >= 5:
                raise Exception("Weights Contained NaNs!")
            return self.sample(batch_size, count + 1)

        # fetch pointers directly from structured array fields (zero-copy views)
        pointers = self.pointer_mem[idxs]
        state_pointers = pointers['state']
        n_state_pointers = pointers['n_state']
        reward_pointers = pointers['reward']
        action_pointers = reward_pointers[:, 0] if self.n_step > 1 else reward_pointers

        # reward and dones just use the same pointer. actions just use the first one
        rewards = self.reward_mem[reward_pointers]
        dones = self.done_mem[reward_pointers]
        truns = self.trun_mem[reward_pointers]
        actions = self.action_mem[action_pointers]

        # apply n_step cumulation to rewards and dones
        if self.n_step > 1:
            rewards, dones = self.compute_discounted_rewards_batch(rewards, dones, truns)

        # Transfer states as uint8 (4x less PCIe bandwidth); forward() converts to float/255 on GPU
        states = torch.from_numpy(self.state_mem[state_pointers]).to(self.device, non_blocking=True)
        n_states = torch.from_numpy(self.state_mem[n_state_pointers]).to(self.device, non_blocking=True)
        rewards = torch.from_numpy(np.ascontiguousarray(rewards, dtype=np.float32)).to(self.device, non_blocking=True)
        dones = torch.from_numpy(np.ascontiguousarray(dones, dtype=np.bool_)).to(self.device, non_blocking=True)
        actions = torch.from_numpy(np.ascontiguousarray(actions, dtype=np.int64)).to(self.device, non_blocking=True)
        weights = torch.from_numpy((weights / w_max).astype(np.float32)).to(self.device, non_blocking=True)

        # return batch
        return tree_idxs, states, actions, rewards, n_states, dones, weights

    def compute_discounted_rewards_batch(self, rewards_batch, dones_batch, truns_batch):
        """
        Vectorized n-step discounted rewards & terminal flags.
        Stops accumulating at the first step where either done or trun occurs;
        cumulative_dones is True only when that stopping step is a true done (not trun).
        """
        batch_size, n_step = rewards_batch.shape
        break_mask = dones_batch | truns_batch

        break_exists = break_mask.any(axis=1)
        break_indices = np.full(batch_size, n_step - 1, dtype=np.int32)
        if np.any(break_exists):
            break_indices[break_exists] = np.argmax(break_mask[break_exists], axis=1)

        valid_mask = np.arange(n_step)[None, :] <= break_indices[:, None]
        discounted_rewards = np.sum(
            rewards_batch * self._n_step_discounts[None, :] * valid_mask,
            axis=1,
            dtype=np.float32
        )
        cumulative_dones = dones_batch[np.arange(batch_size), break_indices]
        return discounted_rewards, cumulative_dones

    def update_priorities(self, idxs, priorities):
        priorities = priorities + self.eps

        # for idx, priority in zip(idxs, priorities):
        #     self._set_priority_min(idx - self.size + 1, sqrt(priority))

        if np.isnan(priorities).any():
            print("NaN found in priority!")
            print(f"priorities: {priorities}")

        self.max_prio = max(self.max_prio, np.max(priorities))
        self.st.update(idxs, priorities ** self.alpha)

    def clear(self):
        """Reset replay buffer in-place (zero extra RAM allocation) for clean phase transitions."""
        self.st.sum_tree.fill(0.0)
        self.st.index = 0
        self.st.full = False
        self.st.max = 1
        self.index = 0
        self.capacity = 0
        self.point_mem_idx = 0
        self.state_mem_idx = 0
        self.reward_mem_idx = 0
        self.max_prio = 1
        n_envs = len(self.last_terminal)
        self.last_terminal = [True for _ in range(n_envs)]
        self.tstep_counter = [0 for _ in range(n_envs)]
        self.state_buffer = [[] for _ in range(n_envs)]
        self.reward_buffer = [[] for _ in range(n_envs)]


############## A few smaller functions to assist the main program

class EpsilonGreedy:
    def __init__(self, eps_start, eps_steps, eps_final, action_space):
        self.eps_start = eps_start
        self.eps = eps_start
        self.steps = max(1, int(eps_steps))
        self.eps_final = eps_final
        self.decay_per_step = (eps_start - eps_final) / self.steps
        self.action_space = action_space

    def update_eps(self):
        if self.eps > self.eps_final:
            self.eps = max(self.eps - self.decay_per_step, self.eps_final)

    def choose_action(self):
        if np.random.random() > self.eps:
            return None
        else:
            return np.random.choice(self.action_space)


def randomise_action_batch(x, probs, n_actions):
    mask = torch.rand(x.shape) < probs

    # Generate random values to replace the selected elements
    random_values = torch.randint(0, n_actions, x.shape)

    # Apply the mask to replace elements in the tensor with random values
    x[mask] = random_values[mask]

    return x


def choose_eval_action(observation, eval_net, n_actions, device, rng):
    with torch.no_grad():
        state = T.tensor(observation, dtype=T.float).to(device)
        qvals = eval_net.qvals(state, advantages_only=True)
        x = T.argmax(qvals, dim=1).cpu()

        if rng > 0.:
            # Generate a mask with the given probability
            x = randomise_action_batch(x, 0.01, n_actions)

    return x


def create_network(input_dims, n_actions, spectral_norm, device, model_size, maxpool_size,
                   linear_size, num_tau, ncos, layer_norm=True):

    return ImpalaCNNLargeIQN(input_dims[0], n_actions, spectral=spectral_norm, device=device,
                             model_size=model_size, num_tau=num_tau, maxpool_size=maxpool_size,
                             linear_size=linear_size, ncos=ncos, layer_norm=layer_norm)


#################### The big ol agent class, be prepared

class Agent:
    def __init__(self, n_actions, input_dims, device, num_envs, agent_name, total_frames, testing=False, batch_size=256
                 , rr=1, maxpool_size=6, lr=1e-4, target_replace=500, spectral=True, discount=0.997, taus=8, model_size=2,
                 linear_size=512, ncos=64, non_factorised=False, replay_period=None, framestack=4, rgb=False, imagex=84,
                 imagey=84, per_alpha=0.2, max_mem_size=524288, eps_steps=500000, eps_disable=True, n=3,
                 munch_alpha=0.9, grad_clip=10, layer_norm=True, spi=1, min_sampling_size=None,
                 env_steps_per_grad=32, amp=True, eval_only=False):

        self.per_alpha = per_alpha

        self.procgen = True if input_dims[1] == 64 else False
        self.grad_clip = grad_clip

        self.n_actions = n_actions
        self.input_dims = input_dims
        self.device = device
        self.agent_name = agent_name
        self.testing = testing
        self.eval_only = eval_only

        self.layer_norm = bool(layer_norm)

        self.loading_checkpoint = False

        self.per_beta = 0.45

        self.replay_ratio = int(rr) if rr > 0.99 else float(rr)
        self.total_frames = total_frames
        self.num_envs = num_envs

        if min_sampling_size is not None:
            self.min_sampling_size = int(min_sampling_size)
        elif self.testing:
            self.min_sampling_size = 8000
        else:
            self.min_sampling_size = 40000

        self.lr = lr

        # Fractional gradient credit scheduler: works cleanly for ANY num_envs and spreads
        # GPU updates evenly across Dolphin env steps so GPU compute overlaps with emulation.
        if replay_period is not None and env_steps_per_grad is None:
            self.env_steps_per_grad = max(1.0, float(replay_period) * self.num_envs / max(1, spi))
        else:
            self.env_steps_per_grad = max(1.0, float(env_steps_per_grad))
        self.replay_period = self.env_steps_per_grad / max(1, self.num_envs)
        self.spi = spi
        self._grad_credit = 0.0

        self.total_grad_steps = max(1.0, (self.total_frames - self.min_sampling_size) / self.env_steps_per_grad)

        self.priority_weight_increase = (1 - self.per_beta) / self.total_grad_steps

        self.action_space = [i for i in range(self.n_actions)]
        self.learn_step_counter = 0

        self.chkpt_dir = ""

        self.n = n
        self.gamma = discount
        self.discount_anneal = False
        self.batch_size = batch_size

        self.model_size = model_size  # Scaling of IMPALA network
        self.maxpool_size = maxpool_size

        self.spectral_norm = bool(spectral)

        # this option is only available for non-impala. I could add it, but factorised seemed
        # to perform the same and is faster
        self.non_factorised = non_factorised

        self.ncos = ncos

        self.entropy_tau = 0.03
        self.lo = -1
        self.alpha = munch_alpha

        self.max_mem_size = max_mem_size

        self.replace_target_cnt = target_replace

        self.num_tau = taus

        if not self.loading_checkpoint and not self.testing and not self.eval_only:
            self.eps_start = 1.0
            self.eps_steps = eps_steps
            self.eps_final = 0.01
        else:
            self.eps_start = 0.00
            self.eps_steps = eps_steps
            self.eps_final = 0.00

        self.eps_disable = eps_disable
        self.epsilon = EpsilonGreedy(self.eps_start, self.eps_steps, self.eps_final, self.action_space)

        self.linear_size = linear_size

        self.framestack = framestack
        self.rgb = rgb
        if self.eval_only:
            self.memory = None
        else:
            self.memory = PER(self.max_mem_size, device, self.n, num_envs, self.gamma, alpha=self.per_alpha,
                              beta=self.per_beta, framestack=self.framestack, rgb=self.rgb, imagex=imagex, imagey=imagey)

        self.network_creator_fn = partial(create_network, self.input_dims, self.n_actions, self.spectral_norm,
                                          self.device, self.model_size, self.maxpool_size, self.linear_size,
                                          self.num_tau, self.ncos, layer_norm=self.layer_norm)

        self.net = self.network_creator_fn()
        self.tgt_net = self.network_creator_fn()

        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr, eps=0.005 / self.batch_size)

        # Automatic Mixed Precision (AMP) on CUDA: uses BF16 on Ampere+ (e.g., RTX 3050)
        # or FP16 + GradScaler on pre-Ampere GPUs. Loss/Munchausen math stays in FP32.
        self.use_amp = bool(amp) and (torch.device(device).type == 'cuda')
        if self.use_amp:
            if torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
                self.scaler = None
            else:
                self.amp_dtype = torch.float16
                self.scaler = torch.amp.GradScaler('cuda')
        else:
            self.amp_dtype = torch.float32
            self.scaler = None

        self.net.train()

        self.eval_net = None

        for param in self.tgt_net.parameters():
            param.requires_grad = False

        self.env_steps = 0
        self.session_steps = 0
        self.resume_warmup = 0
        self.grad_steps = 0
        self.last_loss = None
        self.last_q_mean = None

        self.replay_ratio_cnt = 0
        self.eval_mode = self.eval_only

    def prep_evaluation(self):
        self.eval_net = deepcopy(self.net)
        self.disable_noise(self.eval_net)

    @torch.no_grad()
    def reset_noise(self, net):
        for m in net.modules():
            if isinstance(m, FactorizedNoisyLinear):
                m.reset_noise()

    @torch.no_grad()
    def disable_noise(self, net):
        for m in net.modules():
            if isinstance(m, FactorizedNoisyLinear):
                m.disable_noise()

    def choose_action(self, observation):
        # Fast path: skip GPU forward pass completely during pure-random warmup
        if (not self.eval_mode and not self.loading_checkpoint
                and self.env_steps < self.min_sampling_size and self.epsilon.eps >= 1.0):
            return torch.randint(0, self.n_actions, (len(observation),))

        with T.no_grad():
            if not self.eval_mode:
                self.reset_noise(self.net)

            state = torch.from_numpy(np.ascontiguousarray(observation)).to(self.net.device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                qvals = self.net.qvals(state, advantages_only=True)
            x = T.argmax(qvals, dim=1).cpu()

            # epsilon actions are disabled after 100M frames (25M steps)
            if not self.eval_mode and (self.env_steps < self.min_sampling_size or (self.env_steps < 25000000 and self.eps_disable)):
                probs = self.epsilon.eps
                if probs > 0.0:
                    x = randomise_action_batch(x, probs, self.n_actions)

            return x

    def store_transition(self, state, action, reward, next_state, done, trun, stream, prio=True):

        if self.rgb:
            # expand dims to create "framestack" dim, so it works with my replay buffer
            state = np.expand_dims(state, axis=0)
            next_state = np.expand_dims(next_state, axis=0)

        self.memory.append(state, action, reward, next_state, done, trun, stream, prio=prio)

        # Only decay epsilon once warmup has finished and actual learning begins
        if self.env_steps >= self.min_sampling_size and self.session_steps >= self.resume_warmup:
            self.epsilon.update_eps()
        self.env_steps += 1
        self.session_steps += 1

        if self.env_steps == self.min_sampling_size + 100:
            print("Training is running successfully!", flush=True)

    def replace_target_network(self):
        self.tgt_net.load_state_dict(self.net.state_dict())

    def save_model(self):
        self.net.save_checkpoint(f"{self.agent_name}_{self.env_steps // 1000}k")

    def save_training_checkpoint(self, path, extra_state=None):
        payload = {
            'net': self.net.state_dict(),
            'tgt_net': self.tgt_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'env_steps': self.env_steps,
            'grad_steps': self.grad_steps,
            'eps': self.epsilon.eps,
            'config': {
                'n_actions': self.n_actions,
                'layer_norm': self.layer_norm,
                'model_size': self.model_size,
                'linear_size': self.linear_size,
                'spectral': self.spectral_norm,
                'taus': self.num_tau,
                'ncos': self.ncos,
                'framestack': self.framestack,
            },
            'extra': extra_state or {},
        }
        tmp_path = str(path) + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def load_training_checkpoint(self, path, resume_warmup=10000, resume_eps=0.05):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and 'net' in ckpt:
            self.net.load_state_dict(ckpt['net'])
            self.tgt_net.load_state_dict(ckpt['tgt_net'])
            if 'optimizer' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer'])
            self.env_steps = int(ckpt.get('env_steps', 0))
            self.grad_steps = int(ckpt.get('grad_steps', 0))
            self.epsilon.eps = float(ckpt.get('eps', self.epsilon.eps_final))
            extra = ckpt.get('extra', {})
        else:
            # Legacy raw .model state_dict (e.g. *_14M.model from previous runs)
            self.net.load_state_dict(ckpt)
            self.tgt_net.load_state_dict(ckpt)
            # Infer prior env_steps from filename: _<N>k.model (N*1000) or legacy _<N>M.model (N*250000)
            import re
            bname = os.path.basename(str(path))
            mk = re.search(r'_(\d+)k\.model$', bname)
            mm = re.search(r'_(\d+)M\.model$', bname)
            if mk:
                inferred_steps = int(mk.group(1)) * 1000
            elif mm:
                inferred_steps = int(mm.group(1)) * 250000
            else:
                inferred_steps = self.min_sampling_size
            self.env_steps = max(inferred_steps, self.min_sampling_size)
            self.grad_steps = 0
            self.epsilon.eps = float(resume_eps)
            extra = {'steps': self.env_steps}
        self.loading_checkpoint = True
        self.session_steps = 0
        self.resume_warmup = max(int(resume_warmup), self.batch_size + self.n + self.framestack)
        return extra

    def load_models(self, name):
        self.net.load_checkpoint(name)
        self.tgt_net.load_checkpoint(name)

    def set_lr(self, new_lr):
        self.lr = float(new_lr)
        for pg in self.optimizer.param_groups:
            pg['lr'] = self.lr

    def reset_replay_buffer(self, warmup_steps=10000, new_eps=None, new_lr=None):
        """Clear PER in-place and prepare a short on-policy refill warmup for a new phase."""
        if self.memory is not None:
            self.memory.clear()
        self.session_steps = 0
        self.resume_warmup = max(int(warmup_steps), self.batch_size + self.n + self.framestack)
        self._grad_credit = 0.0
        self.loading_checkpoint = True
        if new_eps is not None:
            self.epsilon.eps = float(new_eps)
        if new_lr is not None:
            self.set_lr(new_lr)

    def learn(self, active_envs=None):
        if self.eval_only or self.memory is None:
            return
        if self.env_steps < self.min_sampling_size or self.session_steps < self.resume_warmup:
            return
        if self.memory.capacity < self.batch_size:
            return

        n_active = self.num_envs if active_envs is None else active_envs
        self._grad_credit += n_active / self.env_steps_per_grad
        while self._grad_credit >= 1.0:
            self.learn_call()
            self._grad_credit -= 1.0

    def learn_call(self):
        if self.env_steps < self.min_sampling_size or self.session_steps < self.resume_warmup:
            return
        if self.memory.capacity < self.batch_size:
            return

        self.reset_noise(self.net)
        self.reset_noise(self.tgt_net)

        if self.grad_steps % self.replace_target_cnt == 0:
            self.replace_target_network()

        idxs, states, actions, rewards, next_states, dones, weights = self.memory.sample(self.batch_size)

        self.optimizer.zero_grad(set_to_none=True)

        # Forward passes in AMP (BF16/FP16 on CUDA); cast outputs to FP32 for Munchausen & Huber loss
        with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
            q_k, taus = self.net(states)  # q_k: (batch_size, num_tau, n_actions)
        q_k = q_k.float()
        taus = taus.float()

        # Detach q_k for target computation to avoid tracking gradients
        q_k_detached = q_k.detach()

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                Q_targets_next, _ = self.tgt_net(next_states)
            Q_targets_next = Q_targets_next.float()

            # (batch, num_tau, actions)
            q_t_n = Q_targets_next.mean(dim=1)

            actions = actions.unsqueeze(1)
            rewards = rewards.unsqueeze(1)
            dones = dones.unsqueeze(1)
            weights = weights.unsqueeze(1)

            # calculate log-pi
            q_t_n_max = q_t_n.max(1)[0].unsqueeze(-1)
            logsum = torch.logsumexp(
                (q_t_n - q_t_n_max) / self.entropy_tau, 1).unsqueeze(-1)  # logsum trick
            tau_log_pi_next = (q_t_n - q_t_n_max - self.entropy_tau * logsum).unsqueeze(1)

            pi_target = F.softmax((q_t_n - q_t_n_max) / self.entropy_tau, dim=1).unsqueeze(1)

            Q_target = (self.gamma ** self.n * (
                    pi_target * (Q_targets_next - tau_log_pi_next) * (~dones.unsqueeze(-1))).sum(2)).unsqueeze(1)

            q_k_target = q_k_detached.mean(dim=1)  # (batch_size, n_actions)
            v_k_target = q_k_target.max(1)[0].unsqueeze(-1)
            tau_log_pik = q_k_target - v_k_target - self.entropy_tau * torch.logsumexp(
                (q_k_target - v_k_target) / self.entropy_tau, 1).unsqueeze(-1)

            munchausen_addon = tau_log_pik.gather(1, actions)

            # calc munchausen reward:
            munchausen_reward = (
                    rewards + self.alpha * torch.clamp(munchausen_addon, min=self.lo, max=0)).unsqueeze(-1)
            # Compute Q targets for current states
            Q_targets = munchausen_reward + Q_target

        # Get expected Q values from local model
        Q_expected = q_k.gather(2, actions.unsqueeze(-1).expand(self.batch_size, self.num_tau, 1))

        # Quantile Huber loss (in FP32)
        td_error = Q_targets - Q_expected
        loss_v = torch.abs(td_error).sum(dim=1).mean(dim=1).detach()
        huber_l = calculate_huber_loss(td_error, 1.0, self.num_tau)
        quantil_l = abs(taus - (td_error.detach() < 0).float()) * huber_l

        loss = quantil_l.sum(dim=1).mean(dim=1, keepdim=True)

        # PER weights (already on self.device)
        loss = (loss * weights).mean()

        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
            self.optimizer.step()

        # update PER prios (done after backward/step to maximize GPU/CPU overlap)
        self.memory.update_priorities(idxs, loss_v.cpu().numpy())
        self.last_loss = float(loss.detach())
        self.last_q_mean = float(q_k_detached.mean())

        self.grad_steps += 1
        if self.grad_steps % 10000 == 0:
            print(f"Completed {self.grad_steps} gradient steps", flush=True)


def calculate_huber_loss(td_errors, k=1.0, taus=8):
    """
    Calculate huber loss element-wisely depending on kappa k.
    """
    loss = torch.where(td_errors.abs() <= k, 0.5 * td_errors.pow(2), k * (td_errors.abs() - 0.5 * k))
    assert loss.shape == (td_errors.shape[0], taus, taus), "huber loss has wrong shape"
    return loss


def huber_loss(td_errors, k=1.0):
    """
    Calculate huber loss element-wisely depending on kappa k.
    """
    loss = torch.where(td_errors.abs() <= k, 0.5 * td_errors.pow(2), k * (td_errors.abs() - 0.5 * k))
    return loss


def non_default_args(args, parser):
    excluded = {"include_evals", "eval_envs", "num_eval_episodes", "analy", "resume", "resume_warmup", "resume_eps"}
    result = []
    for arg in vars(args):
        user_val = getattr(args, arg)
        default_val = parser.get_default(arg)
        if user_val != default_val and default_val != "NameThisGame" and arg not in excluded:
            result.append(f"{arg}={user_val}")
    return ', '.join(result)


def format_arguments(arg_string):
    arg_string = arg_string.replace('=', '')
    arg_string = arg_string.replace('True', '1')
    arg_string = arg_string.replace('False', '0')
    arg_string = arg_string.replace(', ', '_')
    return arg_string


class PhaseController:
    """
    Automatic curriculum manager for ESTRATEGIA.md (Phases 1 -> 2 -> 3).
    Tracks rolling episode metrics from DolphinScript telemetry and automatically
    promotes between phases (saving snapshots, resetting PER, and lowering lr on Phase 3).
    """
    def __init__(self, phase_arg="auto", start_phase=1, window_size=50, check_every=25, required_streak=3):
        self.phase_arg = str(phase_arg).lower()
        self.auto = (self.phase_arg == "auto")
        if self.auto:
            self.current_phase = max(1, min(3, int(start_phase)))
        elif self.phase_arg == "unified":
            self.current_phase = 3
        else:
            self.current_phase = max(0, min(3, int(self.phase_arg)))

        self.window_size = int(window_size)
        self.check_every = int(check_every)
        self.required_streak = int(required_streak)

        self.recent_eps = []
        self.phase_ep_count = 0
        self.streak = 0
        self.total_laps_completed = 0  # V counter for Phase 1 decreasing wall-hit ceiling: max(2, 50 - V)
        self.winner_saved = False

    def record_episode(self, ep_info):
        """Record one completed episode. Returns promotion event string or None."""
        if not ep_info:
            return None
        # Ignore stale episodes from a previous phase still finishing during a transition
        if int(ep_info.get("phase", self.current_phase)) != self.current_phase:
            return None

        self.recent_eps.append(ep_info)
        if len(self.recent_eps) > self.window_size:
            self.recent_eps.pop(0)
        self.phase_ep_count += 1

        if ep_info.get("max_race_com", 0.0) >= 2.0:
            self.total_laps_completed += max(1, int(ep_info.get("laps_gained", 1.0)))

        if not self.auto:
            return None
        if len(self.recent_eps) < self.window_size or (self.phase_ep_count % self.check_every) != 0:
            return None

        m = self.metrics()
        if self.current_phase == 1:
            wall_cap = max(2.0, 50.0 - self.total_laps_completed)
            passed = (m["pct_lap1"] >= 0.75) and (m["pct_timeout"] < 0.15) and (m["walls_per_lap"] <= wall_cap)
            self.streak = self.streak + 1 if passed else 0
            if self.streak >= self.required_streak:
                return "promote_to_2"
        elif self.current_phase == 2:
            passed = (m["pct_finish"] >= 0.80) and (m["pct_timeout"] < 0.10)
            self.streak = self.streak + 1 if passed else 0
            if self.streak >= self.required_streak:
                return "promote_to_3"
        elif self.current_phase == 3 and not self.winner_saved:
            passed = (m["pct_win"] >= 0.80) and (m["pct_finish"] >= 0.90)
            self.streak = self.streak + 1 if passed else 0
            if self.streak >= self.required_streak:
                self.winner_saved = True
                return "phase3_winner"
        return None

    def advance_phase(self, new_phase):
        self.current_phase = int(new_phase)
        self.recent_eps = []
        self.phase_ep_count = 0
        self.streak = 0

    def metrics(self):
        n = len(self.recent_eps)
        if n == 0:
            return {
                "n": 0, "pct_lap1": 0.0, "pct_finish": 0.0, "pct_win": 0.0,
                "pct_timeout": 0.0, "avg_laps": 0.0, "walls_per_lap": 0.0, "avg_pos": 12.0,
            }
        pct_lap1 = sum(1 for e in self.recent_eps if e.get("max_race_com", 0.0) >= 2.0) / n
        pct_finish = sum(1 for e in self.recent_eps if e.get("finished", False)) / n
        pct_win = sum(1 for e in self.recent_eps if e.get("won", False)) / n
        pct_timeout = sum(1 for e in self.recent_eps if e.get("timeout", False)) / n
        avg_laps = sum(float(e.get("laps_gained", 0.0)) for e in self.recent_eps) / n
        total_laps = sum(max(0.25, float(e.get("laps_gained", 0.0))) for e in self.recent_eps)
        total_walls = sum(int(e.get("wall_hits", 0)) for e in self.recent_eps)
        walls_per_lap = total_walls / max(1e-6, total_laps)
        avg_pos = sum(int(e.get("race_pos", 12)) for e in self.recent_eps) / n
        return {
            "n": n, "pct_lap1": pct_lap1, "pct_finish": pct_finish, "pct_win": pct_win,
            "pct_timeout": pct_timeout, "avg_laps": avg_laps,
            "walls_per_lap": walls_per_lap, "avg_pos": avg_pos,
        }

    def summary_str(self):
        m = self.metrics()
        if m["n"] == 0:
            return f"phase={self.current_phase}"
        base = (f"phase={self.current_phase} fin={m['pct_finish']*100:.0f}% "
                f"win={m['pct_win']*100:.0f}% to={m['pct_timeout']*100:.0f}% "
                f"laps={m['avg_laps']:.2f} walls/lap={m['walls_per_lap']:.1f} pos={m['avg_pos']:.1f}")
        if self.auto:
            base += f" streak={self.streak}/{self.required_streak}"
        return base

    def state_dict(self):
        return {
            "phase_arg": self.phase_arg,
            "auto": self.auto,
            "current_phase": self.current_phase,
            "recent_eps": self.recent_eps[-self.window_size:],
            "phase_ep_count": self.phase_ep_count,
            "streak": self.streak,
            "total_laps_completed": self.total_laps_completed,
            "winner_saved": self.winner_saved,
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.current_phase = int(state.get("current_phase", self.current_phase))
        self.recent_eps = list(state.get("recent_eps", []))[-self.window_size:]
        self.phase_ep_count = int(state.get("phase_ep_count", 0))
        self.streak = int(state.get("streak", 0))
        self.total_laps_completed = int(state.get("total_laps_completed", 0))
        self.winner_saved = bool(state.get("winner_saved", False))


def _save_progress(agent, agent_name, scores, steps, episodes, next_eval, testing, phase_ctrl=None):
    print("Saving Model & Checkpoint...", flush=True)
    agent.save_model()
    extra = {
        'agent_name': agent_name,
        'steps': steps,
        'episodes': episodes,
        'scores': scores,
        'next_eval': next_eval,
        'phase_controller': phase_ctrl.state_dict() if phase_ctrl is not None else None,
    }
    agent.save_training_checkpoint("checkpoint_latest.pt", extra_state=extra)

    fname = agent_name + "Experiment.npy"
    if not testing:
        np.save(fname, np.array(scores))

    if len(scores) == 0:
        return

    window = min(200, len(scores))
    episode_scores = np.array([s[0] for s in scores], dtype=np.float64)
    episode_steps = np.array([s[1] for s in scores], dtype=np.float64)

    cumsum = np.cumsum(np.insert(episode_scores, 0, 0.0))
    moving_avg = (cumsum[window:] - cumsum[:-window]) / window
    avg_steps = episode_steps[window - 1:]

    plt.figure(figsize=(8, 5))
    plt.plot(avg_steps, moving_avg, label=f'{window}-episode moving average')
    plt.xlabel('Steps')
    plt.ylabel('Score (smoothed)')
    plt.title('Smoothed Episode Scores Over Time')
    plt.grid(True)
    plt.tight_layout()
    plt.legend()

    plt.savefig('scores_over_time_smoothed.png')
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    # environment setup
    parser.add_argument('--game', type=str, default="MarioKart")

    parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--frames', type=int, default=80000000)
    parser.add_argument('--eval_envs', type=int, default=10)

    parser.add_argument('--bs', type=int, default=256)

    parser.add_argument('--repeat', type=int, default=0)

    parser.add_argument('--framestack', type=int, default=4)

    # agent setup
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--nstep', type=int, default=3)
    parser.add_argument('--maxpool_size', type=int, default=6)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--testing', type=bool, default=False)
    parser.add_argument('--munch_alpha', type=float, default=0.9)
    parser.add_argument('--grad_clip', type=int, default=10)

    parser.add_argument('--spectral', type=int, default=1)
    parser.add_argument('--discount', type=float, default=0.997)
    parser.add_argument('--taus', type=int, default=8)
    parser.add_argument('--c', type=int, default=500)
    parser.add_argument('--linear_size', type=int, default=512)
    parser.add_argument('--model_size', type=float, default=2)

    parser.add_argument('--ncos', type=int, default=64)
    parser.add_argument('--per_alpha', type=float, default=0.2)
    parser.add_argument('--per_beta_anneal', type=int, default=0)
    parser.add_argument('--layer_norm', type=int, default=1)
    parser.add_argument('--eps_steps', type=int, default=500000)
    parser.add_argument('--eps_disable', type=int, default=1)
    parser.add_argument('--min_sampling_size', type=int, default=40000)
    parser.add_argument('--env_steps_per_grad', type=float, default=32.0)
    parser.add_argument('--eval_every', type=int, default=100000)
    parser.add_argument('--amp', type=int, default=1)
    # Curriculum phases (ESTRATEGIA.md): "auto" (1->2->3 automatically), "unified" (=3), or fixed "0"|"1"|"2"|"3"
    parser.add_argument('--phase', type=str, default="auto")
    parser.add_argument('--start_phase', type=int, default=1)
    parser.add_argument('--random_start_frames', type=int, default=8)
    # replay buffer size in transitions. Frame storage is 1.25x this (75x140 uint8 each, ~10.5KB):
    # 1048576 ≈ 13.8GB of RAM, 524288 ≈ 6.9GB, 262144 ≈ 3.4GB
    parser.add_argument('--mem_size', type=int, default=524288)
    # Pause/resume support: pass path to checkpoint_latest.pt, legacy .model, or run folder
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--resume_warmup', type=int, default=10000)
    parser.add_argument('--resume_eps', type=float, default=0.05)

    args = parser.parse_args()

    arg_string = non_default_args(args, parser)
    formatted_string = format_arguments(arg_string)
    print(formatted_string)

    game = args.game
    envs = args.envs
    bs = args.bs
    c = args.c
    lr = args.lr
    framestack = args.framestack
    device_name = args.device
    nstep = args.nstep
    maxpool_size = args.maxpool_size
    munch_alpha = args.munch_alpha
    grad_clip = args.grad_clip
    spectral = args.spectral
    discount = args.discount
    linear_size = args.linear_size
    taus = args.taus
    model_size = args.model_size
    frames = args.frames // 4
    ncos = args.ncos
    per_alpha = args.per_alpha
    eps_steps = args.eps_steps
    eps_disable = args.eps_disable
    layer_norm = args.layer_norm

    phase_ctrl = PhaseController(phase_arg=args.phase, start_phase=args.start_phase)
    random_start_frames = 0 if phase_ctrl.current_phase == 0 else max(0, args.random_start_frames)

    # Warn if replay buffer would risk swapping to disk on this machine
    est_buf_gb = (args.mem_size * 1.25 * 75 * 140) / (1024 ** 3)
    try:
        import psutil
        total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
        print(f"Replay buffer estimate: {est_buf_gb:.2f} GB (RAM available: {avail_ram_gb:.1f}/{total_ram_gb:.1f} GB)")
        if est_buf_gb > avail_ram_gb * 0.75:
            print(f"[WARN] Replay buffer ({est_buf_gb:.1f} GB) is large relative to available RAM ({avail_ram_gb:.1f} GB). "
                  f"Consider --mem_size 262144 (~3.4 GB) to avoid Windows pagefile swapping!")
    except Exception:
        pass

    frame_name = str(int(args.frames / 1000000)) + "M"
    agent_name = "BTR_" + game + frame_name
    if len(formatted_string) > 2:
        agent_name += '_' + formatted_string

    print("Agent Name:" + str(agent_name))
    testing = args.testing

    # Resolve resume checkpoint before changing working directory
    resume_ckpt_path = None
    run_dir = None
    if args.resume is not None:
        candidate = os.path.abspath(args.resume)
        if os.path.isdir(candidate):
            run_dir = candidate
            resume_ckpt_path = os.path.join(candidate, "checkpoint_latest.pt")
        else:
            resume_ckpt_path = candidate
            run_dir = os.path.dirname(candidate)
        if not os.path.exists(resume_ckpt_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt_path}")
        print(f"Resuming training from: {resume_ckpt_path}")
        # Auto-match network architecture & phase state from saved checkpoint (supports both .pt and legacy .model)
        _ckpt_meta = torch.load(resume_ckpt_path, map_location='cpu', weights_only=False)
        if isinstance(_ckpt_meta, dict) and 'net' in _ckpt_meta:
            _cfg = _ckpt_meta.get('config', {})
            if _cfg:
                layer_norm = int(_cfg.get('layer_norm', layer_norm))
                model_size = float(_cfg.get('model_size', model_size))
                linear_size = int(_cfg.get('linear_size', linear_size))
                spectral = int(_cfg.get('spectral', spectral))
                taus = int(_cfg.get('taus', taus))
                ncos = int(_cfg.get('ncos', ncos))
                framestack = int(_cfg.get('framestack', framestack))
            _extra_meta = _ckpt_meta.get('extra', {})
            if _extra_meta.get('agent_name'):
                agent_name = _extra_meta['agent_name']
            if _extra_meta.get('phase_controller') and args.phase == "auto":
                phase_ctrl.load_state_dict(_extra_meta['phase_controller'])
                random_start_frames = 0 if phase_ctrl.current_phase == 0 else max(0, args.random_start_frames)
        elif isinstance(_ckpt_meta, dict):
            has_ln = any('LN_V' in k or 'LN_A' in k for k in _ckpt_meta.keys())
            layer_norm = 1 if has_ln else 0
            print(f"[Resume] Legacy .model detected (auto-detected layer_norm={layer_norm})")
        del _ckpt_meta
        os.chdir(run_dir)
    elif not testing:
        counter = 0
        while True:
            if counter == 0:
                new_dir_name = agent_name
            else:
                new_dir_name = f"{agent_name}_{counter}"
            if not os.path.exists(new_dir_name):
                break
            counter += 1
        os.mkdir(new_dir_name)
        run_dir = os.path.abspath(new_dir_name)
        print(f"Created directory: {new_dir_name}")
        os.chdir(new_dir_name)
    else:
        run_dir = os.getcwd()

    if testing:
        envs = 2
        num_envs = 2
        eval_every = 11580000
        n_steps = 11560000
        bs = 32
        min_sampling_size = 8000
    else:
        num_envs = envs
        n_steps = frames
        eval_every = args.eval_every
        min_sampling_size = args.min_sampling_size
    next_eval = eval_every

    print("Currently Playing Game: " + str(game))

    if device_name is None:
        gpu = "0"
        device = torch.device('cuda:' + gpu if torch.cuda.is_available() else 'cpu')
        print(f"\nDevice: {device}. If this does not say (cuda), you should be worried."
              f" Running this on CPU is extremely slow\n")
    else:
        device = torch.device(device_name)
        print(f"\nDevice: {device}")

    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    env = DolphinEnv(envs, phase=phase_ctrl.current_phase, random_start_frames=random_start_frames)
    print(env.observation_space)
    print(env.action_space[0])

    agent = Agent(n_actions=env.action_space[0].n, input_dims=[framestack, 75, 140], device=device, num_envs=num_envs,
                  agent_name=agent_name, total_frames=n_steps, testing=testing, batch_size=bs, lr=lr,
                  maxpool_size=maxpool_size, target_replace=c, spectral=spectral, discount=discount, taus=taus,
                  model_size=model_size, linear_size=linear_size, ncos=ncos,
                  framestack=framestack, per_alpha=per_alpha, layer_norm=layer_norm,
                  eps_steps=eps_steps, eps_disable=eps_disable, n=nstep,
                  munch_alpha=munch_alpha, grad_clip=grad_clip, imagex=140, imagey=75,
                  max_mem_size=args.mem_size, min_sampling_size=min_sampling_size,
                  env_steps_per_grad=args.env_steps_per_grad, amp=bool(args.amp))

    print(f"AMP enabled: {agent.use_amp} (dtype={agent.amp_dtype}), "
          f"phase_mode={args.phase} (active={phase_ctrl.current_phase}, rand_start={random_start_frames}f), "
          f"env_steps_per_grad={agent.env_steps_per_grad}, min_sampling_size={agent.min_sampling_size}, "
          f"eps_steps={eps_steps}, layer_norm={agent.layer_norm}", flush=True)

    scores_temp = []
    steps = 0
    episodes = 0
    current_eval = 0
    scores_count = [0 for _ in range(num_envs)]
    scores = []

    if resume_ckpt_path is not None:
        extra = agent.load_training_checkpoint(
            resume_ckpt_path, resume_warmup=args.resume_warmup, resume_eps=args.resume_eps
        )
        # Always honor explicitly requested --lr (optimizer.load_state_dict restores old lr)
        agent.set_lr(lr)
        # When jumping to a new phase manually (e.g. Phase 2 -> Phase 3), allow small exploration bump
        prev_pc = extra.get('phase_controller') or {}
        if prev_pc and int(prev_pc.get('current_phase', phase_ctrl.current_phase)) != phase_ctrl.current_phase:
            agent.epsilon.eps = max(agent.epsilon.eps, float(args.resume_eps))
            print(f"[Phase Jump] Switched Phase {prev_pc.get('current_phase')} -> {phase_ctrl.current_phase} "
                  f"(lr={agent.lr}, eps={agent.epsilon.eps:.3f})", flush=True)
        steps = int(extra.get('steps', agent.env_steps))
        episodes = int(extra.get('episodes', 0))
        scores = list(extra.get('scores', []))
        if not scores:
            # If resuming from legacy .model inside an existing run folder, preserve prior Experiment.npy scores
            for _npy in os.listdir('.'):
                if _npy.endswith('Experiment.npy'):
                    try:
                        _arr = np.load(_npy)
                        if len(_arr) > 0:
                            scores = _arr.tolist()
                            episodes = len(scores)
                    except Exception:
                        pass
                    break
        scores_temp = [s[0] for s in scores[-200:]]
        next_eval = int(extra.get('next_eval', ((steps // eval_every) + 1) * eval_every))
        if next_eval <= steps:
            next_eval = ((steps // eval_every) + 1) * eval_every
        # Ensure target n_steps is strictly ahead of resumed steps
        if n_steps <= steps:
            n_steps = steps + frames
        print(f"Resumed at steps={steps}, env_steps={agent.env_steps}, grad_steps={agent.grad_steps}, "
              f"eps={agent.epsilon.eps:.4f}, phase={phase_ctrl.current_phase}, episodes={episodes}. "
              f"Refilling buffer for {agent.resume_warmup} steps...", flush=True)

    last_steps = steps
    last_time = time.time()
    log_every = 600
    next_log = steps + log_every

    # Optional live TensorBoard logging (writes into <run_dir>/tensorboard)
    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_dir = os.path.join(os.getcwd(), "tensorboard")
        tb_writer = SummaryWriter(log_dir=tb_dir)
        print(f"TensorBoard logging active: {tb_dir}", flush=True)
    except Exception as e:
        print(f"[Info] TensorBoard disabled ({e}). Install with 'pip install tensorboard' to enable.", flush=True)

    observation, info = env.reset()
    processes = []

    if testing:
        from torchsummary import summary
        summary(agent.net, (framestack, 75, 140))

    try:
        while steps < n_steps:
            try:
                action = agent.choose_action(observation)
            except Exception as e:
                print(f"Error: {e}")
                print(f"Observation: {observation}")
                raise Exception("Stop! Error Occurred")

            env.step_async(action)
            active_envs = num_envs - int(np.count_nonzero(env.is_resetting))
            agent.learn(active_envs=active_envs)
            observation_, reward, done_, trun_, info = env.step_wait()

            ep_infos = info.get("ep_info", [None] * num_envs)
            for i in range(num_envs):
                scores_count[i] += reward[i]
                if done_[i] or trun_[i]:
                    episodes += 1
                    scores.append([scores_count[i], steps])
                    scores_temp.append(scores_count[i])
                    scores_count[i] = 0

                    event = phase_ctrl.record_episode(ep_infos[i])
                    if event in ("promote_to_2", "promote_to_3"):
                        old_p = phase_ctrl.current_phase
                        new_p = 2 if event == "promote_to_2" else 3
                        print(f"\n{'='*70}\n[AUTO-CURRICULUM] Fase {old_p} SUPERADA ({phase_ctrl.summary_str()})!", flush=True)
                        print(f"[AUTO-CURRICULUM] Guardando backup phase{old_p}_completed y pasando a Fase {new_p}...\n{'='*70}", flush=True)
                        agent.net.save_checkpoint(f"{agent_name}_phase{old_p}_completed")
                        agent.save_training_checkpoint(
                            f"phase{old_p}_completed.pt",
                            extra_state={
                                'agent_name': agent_name, 'steps': steps, 'episodes': episodes,
                                'scores': scores, 'next_eval': next_eval,
                                'phase_controller': phase_ctrl.state_dict(),
                            },
                        )
                        phase_ctrl.advance_phase(new_p)
                        env.set_phase_config(new_p, random_start_frames)
                        new_lr = min(agent.lr, 5e-5) if new_p == 3 else agent.lr
                        agent.reset_replay_buffer(warmup_steps=args.resume_warmup, new_eps=0.03, new_lr=new_lr)
                        _save_progress(agent, agent_name, scores, steps, episodes, next_eval, testing, phase_ctrl=phase_ctrl)
                    elif event == "phase3_winner":
                        print(f"\n{'*'*70}\n[AUTO-CURRICULUM] ¡FASE 3 SUPERADA! ({phase_ctrl.summary_str()})", flush=True)
                        print(f"[AUTO-CURRICULUM] Guardado modelo ganador: {agent_name}_phase3_winner.model\n{'*'*70}", flush=True)
                        agent.net.save_checkpoint(f"{agent_name}_phase3_winner")
                        _save_progress(agent, agent_name, scores, steps, episodes, next_eval, testing, phase_ctrl=phase_ctrl)

            step_added = 0
            for stream in range(num_envs):

                if info["Ignore"][stream]:
                    continue

                if info["First"][stream]:
                    observation[stream] = observation_[stream]

                next_obs = observation_[stream] if not trun_[stream] else np.array(info["final_observation"][stream])
                agent.store_transition(observation[stream], action[stream], reward[stream], next_obs,
                                       done_[stream], trun_[stream], stream=stream)
                step_added += 1

            steps += step_added
            observation = observation_

            if steps >= next_log:
                elapsed = max(1e-6, time.time() - last_time)
                fps = (steps - last_steps) / elapsed
                avg_score = float(np.mean(scores_temp[-50:])) if len(scores_temp) > 0 else 0.0
                print(f'{agent_name} [{phase_ctrl.summary_str()}] avg_score {avg_score:.2f} steps {steps} '
                      f'fps {fps:.1f} (game_fps {fps * 4:.0f}) eps {agent.epsilon.eps:.3f} '
                      f'grads {agent.grad_steps} games {episodes}', flush=True)
                if tb_writer is not None:
                    tb_writer.add_scalar("train/avg_score", avg_score, steps)
                    tb_writer.add_scalar("train/fps", fps, steps)
                    tb_writer.add_scalar("train/game_fps", fps * 4.0, steps)
                    tb_writer.add_scalar("train/epsilon", agent.epsilon.eps, steps)
                    tb_writer.add_scalar("train/grad_steps", agent.grad_steps, steps)
                    tb_writer.add_scalar("train/lr", agent.lr, steps)
                    if agent.last_loss is not None:
                        tb_writer.add_scalar("train/loss", agent.last_loss, steps)
                    if agent.last_q_mean is not None:
                        tb_writer.add_scalar("train/q_mean", agent.last_q_mean, steps)
                    m = phase_ctrl.metrics()
                    tb_writer.add_scalar("curriculum/phase", phase_ctrl.current_phase, steps)
                    tb_writer.add_scalar("curriculum/streak", phase_ctrl.streak, steps)
                    if m["n"] > 0:
                        tb_writer.add_scalar("curriculum/pct_finish", m["pct_finish"] * 100.0, steps)
                        tb_writer.add_scalar("curriculum/pct_win", m["pct_win"] * 100.0, steps)
                        tb_writer.add_scalar("curriculum/pct_timeout", m["pct_timeout"] * 100.0, steps)
                        tb_writer.add_scalar("curriculum/avg_laps", m["avg_laps"], steps)
                        tb_writer.add_scalar("curriculum/walls_per_lap", m["walls_per_lap"], steps)
                        tb_writer.add_scalar("curriculum/avg_pos", m["avg_pos"], steps)
                last_steps = steps
                last_time = time.time()
                next_log = steps + log_every

            # Evaluation / Checkpointing
            if steps >= next_eval or steps >= n_steps:
                _save_progress(agent, agent_name, scores, steps, episodes, next_eval + eval_every, testing, phase_ctrl=phase_ctrl)
                current_eval += 1
                next_eval += eval_every

    except KeyboardInterrupt:
        print("\n[Interrupt] Ctrl+C recibido. Guardando checkpoint para poder reanudar después...", flush=True)
        _save_progress(agent, agent_name, scores, steps, episodes, next_eval, testing, phase_ctrl=phase_ctrl)
        ckpt_abs = os.path.join(os.getcwd(), "checkpoint_latest.pt")
        print(f"[Interrupt] Guardado en: {ckpt_abs}", flush=True)
        print(f"[Interrupt] Para continuar más tarde ejecuta:\n    python BTR.py --resume \"{ckpt_abs}\"", flush=True)
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
                tb_writer.close()
            except Exception:
                pass
        for process in processes:
            process.join()
        env.close()

    print("Job finished cleanly!")


if __name__ == '__main__':
    mp.set_start_method('spawn')
    main()