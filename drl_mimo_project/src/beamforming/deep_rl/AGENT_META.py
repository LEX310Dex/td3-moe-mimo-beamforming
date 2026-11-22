"""
ENSEMBLE TD3 AGENT FOR MULTI-ALGORITHM LEARNING
===============================================
Enhanced TD3 architecture for 9D action space with specialized
output layers for blending weights and power allocation.

Author: Slimani Walid - Computer Systems & Telecommunications Engineering
Revolutionary DRL-MIMO Project - Graduation Thesis
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import random
from typing import Dict, List, Tuple
import os
from drl_mimo_project.src.beamforming.deep_rl.INTELECT import IntelligentContextAwareActor


class ReplayBuffer:
    """Experience replay buffer"""
    
    def __init__(self, state_dim: int, action_dim: int, max_size: int = 100000):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        self.states = np.zeros((max_size, state_dim))
        self.actions = np.zeros((max_size, action_dim))
        self.rewards = np.zeros((max_size, 1))
        self.next_states = np.zeros((max_size, state_dim))
        self.dones = np.zeros((max_size, 1))
    
    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size: int) -> Tuple:
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.FloatTensor(self.states[indices]),
            torch.FloatTensor(self.actions[indices]),
            torch.FloatTensor(self.rewards[indices]),
            torch.FloatTensor(self.next_states[indices]),
            torch.FloatTensor(self.dones[indices])
        )


class EnsembleActor(nn.Module):
    """
    Enhanced actor with specialized output heads for:
    - Blending weights (5D, softmax)
    - Power allocation (4D, positive)
    """
    
    def __init__(self, state_dim: int, num_algorithms: int = 3, 
                 num_users: int = 4, hidden_dims: List[int] = [384, 256]):
        super(EnsembleActor, self).__init__()
        
        self.num_algorithms = num_algorithms
        self.num_users = num_users
        
        # Shared layers
        self.fc1 = nn.Linear(state_dim, hidden_dims[0])
        self.ln1 = nn.LayerNorm(hidden_dims[0])
        
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2 = nn.LayerNorm(hidden_dims[1])
        
        # Specialized heads
        # Head 1: Algorithm blending weights (before softmax)
        self.blending_head = nn.Linear(hidden_dims[1], num_algorithms)
        
        # Head 2: Power allocation (before normalization)
        self.power_head = nn.Linear(hidden_dims[1], num_users)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state):
        # Shared processing
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        
        # Blending weights (softmax for probability distribution)
        blending_logits = self.blending_head(x)
        blending_weights = F.softmax(blending_logits, dim=-1)
        
        # Power allocation (sigmoid to [0,1])
        power_allocation = torch.sigmoid(self.power_head(x))
        
        # Concatenate outputs
        action = torch.cat([blending_weights, power_allocation], dim=-1)
        
        return action


class EnsembleCritic(nn.Module):
    """Twin Q-networks for ensemble action evaluation"""
    
    def __init__(self, state_dim: int, action_dim: int, 
                 hidden_dims: List[int] = [384, 256]):
        super(EnsembleCritic, self).__init__()
        
        # Q1 network
        self.fc1_q1 = nn.Linear(state_dim + action_dim, hidden_dims[0])
        self.ln1_q1 = nn.LayerNorm(hidden_dims[0])
        self.fc2_q1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2_q1 = nn.LayerNorm(hidden_dims[1])
        self.fc3_q1 = nn.Linear(hidden_dims[1], 1)
        
        # Q2 network
        self.fc1_q2 = nn.Linear(state_dim + action_dim, hidden_dims[0])
        self.ln1_q2 = nn.LayerNorm(hidden_dims[0])
        self.fc2_q2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2_q2 = nn.LayerNorm(hidden_dims[1])
        self.fc3_q2 = nn.Linear(hidden_dims[1], 1)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        
        # Q1
        q1 = F.relu(self.ln1_q1(self.fc1_q1(sa)))
        q1 = F.relu(self.ln2_q1(self.fc2_q1(q1)))
        q1 = self.fc3_q1(q1)
        
        # Q2
        q2 = F.relu(self.ln1_q2(self.fc1_q2(sa)))
        q2 = F.relu(self.ln2_q2(self.fc2_q2(q2)))
        q2 = self.fc3_q2(q2)
        
        return q1, q2
    
    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.ln1_q1(self.fc1_q1(sa)))
        q1 = F.relu(self.ln2_q1(self.fc2_q1(q1)))
        q1 = self.fc3_q1(q1)
        return q1


class EnsembleTD3Agent:
    """Enhanced TD3 agent for ensemble multi-algorithm learning"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,  # 5 blending + 4 power = 9D
        num_algorithms: int = 3,
        num_users: int = 4,
        learning_rate: float = 5e-4,  # Slightly lower for 9D
        gamma: float = 0.95,
        tau: float = 0.01,
        policy_noise: float = 0.15,
        noise_clip: float = 0.3,
        policy_delay: int = 2,
        device: str = 'cpu'
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.num_algorithms = num_algorithms
        self.num_users = num_users
        
        # Actor networks# ===== NEW: Use SNR-Gated Actor =====
        self.actor = IntelligentContextAwareActor(
            state_dim, num_algorithms, num_users
        ).to(device)
        self.actor_target = IntelligentContextAwareActor(
            state_dim, num_algorithms, num_users
        ).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        
        self.actor_scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.actor_optimizer,  T_max=140000, eta_min=1e-5
        )
        # Critic networks
        self.critic = EnsembleCritic(state_dim, action_dim).to(device)
        self.critic_target = EnsembleCritic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)
        
        self.critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        self.critic_optimizer, T_max=180000, eta_min=3e-5
        )
        
        # Training metrics
        self.total_steps = 0
        self.actor_loss_history = []
        self.critic_loss_history = []
        
        print(f"Ensemble TD3 Agent initialized on {device}")
        print(f"  Actor parameters: {sum(p.numel() for p in self.actor.parameters()):,}")
        print(f"  Critic parameters: {sum(p.numel() for p in self.critic.parameters()):,}")
        print(f"  Action space: {action_dim}D ({num_algorithms} blend + {num_users} power)")
    
   
    def select_action(self, state: np.ndarray, noise: float = 0.0) -> np.ndarray:
        """Select action with optional exploration noise"""
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        
        with torch.no_grad():
            # New actor returns (action, info_dict)
            action, info = self.actor(state, temperature=0.0)
            action = action.cpu().numpy().flatten()
        
        # Add exploration noise (carefully for constrained action space)
        if noise > 0:
            # Noise for blending weights (first 3)
            blending_noise = np.random.normal(0, noise * 0.5, self.num_algorithms)
            action[:self.num_algorithms] += blending_noise
            action[:self.num_algorithms] = np.clip(action[:self.num_algorithms], 0, 1)
            
            # Renormalize blending weights
            action[:self.num_algorithms] /= (np.sum(action[:self.num_algorithms]) + 1e-10)
            
            # Noise for power allocation (last 4)
            power_noise = np.random.normal(0, noise, self.num_users)
            action[self.num_algorithms:] += power_noise
            action[self.num_algorithms:] = np.clip(action[self.num_algorithms:], 0, 1)
        
        return action
    
    
    
    
   
    
    
    
    
    def train(self, replay_buffer: ReplayBuffer, batch_size: int = 128) -> Dict[str, float]:
        """
        SIMPLIFIED 2-Phase Training (No Soft Gates)

        Phase 1 (0-50K):  Train SNR router + experts with supervision
        Phase 2 (50K+):   Pure RL fine-tuning
        """
        self.total_steps += 1

        # Sample from replay buffer
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)
        state = state.to(self.device)
        action = action.to(self.device)
        reward = reward.to(self.device)
        next_state = next_state.to(self.device)
        done = done.to(self.device)

        # ===== Critic Update (always active) =====
        with torch.no_grad():
            next_action, _ = self.actor_target(next_state, temperature=0.0)  # Returns (action, info)
            noise = torch.randn_like(next_action) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            next_action = (next_action + noise).clamp(0, 1)

            blending_sum = next_action[:, :self.num_algorithms].sum(dim=1, keepdim=True)
            next_action[:, :self.num_algorithms] /= (blending_sum + 1e-10)

            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + (1 - done) * self.gamma * target_q

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        self.critic_scheduler.step()
        self.critic_loss_history.append(critic_loss.item())

        # ===== Actor Update =====
        actor_loss_value = 0
        if self.total_steps % self.policy_delay == 0:

            # ===== PHASE 1: Expert Specialization (0-40K) =====
            if self.total_steps < 40000:
                # T=1.0: decisive enough to train router, soft enough for exploration
                action_pred, info = self.actor(state, temperature=1.0)
                regime_routing = info['regime_routing']
                actor_loss = -self.critic.Q1(state, action_pred).mean()

                supervision_weight = 2.0
                routing_loss     = self._compute_routing_supervision(state, regime_routing)
                consistency_loss = self._compute_expert_consistency_loss(state)
                expert_loss      = self._compute_expert_supervision(state)
                divergence_loss  = self._compute_expert_divergence_loss(state)

                total_actor_loss = actor_loss + supervision_weight * (
                    3.0 * routing_loss +   # Strong router signal (was 1x, now 3x)
                    2.5 * expert_loss +
                    1.5 * consistency_loss +
                    0.5 * divergence_loss
                )
                phase_name = "PHASE 1: Expert Specialization"

            # ===== PHASE 2: Routing Refinement (40K-80K) =====
            elif self.total_steps < 80000:
                action_pred, info = self.actor(state, temperature=0.5)
                regime_routing = info['regime_routing']
                actor_loss = -self.critic.Q1(state, action_pred).mean()

                supervision_weight = 1.0
                routing_loss     = self._compute_routing_supervision(state, regime_routing)
                consistency_loss = self._compute_expert_consistency_loss(state)
                expert_loss      = self._compute_expert_supervision(state)

                total_actor_loss = actor_loss + supervision_weight * (
                    2.0 * routing_loss +
                    1.5 * expert_loss +
                    1.0 * consistency_loss
                )
                phase_name = "PHASE 2: Routing Refinement"

            else:
                # Anneal temperature 0.3 → 0.1 (never below 0.1 — keeps gradient flowing)
                progress = min((self.total_steps - 80000) / 40000, 1.0)
                temperature = 0.3 - 0.20 * progress  # 0.3 → 0.10, not 0.05

                action_pred, info = self.actor(state, temperature=temperature)
                actor_loss = -self.critic.Q1(state, action_pred).mean()

                supervision_weight = 0.2
                routing_loss = self._compute_routing_supervision(state, info['regime_routing'])

                total_actor_loss = actor_loss + supervision_weight * routing_loss
                phase_name = f"PHASE 3: RL Fine-tuning (T={temperature:.2f})"
            

            # Optimize
            self.actor_optimizer.zero_grad()
            total_actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            self.actor_scheduler.step()

            actor_loss_value = actor_loss.item()
            self.actor_loss_history.append(actor_loss_value)

            # Soft update targets
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)

            if self.total_steps % 1000 == 0:
                print(f"[Step {self.total_steps}] {phase_name}")

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss_value
        }
    
    def _compute_routing_supervision(self, state, regime_routing):
        """
        Supervise SNR router to choose correct regime.
        FIX: target (label) built in no_grad, but KL loss is OUTSIDE
        so gradients actually reach the router weights.
        Also adds collapse penalty to prevent all-MED degeneration.
        """
        with torch.no_grad():
            snr_normalized = state[:, 8:9]
            snr_db = snr_normalized * 15.0 + 5.0
            target_routing = torch.zeros_like(regime_routing)
            low_mask  = (snr_db < 10).squeeze()
            med_mask  = ((snr_db >= 10) & (snr_db < 15)).squeeze()
            high_mask = (snr_db >= 15).squeeze()
            target_routing[low_mask,  0] = 1.0
            target_routing[med_mask,  1] = 1.0
            target_routing[high_mask, 2] = 1.0

        # ===== OUTSIDE no_grad: gradient flows to router =====
        routing_loss = F.kl_div(
            torch.log(regime_routing + 1e-10),
            target_routing,
            reduction='batchmean'
        )
        # Collapse penalty: if entropy < 0.5 nats, push router to diversify
        router_entropy = -(regime_routing * torch.log(regime_routing + 1e-10)).sum(dim=-1).mean()
        collapse_penalty = F.relu(0.5 - router_entropy)

        return routing_loss + 0.3 * collapse_penalty
    
    
    
    def _compute_expert_consistency_loss(self, state):
        """
        Ensure high SNR expert ALWAYS prefers ZF over MMSE
        and low SNR expert ALWAYS prefers MMSE over ZF
        """
        # Only SNR computation in no_grad (for reference data)
        with torch.no_grad():
            snr_normalized = state[:, 8:9]
            snr_db = snr_normalized * 15.0 + 5.0

        # Network forward passes OUTSIDE no_grad to maintain gradients
        contexts = self.actor.context_encoder(state)
        all_contexts = torch.cat([
            contexts['snr'], contexts['structure'],
            contexts['user'], contexts['quality']
        ], dim=1)
        fused_context = self.actor.context_fusion(all_contexts)
        attended_context, _ = self.actor.context_attention(fused_context)
        channel_features = torch.cat([state[:, 0:8], state[:, 9:17]], dim=1)
        expert_input = torch.cat([attended_context, channel_features], dim=1)

        # Get expert outputs
        expert_low_logits = self.actor.low_snr_expert(expert_input)
        expert_high_logits = self.actor.high_snr_expert(expert_input)

        expert_low = F.softmax(expert_low_logits, dim=-1)
        expert_high = F.softmax(expert_high_logits, dim=-1)

        # Consistency constraints
        low_zf   = expert_low[:, 0]
        low_mmse = expert_low[:, 1]
        high_zf   = expert_high[:, 0]
        high_mmse = expert_high[:, 1]

        # Low expert: MMSE > ZF (with margin 0.2)
        low_consistency  = F.relu(low_zf  - low_mmse  + 0.2)
        # High expert: ZF > MMSE (with margin 0.2)
        high_consistency = F.relu(high_mmse - high_zf + 0.2)

        # Ratio penalties — clamp denominator to avoid NaN
        low_ratio_penalty  = F.relu(2.5 - (low_mmse  / (low_zf.clamp(min=1e-3))))
        high_ratio_penalty = F.relu(2.5 - (high_zf   / (high_mmse.clamp(min=1e-3))))
        
        consistency_loss = (
            low_consistency.mean() + 
            high_consistency.mean() +
            0.5 * low_ratio_penalty.mean() +
            0.5 * high_ratio_penalty.mean()
        )

        return consistency_loss

    
    def _compute_expert_divergence_loss(self, state):
        """
        Force experts to learn DIFFERENT distributions
        Prevents both experts from converging to MMSE
        """
        contexts = self.actor.context_encoder(state)
        all_contexts = torch.cat([
            contexts['snr'], contexts['structure'],
            contexts['user'], contexts['quality']
        ], dim=1)
        fused_context = self.actor.context_fusion(all_contexts)
        attended_context, _ = self.actor.context_attention(fused_context)
        channel_features = torch.cat([state[:, 0:8], state[:, 9:17]], dim=1)
        expert_input = torch.cat([attended_context, channel_features], dim=1)

        # Get expert outputs (with gradients)
        expert_low_logits = self.actor.low_snr_expert(expert_input)
        expert_high_logits = self.actor.high_snr_expert(expert_input)

        expert_low = F.softmax(expert_low_logits, dim=-1)
        expert_high = F.softmax(expert_high_logits, dim=-1)

        # Calculate Jensen-Shannon divergence (symmetric KL)
        # Want this to be HIGH (experts different)
        m = 0.5 * (expert_low + expert_high)

        kl_low_m = F.kl_div(torch.log(m + 1e-10), expert_low, reduction='batchmean')
        kl_high_m = F.kl_div(torch.log(m + 1e-10), expert_high, reduction='batchmean')
        js_divergence = 0.5 * (kl_low_m + kl_high_m)

        # Penalize if JS divergence < 0.3 (experts too similar)
        divergence_loss = F.relu(0.3 - js_divergence)

        return divergence_loss
    
    
    

    def _compute_attention_supervision(self, state):
        """
        Supervise attention mechanism to focus on SNR primarily
        Theory: SNR is the most important factor for ZF/MMSE selection
        """
        with torch.no_grad():
            snr_normalized = state[:, 8:9]
            snr_db = snr_normalized * 15.0 + 5.0

            # Target attention distribution based on SNR regime
            target_attention = torch.zeros(state.shape[0], 4, device=state.device)

            # Low SNR: Focus 60% on SNR, 20% structure, 10% user, 10% quality
            low_mask = (snr_db < 10).squeeze()
            target_attention[low_mask] = torch.tensor([0.6, 0.2, 0.1, 0.1], device=state.device)

            # Medium SNR: Focus 50% SNR, 30% structure, 10% user, 10% quality
            med_mask = ((snr_db >= 10) & (snr_db < 15)).squeeze()
            target_attention[med_mask] = torch.tensor([0.5, 0.3, 0.1, 0.1], device=state.device)

            # High SNR: Focus 70% SNR, 15% structure, 10% user, 5% quality
            high_mask = (snr_db >= 15).squeeze()
            target_attention[high_mask] = torch.tensor([0.7, 0.15, 0.1, 0.05], device=state.device)

        # Get current attention weights
        contexts = self.actor.context_encoder(state)
        all_contexts = torch.cat([
            contexts['snr'], contexts['structure'],
            contexts['user'], contexts['quality']
        ], dim=1)
        fused_context = self.actor.context_fusion(all_contexts)
        _, attention_weights = self.actor.context_attention(fused_context)

        # Average attention across heads
        mean_attention = attention_weights.mean(dim=1)  # (batch, num_heads)

        # Normalize to get distribution over 4 contexts
        # Assuming 4 heads map to 4 contexts
        context_attention = F.softmax(mean_attention, dim=-1)

        # MSE loss between current and target attention
        attention_loss = F.mse_loss(context_attention, target_attention)

        return attention_loss


    def _compute_expert_supervision(self, state):
        """
        Supervise ALL THREE experts with theoretical targets.
        V5 FIX: Strengthen HIGH expert specialization to prevent MED interference.
        
        Problem: HIGH expert was at 55% ZF (target 75%) - MED expert (45/45) pulling it to center
        Solution: Increase target to 0.80 ZF, add consistency penalty, weight HIGH loss 1.5x
        """
        with torch.no_grad():
            snr_normalized = state[:, 8:9]
            snr_db = snr_normalized * 15.0 + 5.0
            low_mask  = (snr_db < 10).squeeze()
            med_mask  = ((snr_db >= 10) & (snr_db < 15)).squeeze()
            high_mask = (snr_db >= 15).squeeze()

            # Theoretical targets: [ZF, MMSE, MRT]
            # V5 CHANGE: Increase HIGH expert ZF target from 0.75 → 0.80
            # This pushes harder for ZF specialization in high SNR regime
            target_low  = torch.tensor([0.15, 0.75, 0.10], device=state.device).unsqueeze(0).expand(state.shape[0], -1)
            target_med  = torch.tensor([0.45, 0.45, 0.10], device=state.device).unsqueeze(0).expand(state.shape[0], -1)
            target_high = torch.tensor([0.80, 0.10, 0.10], device=state.device).unsqueeze(0).expand(state.shape[0], -1)  # Was [0.75, 0.15, 0.10]

        # OUTSIDE no_grad — gradients must flow to all three experts
        contexts = self.actor.context_encoder(state)
        all_contexts = torch.cat([contexts['snr'], contexts['structure'],
                                   contexts['user'], contexts['quality']], dim=1)
        fused_context = self.actor.context_fusion(all_contexts)
        attended_context, _ = self.actor.context_attention(fused_context)
        channel_features = torch.cat([state[:, 0:8], state[:, 9:17]], dim=1)
        expert_input = torch.cat([attended_context, channel_features], dim=1)

        expert_low_pred  = F.softmax(self.actor.low_snr_expert(expert_input),  dim=-1)
        expert_med_pred  = F.softmax(self.actor.med_snr_expert(expert_input),  dim=-1)
        expert_high_pred = F.softmax(self.actor.high_snr_expert(expert_input), dim=-1)

        zero = torch.tensor(0.0, device=state.device)
        loss_low  = F.mse_loss(expert_low_pred[low_mask],   target_low[low_mask])   if low_mask.any()  else zero
        loss_med  = F.mse_loss(expert_med_pred[med_mask],   target_med[med_mask])   if med_mask.any()  else zero
        loss_high = F.mse_loss(expert_high_pred[high_mask], target_high[high_mask]) if high_mask.any() else zero

        # V5 FIX: Add stronger consistency penalty for HIGH expert
        # Penalizes HIGH expert when MMSE weight gets too high (should stay below 0.15)
        if high_mask.any():
            mmse_consistency_penalty = torch.clamp(expert_high_pred[high_mask, 1] - 0.15, min=0.0).mean()
            # Scale: if MMSE is at 0.44 instead of 0.10, penalty ≈ 0.34
            mmse_consistency_penalty = mmse_consistency_penalty * 2.0  # Amplify the penalty
        else:
            mmse_consistency_penalty = zero

        # V5 CHANGE: Weight HIGH expert loss 1.5x to reduce MED interference
        # MED expert (45/45) was pulling HIGH expert toward center through attended_context
        # Heavier weight on HIGH makes it more resistant to this influence
        weighted_loss = loss_low + loss_med + 1.5 * loss_high + 0.5 * mmse_consistency_penalty

        return weighted_loss
    
    
    

   
    def _soft_update(self, source: nn.Module, target: nn.Module):
        """Soft update target network"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    def save(self, filepath: str):
        """Save agent"""
        torch.save({
    'actor': self.actor.state_dict(),
    'critic': self.critic.state_dict(),
    'actor_optimizer': self.actor_optimizer.state_dict(),
    'critic_optimizer': self.critic_optimizer.state_dict(),
    'total_steps': self.total_steps,
    'config': {
        'gamma': self.gamma,
        'tau': self.tau,
        'policy_noise': self.policy_noise,
        'noise_clip': self.noise_clip,
        'policy_delay': self.policy_delay
    }
}, filepath)
        
        
        
    def get_attention_analysis(self, state: np.ndarray):
        """Analyze what the model is paying attention to"""
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)

        with torch.no_grad():
            attention_weights = self.actor.get_attention_weights(state_tensor)
            explanation = self.actor.explain_decision(state_tensor)

        return {
            'attention_weights': attention_weights,
            'explanation': explanation
        }

    def analyze_decision_making(self, replay_buffer, num_samples=100):
        """
        Analyze model's decision-making patterns
        Returns statistics on what factors drive decisions
        """
        if replay_buffer.size < num_samples:
            num_samples = replay_buffer.size

        indices = np.random.choice(replay_buffer.size, num_samples, replace=False)
        states = torch.FloatTensor(replay_buffer.states[indices]).to(self.device)

        attention_focus = {
            'SNR': [],
            'Structure': [],
            'User': [],
            'Quality': []
        }

        regime_counts = {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0}

        with torch.no_grad():
            for i in range(num_samples):
                state = states[i:i+1]
                explanation = self.actor.explain_decision(state)

                # Collect attention statistics
                importance = explanation['context_importance']
                attention_focus['SNR'].append(importance['SNR_focus'])
                attention_focus['Structure'].append(importance['Structure_focus'])
                attention_focus['User'].append(importance['User_focus'])
                attention_focus['Quality'].append(importance['Quality_focus'])

                # Count regime usage
                regime_counts[explanation['selected_regime'].split()[0]] += 1

        return {
            'attention_statistics': {
                k: {'mean': np.mean(v), 'std': np.std(v)} 
                for k, v in attention_focus.items()
            },
            'regime_distribution': regime_counts,
            'primary_factors': {
                k: np.mean(v) for k, v in attention_focus.items()
            }
        }    

    
    def load(self, filepath: str):
        """Load agent"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.total_steps = checkpoint['total_steps']


def test_ensemble_agent():
    """Test ensemble TD3 agent"""
    print("\nTesting Ensemble TD3 Agent")
    print("=" * 50)
    
    state_dim = 17  # Enhanced state
    action_dim = 7 
    
    print("1. Initializing Ensemble Agent...")
    agent = EnsembleTD3Agent(
        state_dim=state_dim,
        action_dim=action_dim,
        num_algorithms=3,   # match META_ENV

        device='cpu'
    )
    
    print("\n2. Testing action selection...")
    test_state = np.random.randn(state_dim)
    action = agent.select_action(test_state, noise=0.1)
    print(f"   Action shape: {action.shape}")
    print(f"   Blending weights: {action[:5]}")
    print(f"   Blending sum: {np.sum(action[:5]):.3f} (should be ~1.0)")
    print(f"   Power allocation: {action[5:]}")
    
    print("\n3. Testing replay buffer...")
    replay_buffer = ReplayBuffer(state_dim, action_dim, max_size=1000)
    
    for i in range(100):
        state = np.random.randn(state_dim)
        action = np.random.rand(action_dim)
        reward = np.random.randn()
        next_state = np.random.randn(state_dim)
        done = 0
        replay_buffer.add(state, action, reward, next_state, done)
    
    print(f"   Buffer size: {replay_buffer.size}")
    
    print("\n4. Testing training step...")
    losses = agent.train(replay_buffer, batch_size=32)
    print(f"   Critic loss: {losses['critic_loss']:.4f}")
    print(f"   Actor loss: {losses['actor_loss']:.4f}")
    
    print("\n5. Testing save/load...")
    os.makedirs('drl_mimo_project/data/models', exist_ok=True)
    agent.save('drl_mimo_project/data/models/test_ensemble_agent.pth')
    agent.load('drl_mimo_project/data/models/test_ensemble_agent.pth')
    
    print("\nEnsemble TD3 Agent test complete!")
    return agent


if __name__ == "__main__":
    agent = test_ensemble_agent()