"""
INTELLIGENT CONTEXT-AWARE MULTIPLICATIVE ACTOR
==============================================
Next-generation architecture with multi-modal context understanding.

Key Innovations:
1. Attention mechanism to weigh importance of different context factors
2. Dynamic expert gating based on FULL channel state (not just SNR)
3. Fairness-aware power allocation
4. Explainable decision-making via attention weights

Author: Slimani Walid - Revolutionary DRL-MIMO Project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiHeadContextAttention(nn.Module):
    """
    Multi-head attention to learn which context factors matter most
    for current channel conditions
    """
    def __init__(self, feature_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.output = nn.Linear(feature_dim, feature_dim)
        
    def forward(self, x):
        batch_size = x.shape[0]
        
        Q = self.query(x).view(batch_size, self.num_heads, self.head_dim)
        K = self.key(x).view(batch_size, self.num_heads, self.head_dim)
        V = self.value(x).view(batch_size, self.num_heads, self.head_dim)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attention = F.softmax(scores, dim=-1)
        
        # Weighted values
        attended = torch.matmul(attention, V)
        attended = attended.view(batch_size, -1)
        
        output = self.output(attended)
        
        return output, attention


class ContextEncoder(nn.Module):
    """
    Encode different context types separately before fusion
    """
    def __init__(self):
        super().__init__()
        
        # SNR Context Encoder
        self.snr_encoder = nn.Sequential(
            nn.Linear(12, 64),  # SNR + regime + SINR estimates
            nn.ReLU(),
            nn.LayerNorm(64)
        )
        
        # Channel Structure Encoder (rank, condition, interference)
        self.channel_structure_encoder = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.LayerNorm(32)
        )
        
        # User State Encoder (rates, user SNRs, fairness)
        self.user_state_encoder = nn.Sequential(
            nn.Linear(9, 64),  # 4 rates + 4 user_snrs + 1 activity
            nn.ReLU(),
            nn.LayerNorm(64)
        )
        
        # Channel Quality Encoder (gains)
        self.channel_quality_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.LayerNorm(32)
        )
        
    def forward(self, state):
        # Extract different contexts
        snr_context = torch.cat([
            state[:, 8:9],    # snr_normalized
            state[:, 17:28]   # snr_regime + sinr_estimates
        ], dim=1)
        
        channel_structure = torch.cat([
            state[:, 9:10],   # interference
            state[:, 10:11],  # condition_number
            state[:, 11:12]   # spatial_rank
        ], dim=1)
        
        user_state = torch.cat([
            state[:, 4:8],    # previous_rates
            state[:, 13:17],  # user_snrs
            state[:, 12:13]   # activity_level
        ], dim=1)
        
        channel_quality = state[:, 0:4]  # channel_gains
        
        # Encode each context
        snr_embed = self.snr_encoder(snr_context)
        structure_embed = self.channel_structure_encoder(channel_structure)
        user_embed = self.user_state_encoder(user_state)
        quality_embed = self.channel_quality_encoder(channel_quality)
        
        return {
            'snr': snr_embed,
            'structure': structure_embed,
            'user': user_embed,
            'quality': quality_embed
        }


class IntelligentContextAwareActor(nn.Module):
    """
    Intelligent Actor with Context Attention
    
    Architecture:
    1. Multi-modal context encoding (SNR, structure, users, quality)
    2. Attention-based context fusion (learns what's important)
    3. Context-aware expert routing (not just SNR!)
    4. Dynamic expert networks
    5. Fairness-aware power allocation
    """
    
    def __init__(self, state_dim: int, num_algorithms: int = 3, 
                 num_users: int = 4):
        super().__init__()
        
        self.num_algorithms = num_algorithms
        self.num_users = num_users
        
        # ===== LEVEL 1: Multi-Modal Context Encoding =====
        self.context_encoder = ContextEncoder()
        
        # ===== LEVEL 2: Context Attention (learns importance) =====
        total_context_dim = 64 + 32 + 64 + 32  # 192
        self.context_fusion = nn.Sequential(
            nn.Linear(total_context_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )
        
        self.context_attention = MultiHeadContextAttention(128, num_heads=4)
        
        # ===== LEVEL 3: Intelligent Router =====
        # Routes based on FULL context, not just SNR
        self.intelligent_router = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),  # LOW, MED, HIGH
            nn.Softmax(dim=-1)
        )
        
        # ===== LEVEL 4: Context-Aware Experts =====
        # Experts now receive BOTH routing signal AND channel features
        
        # Low SNR Expert - focuses on noise robustness
        self.low_snr_expert = nn.Sequential(
            nn.Linear(128 + 16, 128),  # Context + channel features
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_algorithms)
        )
        
        # Medium SNR Expert - balanced
        self.med_snr_expert = nn.Sequential(
            nn.Linear(128 + 16, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_algorithms)
        )
        
        # High SNR Expert - focuses on interference management
        self.high_snr_expert = nn.Sequential(
            nn.Linear(128 + 16, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_algorithms)
        )
        
        # ===== LEVEL 5: Fairness-Aware Power Allocation =====
        self.power_head = nn.Sequential(
            nn.Linear(128 + num_algorithms + 4, 64),  # Context + blending + user_rates
            nn.ReLU(),
            nn.Linear(64, num_users),
            nn.Sigmoid()
        )
        
        # Theoretical initialization
        self._initialize_with_theory()
    
    def _initialize_with_theory(self):
        """Initialize experts with theoretical knowledge"""
        with torch.no_grad():
            # Low SNR: prefer MMSE (noise robust)
            self.low_snr_expert[-1].bias.copy_(
                torch.tensor([0.15, 0.75, 0.10])  # ZF, MMSE, MRT
            )
            # High SNR: prefer ZF (interference nulling)
            self.high_snr_expert[-1].bias.copy_(
                torch.tensor([0.75, 0.15, 0.10])
            )
            # Medium: balanced
            self.med_snr_expert[-1].bias.copy_(
                torch.tensor([0.50, 0.40, 0.10])
            )
    
    def forward(self, state, temperature=1.0):
        """
        Intelligent forward pass with explainable attention
        """
        batch_size = state.shape[0]
        
        # ===== LEVEL 1: Encode Multiple Contexts =====
        contexts = self.context_encoder(state)
        
        # Concatenate all contexts
        all_contexts = torch.cat([
            contexts['snr'],
            contexts['structure'],
            contexts['user'],
            contexts['quality']
        ], dim=1)
        
        # ===== LEVEL 2: Context Fusion with Attention =====
        fused_context = self.context_fusion(all_contexts)
        attended_context, attention_weights = self.context_attention(fused_context)
        
        # ===== LEVEL 3: Intelligent Routing =====
        regime_probs = self.intelligent_router(attended_context)
        
        # Gumbel-Softmax for differentiable routing
        if self.training and temperature > 0:
            gumbel_noise = -torch.log(-torch.log(
                torch.rand_like(regime_probs) + 1e-20
            ) + 1e-20)
            regime_logits = torch.log(regime_probs + 1e-20) + gumbel_noise
            regime_routing = F.softmax(regime_logits / temperature, dim=-1)
        else:
            regime_routing = regime_probs
        
        # NOTE: index 8 (snr_normalized) is intentionally excluded here —
        # it is already encoded via ContextEncoder into attended_context.
        # Including it again would double-count SNR.
        channel_features = torch.cat([
            state[:, 0:8],    # channel_gains (0:4) + prev_rates (4:8)
            state[:, 9:17]    # interference(9), condition(10), rank(11),
                              # activity(12), user_snrs(13:17)
        ], dim=1)  # 16D total — matches expert Linear(128+16, 128)
        
        # Experts receive BOTH context AND channel features
        expert_input = torch.cat([attended_context, channel_features], dim=1)
        
        expert_low = self.low_snr_expert(expert_input)
        expert_med = self.med_snr_expert(expert_input)
        expert_high = self.high_snr_expert(expert_input)
        
        # Combine via routing
        blending_logits = (
            regime_routing[:, 0:1] * expert_low +
            regime_routing[:, 1:2] * expert_med +
            regime_routing[:, 2:3] * expert_high
        )
        
        blending_weights = F.softmax(blending_logits, dim=-1)
        
        # ===== LEVEL 5: Fairness-Aware Power Allocation =====
        power_input = torch.cat([
            attended_context,
            blending_weights,
            state[:, 4:8]  # previous rates for fairness
        ], dim=1)
        
        power_allocation = self.power_head(power_input)
        
        # Combine outputs
        action = torch.cat([blending_weights, power_allocation], dim=-1)
        
        return action, {
            'regime_routing': regime_routing,
            'attention_weights': attention_weights,
            'contexts': contexts
        }
    
    def get_regime_routing(self, state):
        """Get routing probabilities"""
        with torch.no_grad():
            _, info = self.forward(state, temperature=0.0)
        return info['regime_routing'].cpu().numpy()
    
    def get_attention_weights(self, state):
        """Get context attention weights (for explainability)"""
        with torch.no_grad():
            _, info = self.forward(state, temperature=0.0)
        return info['attention_weights'].cpu().numpy()
    
    def get_expert_predictions(self, state):
        """Get expert outputs"""
        with torch.no_grad():
            contexts = self.context_encoder(state)
            all_contexts = torch.cat([
                contexts['snr'], contexts['structure'],
                contexts['user'], contexts['quality']
            ], dim=1)
            
            fused_context = self.context_fusion(all_contexts)
            attended_context, _ = self.context_attention(fused_context)
            
            channel_features = torch.cat([
                state[:, 0:8], state[:, 9:17]
            ], dim=1)
            
            expert_input = torch.cat([attended_context, channel_features], dim=1)
            
            expert_low = F.softmax(self.low_snr_expert(expert_input), dim=-1)
            expert_med = F.softmax(self.med_snr_expert(expert_input), dim=-1)
            expert_high = F.softmax(self.high_snr_expert(expert_input), dim=-1)
        
        return {
            'expert_low': expert_low.cpu().numpy(),
            'expert_med': expert_med.cpu().numpy(),
            'expert_high': expert_high.cpu().numpy(),
            'gate_low': np.ones_like(expert_low.cpu().numpy()),
            'gate_med': np.ones_like(expert_med.cpu().numpy()),
            'gate_high': np.ones_like(expert_high.cpu().numpy())
        }
    
    def explain_decision(self, state):
        with torch.no_grad():
            contexts = self.context_encoder(state)
            
            # Use L2 norm of each context embedding as its "importance"
            snr_importance = contexts['snr'].norm(dim=-1).mean().item()
            structure_importance = contexts['structure'].norm(dim=-1).mean().item()
            user_importance = contexts['user'].norm(dim=-1).mean().item()
            quality_importance = contexts['quality'].norm(dim=-1).mean().item()
            
            total = snr_importance + structure_importance + user_importance + quality_importance + 1e-10
            
            _, info = self.forward(state, temperature=0.0)
            routing = info['regime_routing'][0].cpu().numpy()
            regime = ['LOW SNR', 'MEDIUM SNR', 'HIGH SNR'][routing.argmax()]
            
            context_importance = {
                'SNR_focus': snr_importance / total,
                'Structure_focus': structure_importance / total,
                'User_focus': user_importance / total,
                'Quality_focus': quality_importance / total,
            }
            
            return {
                'selected_regime': regime,
                'regime_confidence': float(routing.max()),
                'context_importance': context_importance,
                'primary_factor': max(context_importance, key=context_importance.get)
            }
    
    # Compatibility methods
    def get_snr_gate_values(self, state):
        """Compatibility - returns expert-weighted output"""
        with torch.no_grad():
            action, _ = self.forward(state, temperature=0.0)
        return action[:, :self.num_algorithms].cpu().numpy()
    
    def get_snr_gate_values_training(self, state):
        """Compatibility with gradients"""
        action, _ = self.forward(state, temperature=0.0)
        return action[:, :self.num_algorithms]