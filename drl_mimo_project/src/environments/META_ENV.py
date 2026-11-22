"""
FIXED ENSEMBLE MIMO ENVIRONMENT - FULL MIMO CHANNELS
====================================================
Uses complete (num_rx, num_tx) channels per user to enable spatial diversity.
Different algorithms now excel in different channel conditions.

Key Changes:
1. No SVD reduction - work with full MIMO channels
2. Proper multi-stream beamforming for ZF, MMSE, MRT
3. Dynamic SNR variation to create learning opportunities
4. Enhanced state representation with spatial rank information
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Any, Optional
from scipy import linalg
import sys
import os

sys.path.append('drl_mimo_project/src')
from drl_mimo_project.src.channel_models.channel_V3 import (
    RevolutionaryMIMOChannel, MIMOSystemConfig
)


class EnsembleMIMOEnv(gym.Env):
    """
    Fixed Ensemble MIMO Environment with Full Spatial Channels
    
    State: 13D enhanced state with spatial characteristics
    Action: [blending_weights (3D: ZF,MMSE,MRT), power_allocation (4D)] = 7D
    Reward: Sum-rate with fairness and diversity bonuses
    """
    
    metadata = {'render_modes': ['human'], 'render_fps': 4}
    
    def __init__(self, config: Optional[MIMOSystemConfig] = None):
        super().__init__()
        
        self.config = config if config else MIMOSystemConfig(
            num_tx_antennas=16,
            num_rx_antennas=2,
            num_users=4,
            carrier_frequency=3.5e9,
            cell_radius=200.0
        )
        
        self.channel_sim = RevolutionaryMIMOChannel(self.config)
        
        self.previous_blending = None
        self.previous_snr = None
        self.snr_history = []
        self.blending_history_detailed = []
        
        self.current_step = 0
        self.max_steps = 100
        self.total_power_constraint = 1.0
        
        self.adaptation_events = 0
        self.total_steps = 0
        # Dynamic SNR (key for creating learning opportunities)
        self.snr_db_min = 5.0
        self.snr_db_max = 20.0
        self.snr_db = 10.0
        
        self.num_users = self.config.num_users
        self.num_tx = self.config.num_tx_antennas
        self.num_rx = self.config.num_rx_antennas
        
        # Enhanced state: 13D
        # [4 channel_gains, 4 prev_rates, 1 snr, 1 interference, 
        #  1 condition_num, 1 spatial_rank, 1 user_activity]
        state_dim = 4 + 4 + 1 + 1 + 1 + 1 + 1 + 4 + 3 + 8  # = 28D

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )
        
        # Simplified action: 3 algorithms + 4 power = 7D
        action_dim = 3 + self.num_users
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(action_dim,),
            dtype=np.float32
        )
        
        self.previous_rates = np.zeros(self.num_users)
        self.algorithm_names = ['ZF', 'MMSE', 'MRT']
        
        self.blending_history = []
        
        print("Fixed Ensemble MIMO Environment Initialized")
        print(f"  State: {state_dim}D (enhanced with SNR regime & SINR estimates)")
        print(f"  Action: {action_dim}D (3 algorithms + 4 power)")
        print(f"  Algorithms: {', '.join(self.algorithm_names)}")
        print(f"  Full MIMO: Each user has ({self.num_rx}, {self.num_tx}) channel")
        print(f"  Dynamic SNR: {self.snr_db_min}-{self.snr_db_max} dB")
    
    
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        self.current_step = 0
        self.current_channel, self.channel_metrics = \
            self.channel_sim.generate_channel_realization(0)

        # Dynamic SNR
        self.snr_db = np.random.uniform(self.snr_db_min, self.snr_db_max)

        # FIXED NOISE POWER CALCULATION
        # Reference: Tse & Viswanath, "Fundamentals of Wireless Communication"
        # For normalized transmit power P_total = 1.0, noise power is:
        # σ² = P_total / SNR_linear
        # This gives consistent SNR regardless of path loss

        snr_linear = 10 ** (self.snr_db / 10)
        self.noise_power = self.total_power_constraint / snr_linear

        # Store for debugging
        self.noise_power_reference = self.noise_power

        self.previous_rates = np.zeros(self.num_users)
        self.blending_history = []

        observation = self._get_observation()
        info = {'step': self.current_step, 'snr_db': self.snr_db, 
                'noise_power': self.noise_power}

        return observation, info
    
    
    
    def step(self, action: np.ndarray):
        """
        Action: [blending_weights (3D), power_allocation (4D)] = 7D
        """
        
        blending_weights_raw = action[:3]
        power_allocation_raw = action[3:]
        
        blending_weights = self._softmax(blending_weights_raw)
        power_allocation = self._normalize_power(power_allocation_raw)
        
        self.blending_history.append(blending_weights.copy())
        
        # Compute all conventional beamformers (full MIMO)
        conventional_precoders = self._compute_all_conventional_beamformers()
        
        # Blend beamformers
        blended_precoder = self._blend_beamformers(
            conventional_precoders, blending_weights
        )
        
        # Apply power allocation
        final_precoder = self._apply_power_allocation(
            blended_precoder, power_allocation
        )
        
        # Evaluate performance
        performance = self._evaluate_beamforming(final_precoder)
        
        base_reward = performance['sum_rate']
        
        # Reward with diversity and fairness bonuses
        diversity_bonus = self._calculate_diversity_bonus(blending_weights)
        
        fairness_bonus = (performance['fairness'] - 0.5) * 2.0  
        
        adaptation_bonus = self._calculate_adaptation_bonus(
                blending_weights, self.snr_db
            )
        
        snr_matching_bonus = self._calculate_snr_matching_bonus(
            blending_weights, self.snr_db
        )
        
        
        # ===== AGGRESSIVE REWARD SHAPING =====
# Key change: Make SNR-matching bonus proportional to sum-rate

# Scale SNR-matching bonus to be significant
        # Light shaping - let architecture do the heavy lifting
        reward = (
            base_reward +
            0.15 * diversity_bonus +
            0.5 * fairness_bonus +
            1.5 * snr_matching_bonus +   # ADD THIS - was computed but discarded
            0.3 * adaptation_bonus        # ADD THIS
        )

# Now SNR-matching is ~13% of total reward!

        # Store for next step
        self.previous_blending = blending_weights.copy()
        self.previous_snr = self.snr_db
        self.snr_history.append(self.snr_db)
        self.blending_history_detailed.append(blending_weights.copy())
        
        # Update state
        self.current_step += 1
        self.previous_rates = performance['individual_rates']
        
        # Generate new channel with dynamic SNR
        self.current_channel, self.channel_metrics = \
            self.channel_sim.generate_channel_realization(self.current_step)
        
        self.snr_db = np.random.uniform(self.snr_db_min, self.snr_db_max)
        
        snr_linear = 10 ** (self.snr_db / 10)
        self.noise_power = self.total_power_constraint / snr_linear
        
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        observation = self._get_observation()
        info = {
            'step': self.current_step,
            'sum_rate': performance['sum_rate'],
            'individual_rates': performance['individual_rates'],
            'fairness': performance['fairness'],
            'blending_weights': blending_weights,
            'snr_db': self.snr_db,
            'dominant_algorithm': self.algorithm_names[np.argmax(blending_weights)]
        }
        
        return observation, reward, terminated, truncated, info
    
    
    
    def _get_observation(self):
        """Enhanced 28D state with SNR regime and SINR estimates"""
        
        # 1. Channel gains per user (Frobenius norm)
        channel_gains = np.array([
            np.linalg.norm(self.current_channel[i], 'fro')
            for i in range(self.num_users)
        ])
        channel_gains = channel_gains / (np.max(channel_gains) + 1e-10)
        
        # 2. Previous rates (normalized)
        normalized_rates = np.clip(self.previous_rates / 15.0, 0, 1)
        
        # 3. Current SNR (normalized)
        snr_normalized = np.array([
            (self.snr_db - self.snr_db_min) / (self.snr_db_max - self.snr_db_min)
        ])
        
        # 4. Interference level (channel correlation)
        interference_level = 0
        count = 0
        for i in range(self.num_users):
            for j in range(i+1, self.num_users):
                H_i = self.current_channel[i].flatten()
                H_j = self.current_channel[j].flatten()
                correlation = np.abs(np.dot(H_i.conj(), H_j)) / (
                    np.linalg.norm(H_i) * np.linalg.norm(H_j) + 1e-10
                )
                interference_level += correlation
                count += 1
        
        interference_level = interference_level / max(count, 1)
        interference_normalized = np.array([interference_level])
        
        # 5. Condition number (stacked channel)
        H_stacked = self.current_channel.reshape(
            self.num_users * self.num_rx, self.num_tx
        )
        condition_num = np.linalg.cond(H_stacked)
        condition_normalized = np.array([np.clip(np.log10(condition_num) / 3.0, 0, 1)])
        
        # 6. Spatial rank (effective spatial diversity)
        rank = np.linalg.matrix_rank(H_stacked, tol=1e-3)
        rank_normalized = np.array([rank / min(self.num_users * self.num_rx, self.num_tx)])
        
        # 7. User activity level
        activity_level = np.array([1.0])
        
        # 8. Per-user SNRs
        user_snrs = []
        for k in range(self.num_users):
            channel_power = np.linalg.norm(self.current_channel[k], 'fro') ** 2
            interference = sum([np.linalg.norm(self.current_channel[j], 'fro') ** 2 
                               for j in range(self.num_users) if j != k])
            
            effective_snr = channel_power / (interference + self.noise_power + 1e-10)
            user_snrs.append(np.log10(effective_snr + 1))
        
        user_snrs_normalized = np.array(user_snrs) / 3.0
        
        # ===== NEW FEATURES =====
        
        # 9. SNR Regime Indicators (3D) - EXPLICIT flags
        snr_low = 1.0 if self.snr_db < 10 else 0.0
        snr_medium = 1.0 if 10 <= self.snr_db < 15 else 0.0
        snr_high = 1.0 if self.snr_db >= 15 else 0.0
        snr_regime = np.array([snr_low, snr_medium, snr_high])
        
        # 10. Per-User Expected SINR for ZF vs MMSE (8D)
        per_user_sinr_estimates = []
        
        for k in range(self.num_users):
            channel_power = np.linalg.norm(self.current_channel[k], 'fro') ** 2
            interference = sum([np.linalg.norm(self.current_channel[j], 'fro') ** 2 
                               for j in range(self.num_users) if j != k])
            
            # Estimate SINR with pure ZF (no noise amplification consideration)
            sinr_zf_estimate = channel_power / (interference + 1e-10)
            
            # Estimate SINR with pure MMSE (with regularization)
            sinr_mmse_estimate = channel_power / (interference + self.noise_power)
            
            # Log scale and normalize
            per_user_sinr_estimates.append(np.log10(sinr_zf_estimate + 1) / 3.0)
            per_user_sinr_estimates.append(np.log10(sinr_mmse_estimate + 1) / 3.0)
        
        per_user_sinr_estimates = np.array(per_user_sinr_estimates)
        
        # Concatenate all features: 17 (old) + 3 (SNR regime) + 8 (SINR estimates) = 28D
        obs = np.concatenate([
            channel_gains,              # 4D
            normalized_rates,           # 4D
            snr_normalized,             # 1D
            interference_normalized,    # 1D
            condition_normalized,       # 1D
            rank_normalized,            # 1D
            activity_level,             # 1D
            user_snrs_normalized,       # 4D
            snr_regime,                 # 3D - NEW!
            per_user_sinr_estimates     # 8D - NEW!
        ]).astype(np.float32)
        
        return obs  # 28D total
    
    
    def _softmax(self, x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Softmax with temperature"""
        exp_x = np.exp((x - np.max(x)) / temperature)
        return exp_x / np.sum(exp_x)
    
    def _normalize_power(self, power_weights: np.ndarray) -> np.ndarray:
        """Normalize power allocation"""
        power_weights = np.abs(power_weights) + 1e-10
        return power_weights / np.sum(power_weights) * self.total_power_constraint
    
    def _compute_all_conventional_beamformers(self) -> Dict[str, np.ndarray]:
        """
        Compute conventional beamformers using FULL MIMO channels.
        
        Returns: Dict with (num_tx, num_users*num_rx) precoders
        Each precoder column corresponds to one spatial stream.
        """
        H = self.current_channel  # (num_users, num_rx, num_tx)
        
        # Stack all user channels: (num_users*num_rx, num_tx)
        H_stacked = H.reshape(self.num_users * self.num_rx, self.num_tx)
        
        precoders = {}
        
        # SNR for MMSE
        snr_linear = 10 ** (self.snr_db / 10)
        
        # ==========================================
        # 1. Zero-Forcing (ZF)
        # ==========================================
        try:
            # W_ZF = H^H (H H^H)^-1
            gram = H_stacked @ H_stacked.conj().T
            W_zf = H_stacked.conj().T @ linalg.inv(gram + 1e-6 * np.eye(gram.shape[0]))
            W_zf = self._normalize_precoder_columns(W_zf)
            precoders['ZF'] = W_zf
        except:
            # Fallback: pseudo-inverse
            W_zf = linalg.pinv(H_stacked).conj().T
            W_zf = self._normalize_precoder_columns(W_zf)
            precoders['ZF'] = W_zf
        
        # ==========================================
        # 2. MMSE
        # ==========================================
        try:
            # W_MMSE = H^H (H H^H + (1/SNR) I)^-1
            gram = H_stacked @ H_stacked.conj().T
            noise_term = (self.noise_power / self.total_power_constraint) * np.eye(gram.shape[0])
            W_mmse = H_stacked.conj().T @ linalg.inv(gram + noise_term)
            W_mmse = self._normalize_precoder_columns(W_mmse)
            precoders['MMSE'] = W_mmse
        except:
            precoders['MMSE'] = precoders['ZF']
        
        # ==========================================
        # 3. Maximum Ratio Transmission (MRT)
        # ==========================================
        # Simply conjugate transpose (matched filter)
        W_mrt = H_stacked.conj().T
        W_mrt = self._normalize_precoder_columns(W_mrt)
        precoders['MRT'] = W_mrt
        
        # Verify shapes
        expected_shape = (self.num_tx, self.num_users * self.num_rx)
        for name, W in precoders.items():
            if W.shape != expected_shape:
                print(f"WARNING: {name} shape {W.shape}, expected {expected_shape}")
                precoders[name] = precoders['MRT']
        
        return precoders
    
    def _normalize_precoder_columns(self, W: np.ndarray) -> np.ndarray:
        """Normalize each column to unit norm"""
        for k in range(W.shape[1]):
            norm = np.linalg.norm(W[:, k])
            if norm > 1e-10:
                W[:, k] = W[:, k] / norm
            else:
                # Random direction if zero
                W[:, k] = (np.random.randn(W.shape[0]) + 
                          1j * np.random.randn(W.shape[0])) / np.sqrt(W.shape[0])
        return W
    
    def _blend_beamformers(self, precoders: Dict[str, np.ndarray], 
                          weights: np.ndarray) -> np.ndarray:
        """Blend beamformers with learned weights"""
        W_blended = np.zeros_like(precoders['ZF'])
        
        for i, algo_name in enumerate(self.algorithm_names):
            W_blended += weights[i] * precoders[algo_name]
        
        return W_blended
    
    def _apply_power_allocation(self, W: np.ndarray,
                                power_allocation: np.ndarray) -> np.ndarray:
        """
        Apply power allocation to precoder.
        W is (num_tx, num_users*num_rx)
        Allocate power per user (distribute equally among user's streams)
        """
        W_powered = W.copy()
        
        for user_k in range(self.num_users):
            # User k has num_rx streams
            stream_indices = range(user_k * self.num_rx, (user_k + 1) * self.num_rx)
            
            # Allocate user's power equally among streams
            power_per_stream = np.sqrt(power_allocation[user_k] / self.num_rx)
            
            for stream_idx in stream_indices:
                W_powered[:, stream_idx] *= power_per_stream
        
        return W_powered
    
    def _evaluate_beamforming(self, W: np.ndarray):
        """
        Evaluate beamforming with full MIMO channels.
        W: (num_tx, num_users*num_rx) precoder
        """
        individual_rates = np.zeros(self.num_users)

        for user_k in range(self.num_users):
            H_k = self.current_channel[user_k]  # (num_rx, num_tx)

            # User k's streams
            stream_indices = range(user_k * self.num_rx, (user_k + 1) * self.num_rx)
            W_k = W[:, stream_indices]  # (num_tx, num_rx)

            # Received signal
            Y_k = H_k @ W_k  # (num_rx, num_rx)

            # FIXED: Sum signal power across streams
            signal_power = np.sum(np.abs(np.diag(Y_k)) ** 2)

            # FIXED: Sum interference power (not mean)
            interference_power = 0
            for user_j in range(self.num_users):
                if user_j != user_k:
                    stream_indices_j = range(user_j * self.num_rx, (user_j + 1) * self.num_rx)
                    W_j = W[:, stream_indices_j]

                    interference = H_k @ W_j
                    # Sum interference from all streams of user j
                    interference_power += np.sum(np.abs(interference) ** 2)

            # SINR per stream (average across spatial streams)
            sinr_linear = signal_power / (interference_power + self.noise_power * self.num_rx + 1e-10)

            # Rate: sum across spatial streams (each stream contributes log2(1+SINR/Nr))
            rate = self.num_rx * np.log2(1 + sinr_linear / self.num_rx)

            individual_rates[user_k] = max(rate, 0)

        sum_rate = np.sum(individual_rates)

        # Jain's fairness index
        if np.sum(individual_rates) > 1e-10:
            fairness = (np.sum(individual_rates) ** 2) / (
                self.num_users * np.sum(individual_rates ** 2 + 1e-10)
            )
        else:
            fairness = 1.0 / self.num_users

        return {
            'sum_rate': sum_rate,
            'individual_rates': individual_rates,
            'fairness': fairness
        }
    
    def _calculate_diversity_bonus(self, blending_weights: np.ndarray) -> float:
        """Encourage diverse algorithm usage"""
        entropy = -np.sum(blending_weights * np.log(blending_weights + 1e-10))
        max_entropy = np.log(len(blending_weights))
        return entropy / max_entropy
    
    
    
    def _calculate_adaptation_bonus(self, current_blending, current_snr):
        """
        Reward agent for adapting strategy when SNR changes significantly.

        Key Insight: If SNR changes a lot but blending doesn't change,
        agent is not adapting → penalize. If SNR changes and blending
        changes appropriately → reward.
        """
        if self.previous_blending is None or self.previous_snr is None:
            return 0.0

        # 1. Measure SNR change
        snr_change = abs(current_snr - self.previous_snr)

        # 2. Measure blending change (Euclidean distance)
        blending_change = np.linalg.norm(
            current_blending - self.previous_blending
        )

        # 3. Compute adaptation score
        # If SNR changed significantly (> 3 dB), we want blending to change
        if snr_change > 3.0:  # Significant SNR change
            # Reward proportional to how much blending changed
            # Target: ~0.3-0.5 change in blending for big SNR shift
            adaptation_score = np.clip(blending_change / 0.4, 0, 1.5)

            # Bonus for changing (max +2.0)
            bonus = adaptation_score * 2.0

            # Track adaptation events
            if blending_change > 0.15:
                self.adaptation_events += 1

        elif snr_change < 1.0:  # SNR stable
            # Penalize if blending changes a lot (wasteful adaptation)
            if blending_change > 0.2:
                bonus = -0.5 * blending_change
            else:
                bonus = 0.0  # Stable is good when SNR is stable

        else:  # Medium SNR change (1-3 dB)
            # Small bonus for small adaptation
            bonus = blending_change * 0.5

        return bonus
    
    
    
    def _calculate_snr_matching_bonus(self, blending_weights, current_snr):
        """
        AGGRESSIVE SNR-matching bonus with clear targets.

        Theory:
        - Low SNR (< 10):   Target MMSE 60-80%, ZF 20-40%
        - Medium (10-15):   Target balanced 40-50% each
        - High SNR (> 15):  Target ZF 60-80%, MMSE 20-40%
        """
        zf_weight = blending_weights[0]
        mmse_weight = blending_weights[1]
        mrt_weight = blending_weights[2]

        bonus = 0.0

        if current_snr < 10.0:  # LOW SNR - MMSE should dominate
            # Target: MMSE 60-80%, ZF 20-40%
            target_mmse = 0.70
            target_zf = 0.30

            # Reward proximity to targets
            mmse_bonus = 5.0 * (1.0 - abs(mmse_weight - target_mmse))
            zf_bonus = 3.0 * (1.0 - abs(zf_weight - target_zf))

            # Heavy penalty for wrong behavior (ZF > 50% at low SNR)
            if zf_weight > 0.5:
                wrong_penalty = -10.0 * (zf_weight - 0.5)
            else:
                wrong_penalty = 0

            bonus = mmse_bonus + zf_bonus + wrong_penalty

        elif current_snr > 15.0:  # HIGH SNR - ZF should dominate
            # Target: ZF 60-80%, MMSE 20-40%
            target_zf = 0.70
            target_mmse = 0.30

            # Reward proximity to targets
            zf_bonus = 5.0 * (1.0 - abs(zf_weight - target_zf))
            mmse_bonus = 3.0 * (1.0 - abs(mmse_weight - target_mmse))

            # Heavy penalty for wrong behavior (MMSE > 50% at high SNR)
            if mmse_weight > 0.5:
                wrong_penalty = -10.0 * (mmse_weight - 0.5)
            else:
                wrong_penalty = 0

            bonus = zf_bonus + mmse_bonus + wrong_penalty

        else:  # MEDIUM SNR (10-15) - Balanced blend
            # Target: 40-50% each
            balance_score = 1.0 - abs(zf_weight - mmse_weight)
            bonus = balance_score * 3.0

            # Bonus if both in 40-60% range
            if 0.4 <= zf_weight <= 0.6 and 0.4 <= mmse_weight <= 0.6:
                bonus += 2.0

        return bonus
    
    
    
    
    def get_adaptation_statistics(self):
        """Get detailed adaptation statistics"""
        if len(self.snr_history) < 2:
            return {}

        snr_changes = np.diff(self.snr_history)

        if len(self.blending_history_detailed) >= 2:
            blending_changes = [
                np.linalg.norm(
                    np.array(self.blending_history_detailed[i+1]) - 
                    np.array(self.blending_history_detailed[i])
                )
                for i in range(len(self.blending_history_detailed) - 1)
            ]
        else:
            blending_changes = []

        return {
            'adaptation_events': self.adaptation_events,
            'total_steps': len(self.snr_history),
            'adaptation_rate': self.adaptation_events / max(len(self.snr_history), 1),
            'avg_snr_change': float(np.mean(np.abs(snr_changes))),
            'avg_blending_change': float(np.mean(blending_changes)) if blending_changes else 0,
        }
    
    
    
    
    def get_algorithm_statistics(self) -> Dict:
        """Get algorithm usage statistics"""
        if not self.blending_history:
            return {}
        
        blending_array = np.array(self.blending_history)
        avg_blending = np.mean(blending_array, axis=0)
        
        return {
            'average_blending': {
                name: avg_blending[i] 
                for i, name in enumerate(self.algorithm_names)
            },
            'dominant_algorithm': self.algorithm_names[np.argmax(avg_blending)],
            'blending_diversity': np.std(blending_array, axis=0).tolist()
        }
    
    def render(self):
        pass
    
    def close(self):
        pass


def test_fixed_environment():
    """Test fixed environment"""
    print("\nTesting Fixed Ensemble MIMO Environment")
    print("=" * 60)
    
    env = EnsembleMIMOEnv()
    
    print("\n1. Testing reset...")
    obs, info = env.reset()
    print(f"   Observation shape: {obs.shape}")
    print(f"   SNR: {info['snr_db']:.1f} dB")
    print(f"   State values: {obs}")
    
    print("\n2. Testing steps with dynamic SNR...")
    sum_rates = []
    snr_values = []
    
    for step in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        sum_rates.append(info['sum_rate'])
        snr_values.append(info['snr_db'])
        
        if step < 5:
            print(f"   Step {step}: SNR={info['snr_db']:.1f}dB, "
                  f"Rate={info['sum_rate']:.2f}, "
                  f"Dominant={info['dominant_algorithm']}")
    
    print(f"\n3. Performance summary:")
    print(f"   Mean rate: {np.mean(sum_rates):.2f} bits/s/Hz")
    print(f"   Max rate: {np.max(sum_rates):.2f} bits/s/Hz")
    print(f"   SNR range: {np.min(snr_values):.1f}-{np.max(snr_values):.1f} dB")
    
    print("\nFixed environment test complete!")
    env.close()


if __name__ == "__main__":
    test_fixed_environment()