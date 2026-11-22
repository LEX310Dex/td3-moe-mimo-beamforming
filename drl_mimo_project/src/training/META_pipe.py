"""
ENSEMBLE MIMO TRAINING PIPELINE
================================
Complete training system for meta-learning ensemble agent.
Includes curriculum learning, algorithm usage tracking, and
comprehensive evaluation against all baselines.

Author: Slimani Walid - Computer Systems & Telecommunications Engineering
Revolutionary DRL-MIMO Project - Graduation Thesis
"""

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import json
import time
from typing import Dict, List
import os
from tqdm import tqdm
from dataclasses import dataclass

import sys
sys.path.append('drl_mimo_project/src')

from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv
from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent, ReplayBuffer


@dataclass
class EnsembleTrainingConfig:
    """Optimized configuration for ensemble 9D training"""
    # Training
    total_timesteps: int = 200000  # 9D needs more than 4D
    batch_size: int = 128
    start_timesteps: int = 20000  # Extended exploration
    eval_freq: int = 5000
    save_freq: int = 20000
    
    # Agent (tuned for 9D)
    learning_rate: float = 1.5e-4  # Lower for stability
    gamma: float = 0.98
    tau: float = 0.005
    policy_noise: float = 0.15
    noise_clip: float = 0.2
    policy_delay: int = 2
    
    # Curriculum exploration (critical for 9D)
    exploration_noise_start: float = 0.35  # High initial
    exploration_noise_mid: float = 0.15  # After 40K
    exploration_noise_end: float = 0.05  # Final 20K
    
    # Buffer
    replay_buffer_size: int = 250000  # Larger for high-variance environment
    
    # Environment
    max_episode_steps: int = 100
    
    # Target
    target_sum_rate: float = 35.5  # Ambitious but achievable
    patience: int = 26
    save_top_k: int = 5


class BestModelTracker:
    """Track top-K best models"""
    
    def __init__(self, save_dir: str, top_k: int = 5):
        self.save_dir = save_dir
        self.top_k = top_k
        self.best_models = []
        
    def update(self, sum_rate: float, agent: EnsembleTD3Agent, step: int):
        filepath = f"{self.save_dir}/models/best_ensemble_step_{step}_rate_{sum_rate:.3f}.pth"
        
        self.best_models.append((sum_rate, filepath, step))
        self.best_models.sort(reverse=True, key=lambda x: x[0])
        
        if len(self.best_models) > self.top_k:
            _, old_filepath, _ = self.best_models.pop()
            if os.path.exists(old_filepath):
                os.remove(old_filepath)
        
        agent.save(filepath)
        print(f"   Saved best model: {sum_rate:.3f} bits/s/Hz (rank {self.get_rank(sum_rate)}/{self.top_k})")
            
    def get_rank(self, sum_rate: float) -> int:
        for i, (rate, _, _) in enumerate(self.best_models):
            if abs(rate - sum_rate) < 1e-6:
                return i + 1
        return len(self.best_models) + 1
    
    def get_best(self):
        if self.best_models:
            return self.best_models[0]
        return 0.0, "", 0
    
    def load_best_model(self, agent: EnsembleTD3Agent):
        """Load the best saved model from disk"""
        best_rate, best_path, best_step = self.get_best()
        
        if not best_path or not os.path.exists(best_path):
            print(f"⚠️  WARNING: Best model file not found: {best_path}")
            return False
        
        try:
            agent.load(best_path)
            print(f"\n✅ Loaded best model from step {best_step}:")
            print(f"   Path: {best_path}")
            print(f"   Rate: {best_rate:.3f} bits/s/Hz")
            return True
        except Exception as e:
            print(f"❌ ERROR loading best model: {e}")
            return False


class EnsembleTrainer:
    """Complete training system for ensemble learning"""
    
    def __init__(self, config: EnsembleTrainingConfig = None,
                 save_dir: str = 'drl_mimo_project/ensemble_results_MULTIPLICATIVE_INTELECT_ENHANCED_15_AFTER_C_CHECKPOINT_2026_BUGS_CORRECTED_V4_NEW_AGENT_FINAL_TESTINGS_5_10_2026_OPT1_OPT2_OPT3'):
        
        self.config = config if config else EnsembleTrainingConfig()
        self.save_dir = save_dir
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f"{save_dir}/models", exist_ok=True)
        os.makedirs(f"{save_dir}/logs", exist_ok=True)
        
        # Initialize environments
        self.env = EnsembleMIMOEnv()
        self.eval_env = EnsembleMIMOEnv()
        
        # Initialize agent
        state_dim = self.env.observation_space.shape[0]  # 11D
        action_dim = self.env.action_space.shape[0]  # 9D
        
        self.agent = EnsembleTD3Agent(
            state_dim=state_dim,
            action_dim=action_dim,
            num_algorithms=3,
            learning_rate=self.config.learning_rate,
            gamma=self.config.gamma,
            tau=self.config.tau,
            policy_noise=self.config.policy_noise,
            noise_clip=self.config.noise_clip,
            policy_delay=self.config.policy_delay,
            device='cpu'
        )
        
        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer(
            state_dim=state_dim,
            action_dim=action_dim,
            max_size=self.config.replay_buffer_size
        )
        
        # Best model tracker
        self.best_tracker = BestModelTracker(save_dir, self.config.save_top_k)
        
        # Tracking metrics
        self.episode_sum_rates = []
        self.eval_sum_rates = []
        self.training_steps = []
        self.algorithm_usage_history = []
        
        # Early stopping
        self.best_eval_rate = 0.0
        self.patience_counter = 0
        
        # TensorBoard
        self.writer = SummaryWriter(f"{save_dir}/logs")
        
        print(f"\n{'='*70}")
        print("ENSEMBLE META-LEARNING MIMO TRAINER INITIALIZED")
        print(f"{'='*70}")
        print(f"  State dimension: {state_dim}D (enhanced: SNR regime + SINR estimates)")
        print(f"  Action dimension: {action_dim}D (3 algorithm blend + 4 power)")
        print(f"  Algorithms: ZF, MMSE, MRT, RZF, BD")
        print(f"  Training timesteps: {self.config.total_timesteps:,}")
        print(f"  Target: {self.config.target_sum_rate:.2f} bits/s/Hz")

        print(f"\n  Baselines (META_ENV - Fixed System):")
        print(f"    Uniform Blend:  26.241 bits/s/Hz (best overall)")
        print(f"    Random:         24.92 bits/s/Hz")
        print(f"    Pure ZF:        34.043 bits/s/Hz (best single)")
        print(f"    Pure MMSE:      34.827 bits/s/Hz")
        print(f"\n  Goal: Learn context-dependent algorithm selection")
        print(f"  Target: {config.target_sum_rate:.2f} bits/s/Hz (15% above uniform)")
        print(f"{'='*70}\n")
    
    def get_curriculum_exploration_noise(self, step: int) -> float:
        """Curriculum-based exploration schedule with adaptive modifier ON TOP of base schedule"""
        total_steps = self.config.total_timesteps

        # Base schedule (always computed from step)
        if step < 0.4 * total_steps:        # First 40%: High exploration
            base = self.config.exploration_noise_start   # 0.35
        elif step < 0.8 * total_steps:      # Next 40%: Medium exploration
            base = self.config.exploration_noise_mid     # 0.15
        else:                               # Final 20%: Low exploration
            base = self.config.exploration_noise_end     # 0.05

        # Adaptive modifier ON TOP of base (not replacing it)
        if len(self.eval_sum_rates) > 5:
            recent_improvement = self.eval_sum_rates[-1] - self.eval_sum_rates[-5]

            if recent_improvement < 0.1:    # Stuck: boost noise but cap at start value
                base = min(base * 1.5, self.config.exploration_noise_start)
            elif recent_improvement > 0.5:  # Good progress: reduce noise but floor at end value
                base = max(base * 0.7, self.config.exploration_noise_end)

        return float(base)
    
    
    
    
    
    def apply_snr_curriculum_v2(self, step: int):
        """
        OVERLAPPING Curriculum - Router always sees both regimes
        V5 EXTENSION: Phase 2 extended from 100K → 110K for better routing refinement
        """

        if step < 50000:  # Phase 1: Emphasis on LOW
            # 70% low SNR, 30% high SNR (not 100% low!)
            if np.random.rand() < 0.7:
                self.env.snr_db_min = 5.0
                self.env.snr_db_max = 10.0
            else:
                self.env.snr_db_min = 15.0
                self.env.snr_db_max = 20.0
            curriculum_stage = "PHASE 1: Low Emphasis (70/30)"

        elif step < 110000:  # Phase 2: Emphasis on HIGH (EXTENDED from 100K → 110K)
            # 30% low SNR, 70% high SNR
            if np.random.rand() < 0.3:
                self.env.snr_db_min = 5.0
                self.env.snr_db_max = 10.0
            else:
                self.env.snr_db_min = 15.0
                self.env.snr_db_max = 20.0
            curriculum_stage = "PHASE 2: High Emphasis (30/70) - EXTENDED"

        else:  # Phase 3: Balanced
            self.env.snr_db_min = 5.0
            self.env.snr_db_max = 20.0
            curriculum_stage = "PHASE 3: Full Range (Balanced)"

        return curriculum_stage
    
    
    def train(self):
        """Main training loop with curriculum learning"""
        print(f"\n{'='*70}")
        print("STARTING ENSEMBLE META-LEARNING TRAINING")
        print(f"{'='*70}\n")
        
        state, info = self.env.reset()
        episode_reward = 0
        episode_sum_rate = 0
        episode_timesteps = 0
        episode_num = 0
        
        pbar = tqdm(total=self.config.total_timesteps, desc="Training")
        curriculum_stage = "INITIALIZING"  # add before the for-loop
        for t in range(self.config.total_timesteps):
            episode_timesteps += 1
            
            # PROTECTION: Validate state at beginning of each step (FIX #15)
            state = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
            state = np.clip(state, -10.0, 10.0)  # Clamp to reasonable range
            
            if t % 1000 == 0:  # Update every 1000 steps
                curriculum_stage = self.apply_snr_curriculum_v2(t)
            if t % 5000 == 0:
                print(f"\n[Step {t}] SNR Curriculum: {curriculum_stage}")
            
            # Curriculum exploration
            exploration_noise = self.get_curriculum_exploration_noise(t)
            
            # Select action
            
            # ===== ENHANCED EXPLORATION WITH SNR-AWARE FORCING =====
            if t < self.config.start_timesteps:
                action = self.env.action_space.sample()

            elif t < 60000:  # During curriculum stages
                # OPTIMIZATIONS #2 & #3: Adaptive forcing + power allocation
                # Calculate adaptive forcing probability (decay from 30% to 15%)
                forcing_prob = 0.50 - (t / 60000) * 0.20  # 50% → 30%
                
                # PROTECTION: Ensure forcing_prob is valid (FIX #11)
                forcing_prob = np.clip(forcing_prob, 0.0, 0.5)
                
                if np.random.rand() < forcing_prob:
                    current_snr = getattr(self.env, 'snr_db', 12.5)
                    
                    # PROTECTION: Validate SNR value (FIX #12)
                    if not np.isfinite(current_snr):
                        current_snr = 12.5

                    if current_snr < 10:  # Low SNR - force MMSE-heavy
                        action = self.env.action_space.sample()
                        # OPTIMIZATION #2: Algorithm blending (increased forcing)
                        action[0] = np.float32(0.2)  # ZF 20%
                        action[1] = np.float32(0.6)  # MMSE 60%
                        action[2] = np.float32(0.2)  # MRT 20%
                        # OPTIMIZATION #3: Power allocation forcing (NEW)
                        # Low SNR: More power to weak users
                        action[3] = np.float32(0.30)  # User 1 (weak)
                        action[4] = np.float32(0.50)  # User 2 (weaker)
                        action[5] = np.float32(0.10)  # User 3 (stronger)
                        action[6] = np.float32(0.10)  # User 4 (strongest)

                    elif current_snr > 15:  # High SNR - force ZF-heavy
                        action = self.env.action_space.sample()
                        # OPTIMIZATION #2: Algorithm blending (increased forcing)
                        action[0] = np.float32(0.6)  # ZF 60%
                        action[1] = np.float32(0.2)  # MMSE 20%
                        action[2] = np.float32(0.2)  # MRT 20%
                        # OPTIMIZATION #3: Power allocation forcing (NEW)
                        # High SNR: Balanced power (ZF efficient at all SNRs)
                        action[3] = np.float32(0.25)  # User 1
                        action[4] = np.float32(0.25)  # User 2
                        action[5] = np.float32(0.25)  # User 3
                        action[6] = np.float32(0.25)  # User 4
                    else:  # Medium SNR
                        action = self.agent.select_action(state, noise=exploration_noise)
                    
                    # PROTECTION: Validate action array (FIX #13)
                    action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=0.0)
                    action = np.clip(action, 0.0, 1.0)
                else:
                    action = self.agent.select_action(state, noise=exploration_noise)
                
                # PROTECTION: Final action validation (FIX #14)
                action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=0.0)
                action = np.clip(action, -1.0, 1.0)
                
                # OLD CODE (commented for reference):
                # # 20% chance: Force SNR-appropriate strategy
                # if np.random.rand() < 0.2:
                #     current_snr = getattr(self.env, 'snr_db', 12.5)
                #     if current_snr < 10:  # Low SNR - force MMSE-heavy
                #         action = self.env.action_space.sample()
                #         action[0] = 0.2  # ZF 20%
                #         action[1] = 0.6  # MMSE 60%
                #         action[2] = 0.2  # MRT 20%
                #     elif current_snr > 15:  # High SNR - force ZF-heavy
                #         action = self.env.action_space.sample()
                #         action[0] = 0.6  # ZF 60%
                #         action[1] = 0.2  # MMSE 20%
                #         action[2] = 0.2  # MRT 20%
                #     else:
                #         action = self.agent.select_action(state, noise=exploration_noise)
                # else:
                #     action = self.agent.select_action(state, noise=exploration_noise)

            else:  # After curriculum
                action = self.agent.select_action(state, noise=exploration_noise)
            
            # Step environment
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # PROTECTION: Validate next_state and reward (FIX #16)
            next_state = np.nan_to_num(next_state, nan=0.0, posinf=1.0, neginf=-1.0)
            next_state = np.clip(next_state, -10.0, 10.0)
            
            if not np.isfinite(reward):
                reward = 0.0
            reward = np.clip(reward, -100.0, 100.0)  # Clamp reward
            
            # PROTECTION: Validate info dict values (FIX #17)
            if 'sum_rate' in info:
                if not np.isfinite(info['sum_rate']):
                    info['sum_rate'] = 0.0
            if 'blending_weights' in info:
                info['blending_weights'] = np.nan_to_num(info['blending_weights'], nan=0.33)



            
           # Replace lines 387-390 with:
            self.replay_buffer.add(state, action, reward, next_state, float(done))
                        
            state = next_state
            episode_reward += reward
            episode_sum_rate += info.get('sum_rate', 0)
            
            # Train agent
            if t >= self.config.start_timesteps:
                losses = self.agent.train(self.replay_buffer, self.config.batch_size)
                
                # PROTECTION: Check for NAN in losses (FIX #18)
                if losses is not None and isinstance(losses, dict):
                    for loss_name, loss_val in losses.items():
                        if not np.isfinite(loss_val):
                            if t % 5000 == 0:
                                print(f"  ⚠️  WARNING: NAN detected in {loss_name} loss at step {t}")
                
                # After the training step, add:
            if t >= self.config.start_timesteps and t % 1000 == 0:
                # The phase logging is now done inside agent.train()
                pass
            
            # Update progress bar by 1 for each timestep (prevents overshooting)
            pbar.update(1)
            
            # Episode ended
            if done or episode_timesteps >= self.config.max_episode_steps:
                avg_sum_rate = episode_sum_rate / episode_timesteps
                
                # PROTECTION: Handle NAN in episode average (FIX #19)
                if not np.isfinite(avg_sum_rate):
                    avg_sum_rate = 0.0
                
                self.episode_sum_rates.append(avg_sum_rate)
                
                self.writer.add_scalar('Train/Episode_Sum_Rate', avg_sum_rate, episode_num)
                self.writer.add_scalar('Train/Exploration_Noise', exploration_noise, episode_num)
                
                pbar.set_postfix({
                    'Ep': episode_num,
                    'Rate': f'{avg_sum_rate:.2f}',
                    'Noise': f'{exploration_noise:.3f}'
                })
                
                # Reset
                state, info = self.env.reset()
                episode_reward = 0
                episode_sum_rate = 0
                episode_timesteps = 0
                episode_num += 1
            
            # Evaluation
            if (t + 1) % self.config.eval_freq == 0:
                eval_metrics = self.evaluate()
                current_rate = eval_metrics['avg_sum_rate']
                self.eval_sum_rates.append(current_rate)
                self.training_steps.append(t + 1)
                
                self.writer.add_scalar('Eval/Avg_Sum_Rate', current_rate, t)
                self.writer.add_scalar('Eval/Max_Sum_Rate', eval_metrics['max_sum_rate'], t)
                
                # Log algorithm usage
                algo_usage = eval_metrics.get('algorithm_usage', {})
                for algo, weight in algo_usage.items():
                    self.writer.add_scalar(f'Algorithm/{algo}', weight, t)
                
                print(f"\n Evaluation at step {t+1}:")
                print(f"   Avg: {current_rate:.3f} bits/s/Hz")
                print(f"   Max: {eval_metrics['max_sum_rate']:.3f} bits/s/Hz")
                print(f"   Best baseline: 26.241 bits/s/Hz (Uniform Blend)")

                if algo_usage:
                    print(f"   Algorithm blend: {', '.join([f'{k}:{v*100:.0f}%' for k,v in algo_usage.items()])}")

                # NEW: Log adaptation metrics
                if 'adaptation_rate' in eval_metrics:
                    print(f"   Adaptation rate: {eval_metrics['adaptation_rate']*100:.1f}%")
                    print(f"   Avg blending change: {eval_metrics['avg_blending_change']:.3f}")
                
                # Best model tracking
                if current_rate > self.best_eval_rate:
                    improvement = current_rate - self.best_eval_rate
                    self.best_tracker.update(current_rate, self.agent, t + 1)
                    self.best_eval_rate = current_rate
                    self.patience_counter = 0
                    print(f"   New best! (+{improvement:.3f})")
                else:
                    self.patience_counter += 1
                
                # Early stopping
                if current_rate >= self.config.target_sum_rate:
                    print(f"\n TARGET REACHED! {current_rate:.3f} >= {self.config.target_sum_rate}")
                    print("   Stopping training early...")
                    break
                
                if self.patience_counter >= self.config.patience:
                    print(f"\n No improvement for {self.config.patience} evaluations")
                    print("   Stopping training (early stopping)...")
                    break
            
            # Regular checkpoint
            if (t + 1) % self.config.save_freq == 0:
                self.agent.save(f"{self.save_dir}/models/checkpoint_step_{t+1}.pth")
        
        pbar.close()
        
        # *** CRITICAL FIX: Load best saved model before final evaluation ***
        # The agent may have drifted after reaching best performance.
        # We must load the actual best model to get accurate final metrics.
        print(f"\n{'='*70}")
        print("LOADING BEST MODEL FOR FINAL EVALUATION")
        print(f"{'='*70}")
        self.best_tracker.load_best_model(self.agent)
        
        # Final evaluation
        print(f"\n{'='*70}")
        print("FINAL EVALUATION (Using Best Saved Model)")
        print(f"{'='*70}")
        
        final_metrics = self.evaluate(episodes=20)
        
        print(f"\n FINAL RESULTS:")
        print(f"   Average Sum Rate: {final_metrics['avg_sum_rate']:.3f} bits/s/Hz")
        print(f"   Max Sum Rate: {final_metrics['max_sum_rate']:.3f} bits/s/Hz")
        print(f"   Std Dev: {final_metrics['std_sum_rate']:.3f}")
        print(f"Final Fairness: {final_metrics.get('fairness', 0.5):.3f}")
        
        print(f"\n BASELINE COMPARISON:")
        print(f"   Uniform Blend:    26.241 bits/s/Hz (best overall baseline)")
        print(f"   Random Policy:    24.92 bits/s/Hz")
        print(f"   Pure ZF:          34.043 bits/s/Hz (best single)")
        print(f"   Pure MMSE:        34.827 bits/s/Hz")
        print(f"   Ensemble (9D RL): {final_metrics['avg_sum_rate']:.3f} bits/s/Hz")

        improvement_vs_uniform = ((final_metrics['avg_sum_rate'] - 26.241) / 26.241) * 100
        improvement_vs_zf = ((final_metrics['avg_sum_rate'] - 34.043) / 34.043) * 100
        improvement_vs_mmse = ((final_metrics['avg_sum_rate'] - 34.827) / 34.827) * 100
        
        


        print(f"\n IMPROVEMENTS:")
        print(f"   vs Uniform Blend: {improvement_vs_uniform:+.1f}%")
        print(f"   vs Pure ZF:       {improvement_vs_zf:+.1f}%")
        print( f"   vs Pure MMSE:     {improvement_vs_mmse:+.1f}%")


        # Initialize with defaults
        snr_analysis = None
        intelligent_analysis = None
        
        algo_usage = final_metrics.get('algorithm_usage', {})
        if algo_usage:
            print(f"\n LEARNED ALGORITHM BLENDING:")
            for algo, weight in sorted(algo_usage.items(), key=lambda x: x[1], reverse=True):
                print(f"   {algo}: {weight*100:.1f}%")
        
        # Analysis at correct indentation level:
        snr_analysis = self.analyze_algorithm_usage_by_snr()
        step_adaptation = self.analyze_step_by_step_adaptation()
        gate_analysis = self.analyze_snr_gate_behavior()
        intelligent_analysis = self.analyze_intelligent_decision_making()
        
        self.save_final_results(final_metrics, snr_analysis=snr_analysis,
                                intelligence_analysis=intelligent_analysis)
      
      
        self.plot_training_curves()
        
        best_rate, best_path, best_step = self.best_tracker.get_best()
        print(f"\n BEST MODEL:")
        print(f"   Sum Rate: {best_rate:.3f} bits/s/Hz")
        print(f"   Training Step: {best_step:,}")
        print(f"   Saved at: {best_path}")
        
        print(f"\n{'='*70}")
        print("TRAINING COMPLETE")
        print(f"{'='*70}\n")
        
        return final_metrics
    
    
    
    def save_final_results(self, final_metrics, snr_analysis=None, intelligence_analysis=None):        
        """Save complete results with proper JSON serialization"""
        
        # Convert numpy types to Python native types
        def convert_to_native(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            return obj
        
        results = {
            'config': {
                'total_timesteps': self.config.total_timesteps,
                'learning_rate': self.config.learning_rate,
                'action_dim': self.env.action_space.shape[0],    # dynamic, not hardcoded
                'state_dim': self.env.observation_space.shape[0] # dynamic, was wrong (17 vs 28)
            },
            'final_metrics': convert_to_native(final_metrics),
            'training_history': {
                'episode_sum_rates': [float(x) for x in self.episode_sum_rates],
                'eval_sum_rates': [float(x) for x in self.eval_sum_rates],
                'training_steps': [int(x) for x in self.training_steps]
            },
            'best_model': {
                'sum_rate': float(self.best_tracker.get_best()[0]),
                'step': int(self.best_tracker.get_best()[2])
            },
           
           'baseline_comparison': {
                'uniform_blend': 26.241,
                'random_policy': 24.92,
                'pure_zf': 34.043,
                'ensemble_9d': float(final_metrics['avg_sum_rate']),
                'improvement_vs_uniform': float(((final_metrics['avg_sum_rate'] - 26.241) / 26.241) * 100),
                'improvement_vs_zf': float(((final_metrics['avg_sum_rate'] - 34.043) / 34.043) * 100),
                'improvement_vs_mmse': float(((final_metrics['avg_sum_rate'] - 34.827) / 34.827) * 100)
            }

        }
        
        if intelligence_analysis:
            # Convert scenarios to serializable format
            serializable_intel = {}
            for scenario, explanations in intelligence_analysis.items():
                serializable_intel[scenario] = {
                    'count': len(explanations),
                    'primary_factors': [e['primary_factor'] for e in explanations[:10]]
                }
            results['intelligence_analysis'] = serializable_intel
        
        if snr_analysis is not None:
            results['snr_analysis'] = convert_to_native(snr_analysis)
        
        with open(f"{self.save_dir}/final_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Results saved: {self.save_dir}/final_results.json")


    def plot_training_curves(self):
        """Plot comprehensive training analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 1. Episode sum rates
        if self.episode_sum_rates:
            episodes = np.arange(len(self.episode_sum_rates))
            axes[0, 0].plot(episodes, self.episode_sum_rates, alpha=0.3, label='Raw')

            window = min(50, len(self.episode_sum_rates) // 5)
            if window > 1:
                smoothed = np.convolve(self.episode_sum_rates,
                                      np.ones(window)/window, mode='valid')
                axes[0, 0].plot(smoothed, linewidth=2, label='Smoothed')

            axes[0, 0].axhline(y=26.241, color='r', linestyle='--', label='Uniform Blend')
            axes[0, 0].axhline(y=34.043, color='orange', linestyle='--', label='Pure ZF')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Sum Rate (bits/s/Hz)')
            axes[0, 0].set_title('Training Progress (Ensemble 9D)')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # 2. Evaluation performance
        if self.eval_sum_rates:
            axes[0, 1].plot(self.training_steps, self.eval_sum_rates,
                           marker='o', linewidth=2, markersize=6)
            axes[0, 1].axhline(y=26.241, color='r', linestyle='--', label='Uniform Blend')
            axes[0, 1].axhline(y=34.043, color='orange', linestyle='--', label='Pure ZF')
            axes[0, 1].set_xlabel('Training Step')
            axes[0, 1].set_ylabel('Sum Rate (bits/s/Hz)')
            axes[0, 1].set_title('Evaluation Performance')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        # 3. Performance distribution
        if self.eval_sum_rates:
            axes[1, 0].hist(self.eval_sum_rates, bins=20, alpha=0.7, edgecolor='black')
            axes[1, 0].axvline(x=26.241, color='r', linestyle='--', label='Uniform Blend')
            axes[1, 0].axvline(x=34.043, color='orange', linestyle='--', label='Pure ZF')
            axes[1, 0].axvline(x=np.mean(self.eval_sum_rates),
                              color='blue', linestyle='-', linewidth=2, label='Ensemble Mean')
            axes[1, 0].set_xlabel('Sum Rate (bits/s/Hz)')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Evaluation Distribution')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 4. Improvement over time
        if self.eval_sum_rates:
            improvements_uniforme = [(rate - 26.241) / 26.241 * 100 for rate in self.eval_sum_rates]
            improvements_ZF = [(rate - 34.043) / 34.043 * 100 for rate in self.eval_sum_rates]

            axes[1, 1].plot(self.training_steps, improvements_uniforme,
                           marker='s', linewidth=2, label='vs Uniform Blend', color='red')
            axes[1, 1].plot(self.training_steps, improvements_ZF,
                           marker='o', linewidth=2, label='vs Pure ZF', color='orange')
            axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[1, 1].set_xlabel('Training Step')
            axes[1, 1].set_ylabel('Improvement (%)')
            axes[1, 1].set_title('Improvement vs Baselines')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/training_curves.png", dpi=300, bbox_inches='tight')
        print(f"Plots saved: {self.save_dir}/training_curves.png")
        plt.close()

    
    
    
    
    
    
    def analyze_step_by_step_adaptation(self):
        """Show how agent adapts within a single episode"""
        print("\n" + "="*70)
        print("STEP-BY-STEP ADAPTATION ANALYSIS")
        print("="*70)

        state, info = self.eval_env.reset()

        step_data = []

        for step in range(100):
            action = self.agent.select_action(state, noise=0.0)
            state, reward, terminated, truncated, info = self.eval_env.step(action)

            step_data.append({
                'step': step,
                'snr': info['snr_db'],
                'zf': info['blending_weights'][0] * 100,
                'mmse': info['blending_weights'][1] * 100,
                'mrt': info['blending_weights'][2] * 100,
                'sum_rate': info['sum_rate']
            })

            if terminated or truncated:
                break
            
        # Print first 20 steps to show variation
        print("\nFirst 20 Time-Steps (Single Episode):")
        print("-" * 70)
        print(f"{'Step':<6} {'SNR':<8} {'ZF%':<10} {'MMSE%':<10} {'MRT%':<10} {'Rate':<10}")
        print("-" * 70)

        for data in step_data[:20]:
            print(f"{data['step']:<6} {data['snr']:<8.1f} {data['zf']:<10.1f} "
                  f"{data['mmse']:<10.1f} {data['mrt']:<10.1f} {data['sum_rate']:<10.2f}")

        # Calculate variation statistics
        zf_std = np.std([d['zf'] for d in step_data])
        mmse_std = np.std([d['mmse'] for d in step_data])
        mrt_std = np.std([d['mrt'] for d in step_data])

        print("\n" + "-" * 70)
        print(f"Algorithm Usage Variation (Standard Deviation):")
        print(f"  ZF:   {zf_std:.1f}% std  ← Higher = more dynamic")
        print(f"  MMSE: {mmse_std:.1f}% std")
        print(f"  MRT:  {mrt_std:.1f}% std")

        # Show correlation between SNR and algorithm choice
        import scipy.stats
        snrs = [d['snr'] for d in step_data]
        zf_weights = [d['zf'] for d in step_data]
        mmse_weights = [d['mmse'] for d in step_data]

        zf_snr_corr, _ = scipy.stats.pearsonr(snrs, zf_weights)
        mmse_snr_corr, _ = scipy.stats.pearsonr(snrs, mmse_weights)

        print(f"\nCorrelation with SNR:")
        print(f"  ZF-SNR:   {zf_snr_corr:+.3f}  ← Positive = prefers high SNR")
        print(f"  MMSE-SNR: {mmse_snr_corr:+.3f}  ← Negative = prefers low SNR")

        print("="*70)

        return step_data
    
    
    
    
    def analyze_intelligent_decision_making(self):
        """
        NEW: Analyze attention-based decision making
        Shows what factors the model considers
        """
        print("\n" + "="*70)
        print("INTELLIGENT DECISION-MAKING ANALYSIS")
        print("="*70)
        
        # Collect decisions across different scenarios
        scenarios = {
            'Low SNR, Low Rank': [],
            'Low SNR, High Rank': [],
            'High SNR, High Interference': [],
            'High SNR, Low Interference': []
        }
        
        print("\nAnalyzing decision patterns across scenarios...")
        
        for episode in range(20):
            state, info = self.eval_env.reset()
            
            for step in range(50):
                # Get decision explanation
                explanation = self.agent.actor.explain_decision(
                    torch.FloatTensor(state).unsqueeze(0)
                )
                
                # Categorize scenario
                snr = state[8] * 15 + 5  # Denormalize
                rank = state[11]
                interference = state[9]
                
                if snr < 10 and rank < 0.5:
                    scenario_key = 'Low SNR, Low Rank'
                elif snr < 10 and rank >= 0.5:
                    scenario_key = 'Low SNR, High Rank'
                elif snr >= 15 and interference > 0.5:
                    scenario_key = 'High SNR, High Interference'
                elif snr >= 15 and interference <= 0.5:
                    scenario_key = 'High SNR, Low Interference'
                else:
                    scenario_key = None
                
                if scenario_key:
                    scenarios[scenario_key].append(explanation)
                
                # Step environment
                action = self.agent.select_action(state, noise=0.0)
                state, _, terminated, truncated, _ = self.eval_env.step(action)
                
                if terminated or truncated:
                    break
                
        # Print analysis
        print("\n" + "-" * 70)
        print(f"{'Scenario':<30} {'Primary Factor':<20} {'Avg Importance':<15}")
        print("-" * 70)
        
        for scenario_name, explanations in scenarios.items():
            if len(explanations) > 0:
                # Calculate average importance
                primary_factors = [e['primary_factor'] for e in explanations]
                most_common = max(set(primary_factors), key=primary_factors.count)
                
                avg_importance = np.mean([
                    e['context_importance'][most_common] 
                    for e in explanations
                ])
                
                print(f"{scenario_name:<30} {most_common:<20} {avg_importance:<15.3f}")
        
        print("\n" + "-" * 70)
        print("INTERPRETATION:")
        print("  - SNR_focus: Model relies on SNR for regime selection")
        print("  - Structure_focus: Model considers channel rank/condition")
        print("  - User_focus: Model considers fairness and rate history")
        print("  - Quality_focus: Model considers link strength variations")
        print("="*70)
        
        return scenarios
    
    
    def analyze_snr_gate_behavior(self):
        """Analyze SNR-dependent behavior for Multiplicative Actor"""
        print("\n" + "="*70)
        print("SNR-DEPENDENT BEHAVIOR ANALYSIS (Multiplicative Routing)")
        print("="*70)

        # Test SNR gate across full SNR range
        snr_test_points = np.linspace(5, 20, 16)  # 5 to 20 dB

        regime_routing_results = {'LOW': [], 'MED': [], 'HIGH': []}
        gate_responses = {'ZF': [], 'MMSE': [], 'MRT': []}
        expert_responses = {
            'low': {'ZF': [], 'MMSE': [], 'MRT': []},
            'med': {'ZF': [], 'MMSE': [], 'MRT': []},
            'high': {'ZF': [], 'MMSE': [], 'MRT': []}
        }

        for test_snr in snr_test_points:
            # Create synthetic state with specific SNR
            state, _ = self.eval_env.reset()

            # Override SNR in state
            state[8] = (test_snr - 5.0) / 15.0  # Normalize to [0,1]

            # SNR regime flags
            state[17] = 1.0 if test_snr < 10 else 0.0  # low
            state[18] = 1.0 if 10 <= test_snr < 15 else 0.0  # medium
            state[19] = 1.0 if test_snr >= 15 else 0.0  # high

            state_tensor = torch.FloatTensor(state).unsqueeze(0)

            # Get regime routing probabilities
            regime_probs = self.agent.actor.get_regime_routing(state_tensor)[0]
            regime_routing_results['LOW'].append(regime_probs[0])
            regime_routing_results['MED'].append(regime_probs[1])
            regime_routing_results['HIGH'].append(regime_probs[2])

            # Get weighted gate values
            gates = self.agent.actor.get_snr_gate_values(state_tensor)[0]
            gate_responses['ZF'].append(gates[0])
            gate_responses['MMSE'].append(gates[1])
            gate_responses['MRT'].append(gates[2])

            # Get expert predictions
            experts = self.agent.actor.get_expert_predictions(state_tensor)
            expert_responses['low']['ZF'].append(experts['expert_low'][0][0])
            expert_responses['low']['MMSE'].append(experts['expert_low'][0][1])
            expert_responses['low']['MRT'].append(experts['expert_low'][0][2])

            expert_responses['med']['ZF'].append(experts['expert_med'][0][0])
            expert_responses['med']['MMSE'].append(experts['expert_med'][0][1])
            expert_responses['med']['MRT'].append(experts['expert_med'][0][2])

            expert_responses['high']['ZF'].append(experts['expert_high'][0][0])
            expert_responses['high']['MMSE'].append(experts['expert_high'][0][1])
            expert_responses['high']['MRT'].append(experts['expert_high'][0][2])
            
            
            
            
            

        # Print results
        print("\n1. SNR REGIME ROUTING (Which expert is chosen):")
        print("-" * 70)
        print(f"{'SNR (dB)':<10} {'LOW Regime':<15} {'MED Regime':<15} {'HIGH Regime':<15}")
        print("-" * 70)

        for i, snr in enumerate([5, 8, 10, 12, 15, 17, 20]):
            idx = int((snr - 5) / 1.0)
            if idx < len(regime_routing_results['LOW']):
                print(f"{snr:<10.1f} {regime_routing_results['LOW'][idx]*100:<15.1f} "
                      f"{regime_routing_results['MED'][idx]*100:<15.1f} "
                      f"{regime_routing_results['HIGH'][idx]*100:<15.1f}")

        print("\n2. WEIGHTED GATE OUTPUTS (Final algorithm selection):")
        print("-" * 70)
        print(f"{'SNR (dB)':<10} {'ZF Gate':<15} {'MMSE Gate':<15} {'MRT Gate':<15}")
        print("-" * 70)

        for i, snr in enumerate([5, 8, 10, 12, 15, 17, 20]):
            idx = int((snr - 5) / 1.0)
            if idx < len(gate_responses['ZF']):
                print(f"{snr:<10.1f} {gate_responses['ZF'][idx]*100:<15.1f} "
                      f"{gate_responses['MMSE'][idx]*100:<15.1f} "
                      f"{gate_responses['MRT'][idx]*100:<15.1f}")

        print("\n3. EXPERT SPECIALIZATION:")
        print("-" * 70)

        # Low SNR Expert (should prefer MMSE)
        low_snr_avg_zf = np.mean(expert_responses['low']['ZF'][:5])
        low_snr_avg_mmse = np.mean(expert_responses['low']['MMSE'][:5])
        print(f"Low SNR Expert (5-10 dB):  ZF {low_snr_avg_zf*100:.1f}%, MMSE {low_snr_avg_mmse*100:.1f}%")

        # High SNR Expert (should prefer ZF)
        high_snr_avg_zf = np.mean(expert_responses['high']['ZF'][-5:])
        high_snr_avg_mmse = np.mean(expert_responses['high']['MMSE'][-5:])
        print(f"High SNR Expert (15-20 dB): ZF {high_snr_avg_zf*100:.1f}%, MMSE {high_snr_avg_mmse*100:.1f}%")

        # Check if routing follows theory
        low_routing_at_low_snr = np.mean(regime_routing_results['LOW'][:5])
        high_routing_at_high_snr = np.mean(regime_routing_results['HIGH'][-5:])

        print("\n4. ROUTING BEHAVIOR SUMMARY:")
        print("-" * 70)
        print(f"Low SNR (5-10 dB):  Routes to LOW expert {low_routing_at_low_snr*100:.1f}% of time")
        print(f"High SNR (15-20 dB): Routes to HIGH expert {high_routing_at_high_snr*100:.1f}% of time")

        if low_routing_at_low_snr > 0.5 and high_routing_at_high_snr > 0.5:
            print("✅ Routing follows theory: Correct regime selection!")
        else:
            print("❌ Routing doesn't follow theory: Needs more training")

        # Check if experts are specialized
        if low_snr_avg_mmse > low_snr_avg_zf and high_snr_avg_zf > high_snr_avg_mmse:
            print("✅ Experts are specialized: Low→MMSE, High→ZF")
        else:
            print("❌ Experts not yet specialized")

        print("="*70)

        return {
            'regime_routing': regime_routing_results,
            'gate_responses': gate_responses,
            'expert_responses': expert_responses
        }
    
    
    
    def evaluate(self, episodes: int = 20):
        """Evaluate agent with NAN protection"""
        eval_sum_rates = []
        all_blending = []
        all_adaptation_stats = []
        all_fairness = []
        nan_episodes = 0
        
        for episode in range(episodes):
            state, info = self.eval_env.reset()
            episode_sum_rate = 0.0
            episode_fairness = []
            steps = 0
            done = False
            episode_blending = []
            
            while not done and steps < self.config.max_episode_steps:
                action = self.agent.select_action(state, noise=0.0)
                state, reward, terminated, truncated, info = self.eval_env.step(action)
                done = terminated or truncated
                
                # FIX #1: Validate sum_rate is valid number
                sum_rate_val = info.get('sum_rate', 0.0)
                if not np.isfinite(sum_rate_val):
                    sum_rate_val = 0.0
                    
                # FIX #2: Validate blending weights are valid
                blending_val = info.get('blending_weights', np.zeros(3))
                if isinstance(blending_val, np.ndarray):
                    blending_val = np.nan_to_num(blending_val, nan=0.0, posinf=1.0, neginf=0.0)
                else:
                    blending_val = np.zeros(3)
                
                # FIX #3: Validate fairness is valid
                fairness_val = info.get('fairness', 0.5)
                if not np.isfinite(fairness_val):
                    fairness_val = 0.5
                
                episode_sum_rate += sum_rate_val
                episode_blending.append(blending_val)
                episode_fairness.append(fairness_val)
                steps += 1
            
            # FIX #4: Handle empty episodes (steps == 0 causes division error)
            if steps > 0:
                episode_avg_rate = episode_sum_rate / steps
            else:
                episode_avg_rate = 0.0
                nan_episodes += 1
            
            # FIX #5: Validate before appending
            if np.isfinite(episode_avg_rate):
                eval_sum_rates.append(episode_avg_rate)
            else:
                eval_sum_rates.append(0.0)
                nan_episodes += 1
            
            # FIX #6: Handle empty blending lists
            if len(episode_blending) > 0:
                try:
                    blending_mean = np.mean(episode_blending, axis=0)
                    # Ensure blending sums to 1.0 (normalization safety)
                    blending_mean = np.nan_to_num(blending_mean, nan=0.33)
                    blending_sum = np.sum(blending_mean)
                    if blending_sum > 0:
                        blending_mean = blending_mean / blending_sum
                    all_blending.append(blending_mean)
                except:
                    all_blending.append(np.array([0.33, 0.33, 0.33]))
            else:
                all_blending.append(np.array([0.33, 0.33, 0.33]))
            
            # FIX #7: Handle empty fairness
            if len(episode_fairness) > 0:
                fair_mean = np.mean(episode_fairness)
                if not np.isfinite(fair_mean):
                    fair_mean = 0.5
                all_fairness.append(fair_mean)
            else:
                all_fairness.append(0.5)
            
            adaptation_stats = self.eval_env.get_adaptation_statistics()
            all_adaptation_stats.append(adaptation_stats)
        
        # FIX #8: Handle empty eval_sum_rates
        if len(eval_sum_rates) > 0 and np.any(np.isfinite(eval_sum_rates)):
            avg_sum_rate = np.nanmean(eval_sum_rates)
            std_sum_rate = np.nanstd(eval_sum_rates)
            max_sum_rate = np.nanmax(eval_sum_rates)
            min_sum_rate = np.nanmin(eval_sum_rates)
        else:
            avg_sum_rate = 0.0
            std_sum_rate = 0.0
            max_sum_rate = 0.0
            min_sum_rate = 0.0
        
        # FIX #9: Average algorithm usage with NAN protection
        if len(all_blending) > 0:
            try:
                avg_blending = np.mean(all_blending, axis=0)
                avg_blending = np.nan_to_num(avg_blending, nan=0.33)
                blending_sum = np.sum(avg_blending)
                if blending_sum > 0:
                    avg_blending = avg_blending / blending_sum
            except:
                avg_blending = np.array([0.33, 0.33, 0.33])
        else:
            avg_blending = np.array([0.33, 0.33, 0.33])
        
        algorithm_usage = {
            name: float(np.nan_to_num(avg_blending[i], nan=0.33))
            for i, name in enumerate(['ZF', 'MMSE', 'MRT'])
        }
        
        avg_adaptation_rate = np.mean([
            s.get('adaptation_rate', 0) for s in all_adaptation_stats
        ])
        avg_blending_change = np.mean([
            s.get('avg_blending_change', 0) for s in all_adaptation_stats
        ])
        
        avg_fairness = np.nanmean(all_fairness) if len(all_fairness) > 0 else 0.5
        
        # FIX #10: Log warning if NAN episodes detected
        if nan_episodes > 0:
            print(f"  ⚠️  WARNING: {nan_episodes} episodes produced NAN values (recovered)")
        
        return {
            'avg_sum_rate': float(np.nan_to_num(avg_sum_rate, nan=0.0)),
            'std_sum_rate': float(np.nan_to_num(std_sum_rate, nan=0.0)),
            'max_sum_rate': float(np.nan_to_num(max_sum_rate, nan=0.0)),
            'min_sum_rate': float(np.nan_to_num(min_sum_rate, nan=0.0)),
            'algorithm_usage': algorithm_usage,
            'adaptation_rate': float(np.nan_to_num(avg_adaptation_rate, nan=0.0)),
            'avg_blending_change': float(np.nan_to_num(avg_blending_change, nan=0.0)),
            'fairness': float(np.nan_to_num(avg_fairness, nan=0.5))
        }
    


    def analyze_algorithm_usage_by_snr(self):
        """Analyze which algorithms are preferred at different SNRs"""
        print("\n" + "="*70)
        print("ALGORITHM USAGE BY SNR ANALYSIS")
        print("="*70)

        snr_bins = {
            'Low (5-10 dB)': (5, 10),
            'Medium (10-15 dB)': (10, 15),
            'High (15-20 dB)': (15, 20)
        }

        usage_by_snr = {bin_name: {'ZF': [], 'MMSE': [], 'MRT': []} 
                        for bin_name in snr_bins}

        print("\nCollecting data across SNR ranges...")

        for episode in range(50):  # 50 episodes for statistical significance
            state, info = self.eval_env.reset()

            for step in range(100):
                action = self.agent.select_action(state, noise=0.0)
                state, reward, terminated, truncated, info = self.eval_env.step(action)
                done = terminated or truncated

                if done:
                    break
                
                blending = info['blending_weights']
                current_snr = info['snr_db']

                # Categorize by SNR bin
                for bin_name, (low, high) in snr_bins.items():
                    if low <= current_snr < high:
                        usage_by_snr[bin_name]['ZF'].append(blending[0])
                        usage_by_snr[bin_name]['MMSE'].append(blending[1])
                        usage_by_snr[bin_name]['MRT'].append(blending[2])

        # Calculate and print results
        print("\nResults:")
        print("-" * 70)

        snr_analysis_results = {}

        for bin_name in ['Low (5-10 dB)', 'Medium (10-15 dB)', 'High (15-20 dB)']:
            usage = usage_by_snr[bin_name]

            if len(usage['ZF']) > 0:  # Make sure we have data
                zf_mean = np.mean(usage['ZF']) * 100
                mmse_mean = np.mean(usage['MMSE']) * 100
                mrt_mean = np.mean(usage['MRT']) * 100

                print(f"\n{bin_name}:")
                print(f"  ZF:   {zf_mean:5.1f}% (std: {np.std(usage['ZF'])*100:.1f}%)")
                print(f"  MMSE: {mmse_mean:5.1f}% (std: {np.std(usage['MMSE'])*100:.1f}%)")
                print(f"  MRT:  {mrt_mean:5.1f}% (std: {np.std(usage['MRT'])*100:.1f}%)")
                print(f"  Samples: {len(usage['ZF'])}")

                snr_analysis_results[bin_name] = {
                    'ZF': float(zf_mean),
                    'MMSE': float(mmse_mean),
                    'MRT': float(mrt_mean),
                    'samples': len(usage['ZF'])
                }
            else:
                print(f"\n{bin_name}: No samples collected")

        print("\n" + "="*70)

        return snr_analysis_results


  


def main():
    """Main ensemble training function"""
    print("\n" + "="*80)
    print("ENSEMBLE META-LEARNING MIMO BEAMFORMING")
    print("="*80)
    print("\nThis meta-learning system:")
    print("  - Learns from 5 conventional algorithms (ZF, MMSE, MRT, RZF, BD)")
    print("  - Discovers context-dependent algorithm blending strategies")
    print("  - Adapts to channel conditions dynamically")
    print("  - Optimizes power allocation simultaneously")
    print("\nMeasured baselines (META_ENV - Full MIMO, dynamic SNR):")
    print("  - Uniform Blend:  26.241 bits/s/Hz (best overall baseline)")
    print("  - Random Policy:  24.92 bits/s/Hz")
    print("  - Pure ZF:        34.043 bits/s/Hz (best single algorithm)")
    print("  - Pure MMSE:      34.827 bits/s/Hz")
    print("  - Pure RZF:       21.74 bits/s/Hz")
    print("  - Pure ZF:        21.45 bits/s/Hz")
    print("  - Pure MRT:       14.37 bits/s/Hz")

    print("\nKey insight: Uniform Blending beats all pure algorithms.")
    print("The agent must learn WHEN to use which algorithm to beat random.")
    print("\n" + "="*80 + "\n")
    
    config = EnsembleTrainingConfig()
    
    print(f"Training configuration:")
    print(f"  Total timesteps:  {config.total_timesteps:,}")
    print(f"  Expected time:    5-6 hours")
    print(f"  Target:           {config.target_sum_rate:.2f} bits/s/Hz (15% above MMSE)")
    print(f"  Action space:     9D (5 algorithm weights + 4 power allocation)")
    print(f"  Curriculum:       Exploration noise 0.30 → 0.15 → 0.05")
    print(f"  Early stopping:   Patience = {config.patience} evaluations")
    print(f"  Best models:      Top-{config.save_top_k} saved")
    print()
    
    response = input("Start ensemble training? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("Training cancelled.")
        return
    
    trainer = EnsembleTrainer(
        config=config,
        save_dir='drl_mimo_project/ensemble_results_MULTIPLICATIVE_INTELECT_ENHANCED_15_AFTER_C_CHECKPOINT_2026_BUGS_CORRECTED_V4_NEW_AGENT_FINAL_TESTINGS_5_11_2026_V7_CLAUDE_SAC'
    )
    
    final_metrics = trainer.train()
    
    
    return final_metrics


if __name__ == "__main__":
    final_metrics = main()