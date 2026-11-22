"""
META_ENV BASELINE TESTER — MULTI-SEED ROBUST BENCHMARK
=======================================================
Tests baselines + all 3 candidate DRL models across MULTIPLE seeds.
Aggregates results to find the model that's consistently best,
not just lucky on one channel realization.

Final verdict: average performance + win-rate across N seeds.
"""

import random
import numpy as np
import sys
import os
import json
from typing import Dict, List

import torch
from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO_ROOT)  # makes `drl_mimo_project.src...` importable


# ============================================================================
# REPRODUCIBILITY HELPERS
# ============================================================================

def set_global_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# ============================================================================
# CONFIG
# ============================================================================

# Number of independent base seeds to test. Each base seed defines a different
# "channel universe". 10 seeds × 20 episodes each = 200 channel realizations total.
NUM_BASE_SEEDS = 10
EPISODES_PER_SEED = 20
EPISODE_LENGTH = 100

# Candidate models to test
# Checkpoints are not distributed; place them in models/ (see models/README.md).
CANDIDATE_MODELS = {
    'Model_#1_step115K_a':  os.path.join(REPO_ROOT, 'models', 'best_ensemble_step_115000_rate_33.877.pth'),
    'Model_#2_step70K':     os.path.join(REPO_ROOT, 'models', 'best_ensemble_step_70000_rate_33.023.pth'),
    'Model_#3_step115K_b':  os.path.join(REPO_ROOT, 'models', 'best_ensemble_step_115000_rate_33.042.pth'),
}


# ============================================================================
# TESTER
# ============================================================================

from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv


class MultiSeedBenchmark:
    """Robust multi-seed benchmark for baselines + DRL candidates."""

    def __init__(self):
        set_global_seed(42)  # initial seed for env construction
        self.env = EnsembleMIMOEnv()
        print("Multi-Seed Benchmark Initialized")
        print(f"  SNR Range: {self.env.snr_db_min}-{self.env.snr_db_max} dB")
        print(f"  Algorithms: {', '.join(self.env.algorithm_names)}")

    # --- baseline (fixed blend) ---
    def evaluate_fixed_blend(self, blending_weights, base_seed: int,
                              num_episodes: int, episode_length: int):
        episode_rates = []
        episode_fairness = []
        for ep in range(num_episodes):
            set_global_seed(base_seed * 10000 + ep)
            obs, _ = self.env.reset()
            ep_rates, ep_fair = [], []
            for _ in range(episode_length):
                power_allocation = np.ones(self.env.num_users) / self.env.num_users
                action = np.concatenate([blending_weights, power_allocation])
                obs, _, term, trunc, info = self.env.step(action)
                ep_rates.append(info['sum_rate'])
                ep_fair.append(info['fairness'])
                if term or trunc: break
            episode_rates.append(np.mean(ep_rates))
            episode_fairness.append(np.mean(ep_fair))
        return {
            'avg_sum_rate': float(np.mean(episode_rates)),
            'std_sum_rate': float(np.std(episode_rates)),
            'avg_fairness': float(np.mean(episode_fairness)),
            'episode_rates': episode_rates,
        }

    # --- DRL model ---
    def evaluate_drl_model(self, pth_path: str, base_seed: int,
                            num_episodes: int, episode_length: int):
        state_dim  = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.shape[0]
        agent = EnsembleTD3Agent(
            state_dim=state_dim, action_dim=action_dim,
            num_algorithms=3, num_users=self.env.num_users,
            learning_rate=1.5e-4
        )
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict):
            if 'actor_state_dict' in checkpoint:
                agent.actor.load_state_dict(checkpoint['actor_state_dict'])
            elif 'actor' in checkpoint:
                agent.actor.load_state_dict(checkpoint['actor'])
            else:
                agent.actor.load_state_dict(checkpoint)
        else:
            agent.actor.load_state_dict(checkpoint)
        agent.actor.eval()

        episode_rates, episode_fairness, all_blends = [], [], []
        for ep in range(num_episodes):
            set_global_seed(base_seed * 10000 + ep)
            obs, _ = self.env.reset()
            ep_rates, ep_fair = [], []
            for _ in range(episode_length):
                state_tensor = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    action, _ = agent.actor(state_tensor, temperature=0.0)
                action = action.cpu().numpy().flatten()
                blend = action[:3] / (action[:3].sum() + 1e-10)
                power = action[3:] / (action[3:].sum() + 1e-10)
                action_norm = np.concatenate([blend, power])
                all_blends.append(blend)
                obs, _, term, trunc, info = self.env.step(action_norm)
                ep_rates.append(info['sum_rate'])
                ep_fair.append(info['fairness'])
                if term or trunc: break
            episode_rates.append(np.mean(ep_rates))
            episode_fairness.append(np.mean(ep_fair))

        all_blends = np.array(all_blends)
        return {
            'avg_sum_rate': float(np.mean(episode_rates)),
            'std_sum_rate': float(np.std(episode_rates)),
            'avg_fairness': float(np.mean(episode_fairness)),
            'episode_rates': episode_rates,
            'avg_blend': {
                'ZF':   float(np.mean(all_blends[:, 0])),
                'MMSE': float(np.mean(all_blends[:, 1])),
                'MRT':  float(np.mean(all_blends[:, 2])),
            }
        }

    # --- run all strategies for a given seed ---
    def run_one_seed(self, base_seed: int, candidate_models: Dict[str, str]):
        baselines = {
            'Pure ZF':       np.array([1.0, 0.0, 0.0]),
            'Pure MMSE':     np.array([0.0, 1.0, 0.0]),
            'Pure MRT':      np.array([0.0, 0.0, 1.0]),
            'Uniform Blend': np.array([1/3, 1/3, 1/3]),
            'MMSE-Heavy':    np.array([0.5, 0.4, 0.1]),
            'ZF-Heavy':      np.array([0.4, 0.5, 0.1]),
            'MRT-Heavy':     np.array([0.1, 0.4, 0.5]),
        }
        results = {}
        for name, w in baselines.items():
            results[name] = self.evaluate_fixed_blend(w, base_seed,
                                                      EPISODES_PER_SEED, EPISODE_LENGTH)
        for label, path in candidate_models.items():
            results[label] = self.evaluate_drl_model(path, base_seed,
                                                     EPISODES_PER_SEED, EPISODE_LENGTH)
        return results


# ============================================================================
# AGGREGATION & REPORTING
# ============================================================================

def aggregate_across_seeds(per_seed_results: List[Dict[str, dict]],
                            candidate_labels: List[str]):
    """Compute per-strategy stats across all seeds + head-to-head comparisons."""
    strategy_names = list(per_seed_results[0].keys())
    aggregated = {}
    for s in strategy_names:
        rates = [run[s]['avg_sum_rate']    for run in per_seed_results]
        fair  = [run[s]['avg_fairness']    for run in per_seed_results]
        aggregated[s] = {
            'mean_rate': float(np.mean(rates)),
            'std_rate':  float(np.std(rates)),
            'min_rate':  float(np.min(rates)),
            'max_rate':  float(np.max(rates)),
            'mean_fairness': float(np.mean(fair)),
            'per_seed_rates': rates,
        }

    # Head-to-head between candidate models — how often is each one best?
    if len(candidate_labels) >= 2:
        win_count = {label: 0 for label in candidate_labels}
        for run in per_seed_results:
            best = max(candidate_labels, key=lambda L: run[L]['avg_sum_rate'])
            win_count[best] += 1
        aggregated['_head_to_head_wins'] = win_count

    # How often does each model beat each baseline?
    baseline_names = [s for s in strategy_names if s not in candidate_labels]
    beats = {label: {b: 0 for b in baseline_names} for label in candidate_labels}
    for run in per_seed_results:
        for label in candidate_labels:
            for b in baseline_names:
                if run[label]['avg_sum_rate'] > run[b]['avg_sum_rate']:
                    beats[label][b] += 1
    aggregated['_beats_baseline_count'] = beats
    aggregated['_total_seeds'] = len(per_seed_results)

    return aggregated


def print_summary(aggregated, candidate_labels):
    total_seeds = aggregated['_total_seeds']
    head_to_head = aggregated.get('_head_to_head_wins', {})
    beats = aggregated['_beats_baseline_count']

    print("\n" + "="*90)
    print(f"AGGREGATED RESULTS ACROSS {total_seeds} INDEPENDENT SEEDS")
    print(f"({total_seeds} × {EPISODES_PER_SEED} = {total_seeds*EPISODES_PER_SEED} channel realizations per strategy)")
    print("="*90)

    # Rank all strategies by mean rate across seeds
    items = [(k, v) for k, v in aggregated.items() if not k.startswith('_')]
    items.sort(key=lambda x: -x[1]['mean_rate'])
    print(f"\n{'Strategy':<25} {'Mean Rate':>12} {'Std (seeds)':>12} {'Min':>8} {'Max':>8} {'Fair':>8}")
    print("-"*90)
    for name, r in items:
        marker = "  ← CANDIDATE" if name in candidate_labels else ""
        print(f"{name:<25} {r['mean_rate']:>10.3f}    {r['std_rate']:>10.3f}    "
              f"{r['min_rate']:>6.2f}  {r['max_rate']:>6.2f}  {r['mean_fairness']:>6.3f}{marker}")

    if head_to_head:
        print("\n" + "="*90)
        print(f"HEAD-TO-HEAD WINS (out of {total_seeds} seeds)")
        print("="*90)
        sorted_h2h = sorted(head_to_head.items(), key=lambda x: -x[1])
        for label, wins in sorted_h2h:
            pct = wins / total_seeds * 100
            print(f"  {label:<28}: won {wins:>2}/{total_seeds} seeds  ({pct:.0f}%)")

    print("\n" + "="*90)
    print(f"HOW OFTEN EACH CANDIDATE BEATS EACH BASELINE")
    print("="*90)
    baseline_names = list(next(iter(beats.values())).keys())
    print(f"{'Candidate':<25} " + "  ".join(f"{b[:10]:>10}" for b in baseline_names))
    print("-"*90)
    for label in candidate_labels:
        cells = [f"{beats[label][b]:>2}/{total_seeds}" for b in baseline_names]
        print(f"{label:<25} " + "  ".join(f"{c:>10}" for c in cells))

    # Final verdict
    if head_to_head:
        winner = max(head_to_head.items(), key=lambda x: x[1])
        print("\n" + "="*90)
        print(f"🏆 FINAL VERDICT")
        print("="*90)
        print(f"  Best candidate by head-to-head wins: {winner[0]}  ({winner[1]}/{total_seeds} seeds)")
        winner_stats = aggregated[winner[0]]
        print(f"  Mean rate across seeds:   {winner_stats['mean_rate']:.3f} ± {winner_stats['std_rate']:.3f} bits/s/Hz")
        print(f"  Range:                    [{winner_stats['min_rate']:.2f}, {winner_stats['max_rate']:.2f}]")
        print(f"  Mean fairness:            {winner_stats['mean_fairness']:.3f}")

        pure_mmse = aggregated['Pure MMSE']
        pure_zf   = aggregated['Pure ZF']
        uniform   = aggregated['Uniform Blend']

        gap_mmse = (winner_stats['mean_rate'] - pure_mmse['mean_rate']) / pure_mmse['mean_rate'] * 100
        gap_zf   = (winner_stats['mean_rate'] - pure_zf['mean_rate']) / pure_zf['mean_rate'] * 100
        gap_uni  = (winner_stats['mean_rate'] - uniform['mean_rate']) / uniform['mean_rate'] * 100

        print(f"\n  vs Pure MMSE: {gap_mmse:+.2f}%  (MMSE = {pure_mmse['mean_rate']:.3f})")
        print(f"  vs Pure ZF:   {gap_zf:+.2f}%  (ZF   = {pure_zf['mean_rate']:.3f})")
        print(f"  vs Uniform:   {gap_uni:+.2f}%  (Uniform = {uniform['mean_rate']:.3f})")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("="*90)
    print(f"MULTI-SEED ROBUST BENCHMARK — {NUM_BASE_SEEDS} independent channel universes")
    print(f"  Each universe = {EPISODES_PER_SEED} episodes × {EPISODE_LENGTH} steps")
    print(f"  Total channel realizations per strategy = {NUM_BASE_SEEDS * EPISODES_PER_SEED}")
    print("="*90)

    benchmark = MultiSeedBenchmark()
    candidate_labels = list(CANDIDATE_MODELS.keys())

    per_seed_results = []
    base_seeds = list(range(1, NUM_BASE_SEEDS + 1))

    for idx, base_seed in enumerate(base_seeds, 1):
        print(f"\n{'─'*90}")
        print(f"SEED UNIVERSE {idx}/{NUM_BASE_SEEDS}  (base_seed={base_seed})")
        print(f"{'─'*90}")
        run = benchmark.run_one_seed(base_seed, CANDIDATE_MODELS)
        per_seed_results.append(run)

        # Per-seed mini summary
        print(f"  Strategies tested. Top 3 this seed:")
        sorted_run = sorted(run.items(), key=lambda x: -x[1]['avg_sum_rate'])[:3]
        for n, r in sorted_run:
            print(f"    {n:<25} → {r['avg_sum_rate']:.3f} ± {r['std_sum_rate']:.3f}")

    # Aggregate
    aggregated = aggregate_across_seeds(per_seed_results, candidate_labels)
    print_summary(aggregated, candidate_labels)

    # Save full results
    output = {
        'config': {
            'num_base_seeds': NUM_BASE_SEEDS,
            'episodes_per_seed': EPISODES_PER_SEED,
            'episode_length': EPISODE_LENGTH,
            'total_channel_realizations': NUM_BASE_SEEDS * EPISODES_PER_SEED,
            'candidates': CANDIDATE_MODELS,
        },
        'aggregated': aggregated,
        'per_seed_raw': [
            {name: {k: v for k, v in r.items() if k != 'episode_rates'}
             for name, r in run.items()}
            for run in per_seed_results
        ],
    }

    with open('thesis_final_benchmark_multiseed.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n📋 Full results saved: thesis_final_benchmark_multiseed.json")


if __name__ == "__main__":
    main()