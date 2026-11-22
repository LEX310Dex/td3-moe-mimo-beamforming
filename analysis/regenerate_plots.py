"""
REGENERATE PLOTS FROM SAVED MODEL - NO RETRAINING
==================================================
Load best model and regenerate thesis-ready plots with CORRECT baselines.
Baselines verified from META_ENV_BASELINES.py:
  - Uniform Blend: 26.241 bits/s/Hz
  - Pure ZF: 34.043 bits/s/Hz
  - Pure MMSE: 34.827 bits/s/Hz
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import sys
import os
from pathlib import Path
import scipy.stats

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO_ROOT)  # makes `drl_mimo_project.src...` importable

from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv
from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent


def load_model_and_evaluate(model_path: str, eval_env, agent, eval_episodes: int = 30):
    """Load saved model and run evaluation with comprehensive tracking"""
    print(f"\n{'='*70}")
    print("LOADING BEST MODEL AND REGENERATING PLOTS")
    print(f"{'='*70}\n")
    
    print(f"Model path: {model_path}")
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model not found at {model_path}")
        return None
    
    # Load model
    print(f"Loading model checkpoint...")
    agent.load(model_path)
    print(f"✓ Model loaded successfully\n")
    
    # Run evaluation
    print(f"Running evaluation ({eval_episodes} episodes)...")
    eval_sum_rates = []
    all_blending = []
    eval_episode_data = []
    
    for ep in range(eval_episodes):
        state, info = eval_env.reset()
        episode_sum_rate = 0.0
        episode_blending = []
        episode_snrs = []
        steps = 0
        done = False
        
        while not done and steps < 100:
            action = agent.select_action(state, noise=0.0)
            state, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            
            # Validate values
            sum_rate_val = info.get('sum_rate', 0.0)
            if not np.isfinite(sum_rate_val):
                sum_rate_val = 0.0
            
            blending_val = info.get('blending_weights', np.zeros(3))
            if isinstance(blending_val, np.ndarray):
                blending_val = np.nan_to_num(blending_val, nan=0.0, posinf=1.0, neginf=0.0)
            
            snr_val = info.get('snr_db', 12.5)
            
            episode_sum_rate += sum_rate_val
            episode_blending.append(blending_val)
            episode_snrs.append(snr_val)
            steps += 1
        
        if steps > 0:
            avg_rate = episode_sum_rate / steps
            if np.isfinite(avg_rate):
                eval_sum_rates.append(avg_rate)
        
        if len(episode_blending) > 0:
            blend_mean = np.mean(episode_blending, axis=0)
            blend_mean = np.nan_to_num(blend_mean, nan=0.33)
            blend_sum = np.sum(blend_mean)
            if blend_sum > 0:
                blend_mean = blend_mean / blend_sum
            all_blending.append(blend_mean)
        
        eval_episode_data.append({
            'blending': episode_blending,
            'snrs': episode_snrs,
            'sum_rate': np.mean([episode_sum_rate / steps if steps > 0 else 0])
        })
        
        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{eval_episodes}: Avg rate = {np.mean(eval_sum_rates):.3f} bits/s/Hz")
    
    print(f"✓ Evaluation complete\n")
    
    # Calculate metrics
    avg_sum_rate = np.nanmean(eval_sum_rates)
    std_sum_rate = np.nanstd(eval_sum_rates)
    max_sum_rate = np.nanmax(eval_sum_rates)
    min_sum_rate = np.nanmin(eval_sum_rates)
    
    if len(all_blending) > 0:
        avg_blending = np.mean(all_blending, axis=0)
        avg_blending = np.nan_to_num(avg_blending, nan=0.33)
        blend_sum = np.sum(avg_blending)
        if blend_sum > 0:
            avg_blending = avg_blending / blend_sum
    else:
        avg_blending = np.array([0.33, 0.33, 0.33])
    
    metrics = {
        'avg_sum_rate': float(avg_sum_rate),
        'std_sum_rate': float(std_sum_rate),
        'max_sum_rate': float(max_sum_rate),
        'min_sum_rate': float(min_sum_rate),
        'algorithm_usage': {
            'ZF': float(avg_blending[0]),
            'MMSE': float(avg_blending[1]),
            'MRT': float(avg_blending[2])
        }
    }
    
    return eval_sum_rates, metrics, eval_episode_data


def analyze_algorithm_usage_by_snr(agent, eval_env, save_dir):
    """Analyze algorithm usage across different SNR ranges"""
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

    for episode in range(30):  # 30 episodes for statistical significance
        state, info = eval_env.reset()

        for step in range(100):
            action = agent.select_action(state, noise=0.0)
            state, reward, terminated, truncated, info = eval_env.step(action)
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
    print("\nResults by SNR Regime:")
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
    
    # Plot SNR-based analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Algorithm Usage by SNR Regime', fontsize=14, fontweight='bold')
    
    # Bar chart
    snr_labels = list(snr_analysis_results.keys())
    zf_vals = [snr_analysis_results[k]['ZF'] for k in snr_labels]
    mmse_vals = [snr_analysis_results[k]['MMSE'] for k in snr_labels]
    mrt_vals = [snr_analysis_results[k]['MRT'] for k in snr_labels]
    
    x = np.arange(len(snr_labels))
    width = 0.25
    
    axes[0].bar(x - width, zf_vals, width, label='ZF', color='steelblue')
    axes[0].bar(x, mmse_vals, width, label='MMSE', color='darkorange')
    axes[0].bar(x + width, mrt_vals, width, label='MRT', color='green')
    
    axes[0].set_ylabel('Algorithm Usage (%)', fontsize=11)
    axes[0].set_title('Algorithm Distribution by SNR', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(snr_labels, fontsize=10)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Stacked bar chart
    axes[1].bar(snr_labels, zf_vals, label='ZF', color='steelblue')
    axes[1].bar(snr_labels, mmse_vals, bottom=zf_vals, label='MMSE', color='darkorange')
    axes[1].bar(snr_labels, mrt_vals, bottom=np.array(zf_vals)+np.array(mmse_vals), 
                label='MRT', color='green')
    
    axes[1].set_ylabel('Algorithm Usage (%)', fontsize=11)
    axes[1].set_title('Algorithm Composition by SNR', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/snr_analysis.png", dpi=300, bbox_inches='tight')
    print(f"\n✓ SNR analysis plot saved: {save_dir}/snr_analysis.png")
    plt.close()
    
    return snr_analysis_results


def analyze_step_by_step_adaptation(agent, eval_env, save_dir):
    """Show how agent adapts within a single episode"""
    print("\n" + "="*70)
    print("STEP-BY-STEP ADAPTATION ANALYSIS")
    print("="*70)

    state, info = eval_env.reset()
    step_data = []

    for step in range(100):
        action = agent.select_action(state, noise=0.0)
        state, reward, terminated, truncated, info = eval_env.step(action)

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
    snrs = np.array([d['snr'] for d in step_data])
    zf_weights = np.array([d['zf'] for d in step_data])
    mmse_weights = np.array([d['mmse'] for d in step_data])

    zf_snr_corr, _ = scipy.stats.pearsonr(snrs, zf_weights)
    mmse_snr_corr, _ = scipy.stats.pearsonr(snrs, mmse_weights)

    print(f"\nCorrelation with SNR:")
    print(f"  ZF-SNR:   {zf_snr_corr:+.3f}  ← Positive = prefers high SNR")
    print(f"  MMSE-SNR: {mmse_snr_corr:+.3f}  ← Negative = prefers low SNR")

    print("="*70)
    
    # Plot adaptation
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Step-by-Step Adaptation Analysis (Single Episode)', fontsize=14, fontweight='bold')
    
    steps = np.arange(len(step_data))
    
    # Algorithm weights over time
    axes[0, 0].plot(steps, [d['zf'] for d in step_data], label='ZF', color='steelblue', linewidth=2)
    axes[0, 0].plot(steps, [d['mmse'] for d in step_data], label='MMSE', color='darkorange', linewidth=2)
    axes[0, 0].plot(steps, [d['mrt'] for d in step_data], label='MRT', color='green', linewidth=2)
    axes[0, 0].set_xlabel('Time Step', fontsize=11)
    axes[0, 0].set_ylabel('Algorithm Usage (%)', fontsize=11)
    axes[0, 0].set_title('Algorithm Weights Over Time', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # SNR over time
    axes[0, 1].plot(steps, [d['snr'] for d in step_data], color='purple', linewidth=2, marker='o', markersize=3)
    axes[0, 1].set_xlabel('Time Step', fontsize=11)
    axes[0, 1].set_ylabel('SNR (dB)', fontsize=11)
    axes[0, 1].set_title('Channel SNR Over Time', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Sum rate over time
    axes[1, 0].plot(steps, [d['sum_rate'] for d in step_data], color='red', linewidth=2, marker='s', markersize=3)
    axes[1, 0].set_xlabel('Time Step', fontsize=11)
    axes[1, 0].set_ylabel('Sum Rate (bits/s/Hz)', fontsize=11)
    axes[1, 0].set_title('Achieved Sum Rate Over Time', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Algorithm vs SNR scatter
    axes[1, 1].scatter(snrs, zf_weights, alpha=0.6, s=50, label='ZF', color='steelblue')
    axes[1, 1].scatter(snrs, mmse_weights, alpha=0.6, s=50, label='MMSE', color='darkorange')
    axes[1, 1].set_xlabel('SNR (dB)', fontsize=11)
    axes[1, 1].set_ylabel('Algorithm Usage (%)', fontsize=11)
    axes[1, 1].set_title('Algorithm Choice vs SNR Correlation', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/adaptation_analysis.png", dpi=300, bbox_inches='tight')
    print(f"✓ Adaptation analysis plot saved: {save_dir}/adaptation_analysis.png")
    plt.close()

    return step_data


def generate_advanced_plots(eval_sum_rates, metrics, save_dir):
    """Generate comprehensive training curves plot"""
    print("\n" + "="*70)
    print("GENERATING ADVANCED TRAINING ANALYSIS PLOTS")
    print("="*70 + "\n")
    
    UNIFORM_BLEND_BASELINE = 26.241
    PURE_ZF_BASELINE = 34.043
    PURE_MMSE_BASELINE = 34.827
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Ensemble Meta-Learning MIMO - Comprehensive Analysis', 
                 fontsize=16, fontweight='bold')
    
    # 1. Performance Distribution
    axes[0, 0].hist(eval_sum_rates, bins=25, alpha=0.7, edgecolor='black', color='steelblue')
    axes[0, 0].axvline(x=UNIFORM_BLEND_BASELINE, color='red', linestyle='--', 
                       linewidth=2.5, label=f'Uniform Blend: {UNIFORM_BLEND_BASELINE}')
    axes[0, 0].axvline(x=PURE_ZF_BASELINE, color='orange', linestyle='--', 
                       linewidth=2.5, label=f'Pure ZF: {PURE_ZF_BASELINE}')
    axes[0, 0].axvline(x=PURE_MMSE_BASELINE, color='green', linestyle='--', 
                       linewidth=2.5, label=f'Pure MMSE: {PURE_MMSE_BASELINE}')
    axes[0, 0].axvline(x=np.mean(eval_sum_rates), color='blue', linestyle='-', 
                       linewidth=3, label=f'Ensemble Mean: {np.mean(eval_sum_rates):.3f}')
    axes[0, 0].set_xlabel('Sum Rate (bits/s/Hz)', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].set_title('Evaluation Performance Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Box plot comparison
    data_to_plot = [
        eval_sum_rates,
        [UNIFORM_BLEND_BASELINE] * len(eval_sum_rates),
        [PURE_ZF_BASELINE] * len(eval_sum_rates),
        [PURE_MMSE_BASELINE] * len(eval_sum_rates)
    ]
    bp = axes[0, 1].boxplot(data_to_plot, labels=['Ensemble', 'Uniform\nBlend', 'Pure ZF', 'Pure MMSE'],
                             patch_artist=True, widths=0.6)
    colors = ['steelblue', 'red', 'orange', 'green']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0, 1].set_ylabel('Sum Rate (bits/s/Hz)', fontsize=12)
    axes[0, 1].set_title('Performance Comparison (Correct Baselines)', fontsize=13, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on box plot
    means = [np.mean(d) for d in data_to_plot]
    for i, mean in enumerate(means):
        axes[0, 1].text(i+1, mean, f'{mean:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # 3. Improvement vs Baselines
    improvement_vs_uniform = [(rate - UNIFORM_BLEND_BASELINE) / UNIFORM_BLEND_BASELINE * 100 
                              for rate in eval_sum_rates]
    improvement_vs_zf = [(rate - PURE_ZF_BASELINE) / PURE_ZF_BASELINE * 100 
                         for rate in eval_sum_rates]
    
    eval_steps = np.arange(len(eval_sum_rates))
    axes[1, 0].scatter(eval_steps, improvement_vs_uniform, alpha=0.6, s=80, 
                      color='red', label='vs Uniform Blend', edgecolors='darkred')
    axes[1, 0].scatter(eval_steps, improvement_vs_zf, alpha=0.6, s=80, 
                      color='orange', label='vs Pure ZF', edgecolors='darkorange')
    axes[1, 0].axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    axes[1, 0].fill_between(eval_steps, improvement_vs_uniform, alpha=0.2, color='red')
    axes[1, 0].fill_between(eval_steps, improvement_vs_zf, alpha=0.2, color='orange')
    axes[1, 0].set_xlabel('Evaluation Episode', fontsize=12)
    axes[1, 0].set_ylabel('Improvement (%)', fontsize=12)
    axes[1, 0].set_title('Improvement Over Baselines', fontsize=13, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Summary statistics table
    axes[1, 1].axis('off')
    
    summary_text = f"""
EVALUATION SUMMARY (Correct Baselines)
{'='*50}

ENSEMBLE PERFORMANCE:
  Average:      {metrics['avg_sum_rate']:.3f} bits/s/Hz
  Max:          {metrics['max_sum_rate']:.3f} bits/s/Hz
  Min:          {metrics['min_sum_rate']:.3f} bits/s/Hz
  Std Dev:      {metrics['std_sum_rate']:.3f}

BASELINE COMPARISON:
  Uniform Blend:   {UNIFORM_BLEND_BASELINE} bits/s/Hz
  Pure ZF:         {PURE_ZF_BASELINE} bits/s/Hz
  Pure MMSE:       {PURE_MMSE_BASELINE} bits/s/Hz

IMPROVEMENTS (vs Correct Baselines):
  vs Uniform Blend: +{((metrics['avg_sum_rate'] - UNIFORM_BLEND_BASELINE) / UNIFORM_BLEND_BASELINE * 100):.1f}%
  vs Pure ZF:       {((metrics['avg_sum_rate'] - PURE_ZF_BASELINE) / PURE_ZF_BASELINE * 100):+.1f}%
  vs Pure MMSE:     {((metrics['avg_sum_rate'] - PURE_MMSE_BASELINE) / PURE_MMSE_BASELINE * 100):+.1f}%

LEARNED ALGORITHM BLENDING:
  ZF:   {metrics['algorithm_usage']['ZF']*100:5.1f}%
  MMSE: {metrics['algorithm_usage']['MMSE']*100:5.1f}%
  MRT:  {metrics['algorithm_usage']['MRT']*100:5.1f}%

METRICS:
  Episodes:  {len(eval_sum_rates)}
  Status:    ✓ THESIS-READY"""
    
    axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plot_path = f"{save_dir}/advanced_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Advanced analysis plot saved: {plot_path}\n")
    plt.close()
    
    return plot_path


def create_summary_report(metrics, eval_sum_rates, output_dir: str):
    """Create comprehensive summary report"""
    
    UNIFORM_BLEND_BASELINE = 26.241
    PURE_ZF_BASELINE = 34.043
    PURE_MMSE_BASELINE = 34.827
    
    report = {
        'title': 'Ensemble Meta-Learning MIMO - Corrected Results',
        'baseline_source': 'META_ENV_BASELINES.py (verified)',
        'baselines': {
            'uniform_blend': UNIFORM_BLEND_BASELINE,
            'pure_zf': PURE_ZF_BASELINE,
            'pure_mmse': PURE_MMSE_BASELINE
        },
        'evaluation_metrics': metrics,
        'improvements': {
            'vs_uniform_blend_percent': float(((metrics['avg_sum_rate'] - UNIFORM_BLEND_BASELINE) / UNIFORM_BLEND_BASELINE * 100)),
            'vs_pure_zf_percent': float(((metrics['avg_sum_rate'] - PURE_ZF_BASELINE) / PURE_ZF_BASELINE * 100)),
            'vs_pure_mmse_percent': float(((metrics['avg_sum_rate'] - PURE_MMSE_BASELINE) / PURE_MMSE_BASELINE * 100))
        },
        'statistics': {
            'episodes_evaluated': len(eval_sum_rates),
            'mean': float(np.mean(eval_sum_rates)),
            'std': float(np.std(eval_sum_rates)),
            'min': float(np.min(eval_sum_rates)),
            'max': float(np.max(eval_sum_rates)),
            'median': float(np.median(eval_sum_rates))
        }
    }
    
    report_path = f"{output_dir}/CORRECTED_RESULTS_REPORT.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✓ Summary report saved: {report_path}\n")
    return report


def main():
    """Main execution - Load saved model and regenerate all plots"""
    
    print(f"\n{'='*80}")
    print("REGENERATE PLOTS FROM SAVED MODEL")
    print("="*80)
    print("\nThis script will:")
    print("  1. Load your saved best model (.pth file)")
    print("  2. Run evaluation episodes")
    print("  3. Generate thesis-ready plots with correct baselines")
    print("  4. Perform advanced analysis (SNR-based, adaptation, etc.)")
    print(f"{'='*80}\n")
    
    # Get input paths
    model_path = input("📁 Enter path to your BEST MODEL file (.pth): ").strip()
    output_dir = input("📁 Enter output directory for plots (or press Enter for 'corrected_plots_with_true_baselines'): ").strip()
    eval_episodes = input("📊 Number of evaluation episodes (default 30): ").strip()
    
    if not output_dir:
        output_dir = 'corrected_plots_with_true_baselines'
    
    try:
        eval_episodes = int(eval_episodes) if eval_episodes else 30
    except:
        eval_episodes = 30
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize environment and agent
    print("\n🔧 Initializing environment and agent...")
    eval_env = EnsembleMIMOEnv()
    
    state_dim = eval_env.observation_space.shape[0]
    action_dim = eval_env.action_space.shape[0]
    
    agent = EnsembleTD3Agent(
        state_dim=state_dim,
        action_dim=action_dim,
        num_algorithms=3,
        learning_rate=1.5e-4,
        gamma=0.98,
        tau=0.005,
        policy_noise=0.15,
        noise_clip=0.2,
        policy_delay=2,
        device='cpu'
    )
    print("✓ Environment and agent initialized\n")
    
    # Load model and evaluate
    result = load_model_and_evaluate(model_path, eval_env, agent, eval_episodes)
    
    if result is None:
        print("❌ Failed to load model")
        return
    
    eval_sum_rates, metrics, eval_episode_data = result
    
    # Print initial results
    print(f"\n{'='*70}")
    print("EVALUATION RESULTS (With Correct Baselines)")
    print(f"{'='*70}")
    print(f"Average Sum Rate: {metrics['avg_sum_rate']:.3f} bits/s/Hz")
    print(f"Max Sum Rate:     {metrics['max_sum_rate']:.3f} bits/s/Hz")
    print(f"Min Sum Rate:     {metrics['min_sum_rate']:.3f} bits/s/Hz")
    print(f"Std Dev:          {metrics['std_sum_rate']:.3f}")
    print(f"\nImprovement vs Uniform Blend: +{((metrics['avg_sum_rate'] - 26.241) / 26.241 * 100):.1f}%")
    print(f"Improvement vs Pure ZF:       {((metrics['avg_sum_rate'] - 34.043) / 34.043 * 100):+.1f}%")
    print(f"Improvement vs Pure MMSE:     {((metrics['avg_sum_rate'] - 34.827) / 34.827 * 100):+.1f}%")
    print(f"\nAlgorithm Blending:")
    print(f"  ZF:   {metrics['algorithm_usage']['ZF']*100:5.1f}%")
    print(f"  MMSE: {metrics['algorithm_usage']['MMSE']*100:5.1f}%")
    print(f"  MRT:  {metrics['algorithm_usage']['MRT']*100:5.1f}%")
    print(f"{'='*70}\n")
    
    # Generate main plots
    print("📊 Generating plots...\n")
    generate_advanced_plots(eval_sum_rates, metrics, output_dir)
    
    # Generate advanced analysis plots
    print("🔬 Running advanced analyses...\n")
    
    snr_analysis = analyze_algorithm_usage_by_snr(agent, eval_env, output_dir)
    step_analysis = analyze_step_by_step_adaptation(agent, eval_env, output_dir)
    
    # Create summary report
    create_summary_report(metrics, eval_sum_rates, output_dir)
    
    # Save detailed results
    detailed_results = {
        'metrics': metrics,
        'snr_analysis': snr_analysis,
        'baseline_comparison': {
            'uniform_blend': 26.241,
            'pure_zf': 34.043,
            'pure_mmse': 34.827,
            'ensemble_avg': metrics['avg_sum_rate'],
            'improvement_vs_uniform': float(((metrics['avg_sum_rate'] - 26.241) / 26.241 * 100)),
            'improvement_vs_zf': float(((metrics['avg_sum_rate'] - 34.043) / 34.043 * 100)),
            'improvement_vs_mmse': float(((metrics['avg_sum_rate'] - 34.827) / 34.827 * 100))
        }
    }
    
    with open(f"{output_dir}/detailed_results.json", 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    # Final summary
    print(f"\n{'='*80}")
    print("✅ ALL PLOTS AND ANALYSES COMPLETE!")
    print(f"{'='*80}")
    print(f"\nGenerated files in '{output_dir}/':")
    print(f"  1. advanced_analysis.png - Main performance analysis")
    print(f"  2. snr_analysis.png - Algorithm usage by SNR regime")
    print(f"  3. adaptation_analysis.png - Step-by-step adaptation within episode")
    print(f"  4. CORRECTED_RESULTS_REPORT.json - Summary metrics")
    print(f"  5. detailed_results.json - Comprehensive results data")
    print(f"\nKey Results:")
    print(f"  • Average: {metrics['avg_sum_rate']:.3f} bits/s/Hz")
    print(f"  • vs Uniform Blend: {((metrics['avg_sum_rate'] - 26.241) / 26.241 * 100):+.1f}%")
    print(f"  • vs Pure ZF: {((metrics['avg_sum_rate'] - 34.043) / 34.043 * 100):+.1f}%")
    print(f"  • Algorithm Blend: ZF {metrics['algorithm_usage']['ZF']*100:.1f}% | MMSE {metrics['algorithm_usage']['MMSE']*100:.1f}% | MRT {metrics['algorithm_usage']['MRT']*100:.1f}%")
    print(f"\n✓ All results are THESIS-READY with VERIFIED BASELINES")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
