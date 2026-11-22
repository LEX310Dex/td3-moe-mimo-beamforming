"""
DRL SWITCHING BEHAVIOR ANALYZER
================================
Standalone analysis of the contextual switching behavior of the final
chosen TD3-MoE model.

Unlike a static mixer (which outputs a FIXED blend), this model switches
near-discretely between ZF-dominant and MMSE-dominant precoding on a
per-step basis depending on the instantaneous channel state.

This script quantifies, under a reproducible seeded protocol:
  1. The global average blend (note: meaningless alone for a switcher)
  2. The SWITCHING behavior: % of steps ZF-dominant / MMSE-dominant / mixed
  3. The PER-SNR blend breakdown (Low / Med / High SNR regimes)
  4. The ZF-SNR correlation (should be positive: ZF rises with SNR)
  5. Per-step transition statistics (how often the dominant algo flips)

Output: console report + drl_switching_analysis.json for thesis tables.

Usage:
    python -m drl_mimo_project.src.environments.analyze_switching
"""

import random
import numpy as np
import sys
import os
import json

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO_ROOT)  # makes `drl_mimo_project.src...` importable

from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent
from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv


# ============================================================================
# CONFIG
# ============================================================================

SEED = 42
NUM_EPISODES = 20
EPISODE_LENGTH = 100
DOMINANCE_THRESHOLD = 0.8   # an algorithm is "dominant" if its weight > 0.8

# Path to the final chosen model
FINAL_MODEL_PATH = os.path.join(REPO_ROOT, 'models', 'best_ensemble_step_115000_rate_33.042.pth')


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

def set_global_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_agent(pth_path: str, env):
    """Load a trained TD3-MoE agent from a checkpoint."""
    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = EnsembleTD3Agent(
        state_dim=state_dim, action_dim=action_dim,
        num_algorithms=3, num_users=env.num_users,
        learning_rate=1.5e-4
    )
    ckpt = torch.load(pth_path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict):
        if 'actor_state_dict' in ckpt:
            agent.actor.load_state_dict(ckpt['actor_state_dict'])
        elif 'actor' in ckpt:
            agent.actor.load_state_dict(ckpt['actor'])
        else:
            agent.actor.load_state_dict(ckpt)
    else:
        agent.actor.load_state_dict(ckpt)
    agent.actor.eval()
    return agent


# ============================================================================
# DATA COLLECTION
# ============================================================================

def collect_trajectory(agent, env, num_episodes: int, episode_length: int):
    """
    Run the agent and collect, per step:
      - the instantaneous SNR
      - the blend weights [ZF, MMSE, MRT]
      - the sum rate achieved
    All under a fixed seed protocol (episode k uses seed SEED + k).
    """
    snrs, blends, rates = [], [], []

    for ep in range(num_episodes):
        set_global_seed(SEED + ep)
        obs, _ = env.reset()

        for _ in range(episode_length):
            st = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                action, _ = agent.actor(st, temperature=0.0)
            a = action.cpu().numpy().flatten()

            blend = a[:3] / (a[:3].sum() + 1e-10)
            power = a[3:] / (a[3:].sum() + 1e-10)

            snr = float(env.snr_db) if hasattr(env, 'snr_db') else np.nan
            snrs.append(snr)
            blends.append(blend)

            obs, _, term, trunc, info = env.step(np.concatenate([blend, power]))
            rates.append(info.get('sum_rate', np.nan))

            if term or trunc:
                break

    return np.array(snrs), np.array(blends), np.array(rates)


# ============================================================================
# ANALYSIS
# ============================================================================

def analyze(snrs, blends, rates):
    """Compute all switching metrics from the collected trajectory."""
    report = {}

    # --- 1. Global average blend ---
    report['global_blend'] = {
        'ZF':   float(blends[:, 0].mean()),
        'MMSE': float(blends[:, 1].mean()),
        'MRT':  float(blends[:, 2].mean()),
    }

    # --- 2. Switching behavior ---
    zf_dom   = float((blends[:, 0] > DOMINANCE_THRESHOLD).mean())
    mmse_dom = float((blends[:, 1] > DOMINANCE_THRESHOLD).mean())
    mrt_dom  = float((blends[:, 2] > DOMINANCE_THRESHOLD).mean())
    mixed    = float(1.0 - zf_dom - mmse_dom - mrt_dom)
    report['switching'] = {
        'zf_dominant':   zf_dom,
        'mmse_dominant': mmse_dom,
        'mrt_dominant':  mrt_dom,
        'mixed':         mixed,
        'threshold':     DOMINANCE_THRESHOLD,
    }

    # --- 3. Per-step transition rate (how often dominant algo flips) ---
    dominant_algo = np.argmax(blends, axis=1)   # 0=ZF, 1=MMSE, 2=MRT
    flips = np.sum(dominant_algo[1:] != dominant_algo[:-1])
    report['transition_rate'] = float(flips / max(len(dominant_algo) - 1, 1))

    # --- 4. Per-SNR blend breakdown ---
    bins = [(5, 10, 'Low'), (10, 15, 'Med'), (15, 21, 'High')]
    per_snr = {}
    for lo, hi, label in bins:
        m = (snrs >= lo) & (snrs < hi)
        if m.sum() > 0:
            per_snr[label] = {
                'snr_range':  f"{lo}-{hi} dB",
                'ZF':         float(blends[m, 0].mean()),
                'MMSE':       float(blends[m, 1].mean()),
                'MRT':        float(blends[m, 2].mean()),
                'avg_rate':   float(rates[m].mean()),
                'samples':    int(m.sum()),
                'zf_dominant_pct':   float((blends[m, 0] > DOMINANCE_THRESHOLD).mean()),
                'mmse_dominant_pct': float((blends[m, 1] > DOMINANCE_THRESHOLD).mean()),
            }
    report['per_snr'] = per_snr

    # --- 5. ZF-SNR correlation ---
    if blends[:, 0].std() > 1e-3 and np.isfinite(snrs).all():
        report['zf_snr_correlation']   = float(np.corrcoef(snrs, blends[:, 0])[0, 1])
        report['mmse_snr_correlation'] = float(np.corrcoef(snrs, blends[:, 1])[0, 1])
    else:
        report['zf_snr_correlation']   = None
        report['mmse_snr_correlation'] = None

    # --- 6. Overall stats ---
    report['overall'] = {
        'mean_rate':       float(rates.mean()),
        'std_rate':        float(rates.std()),
        'total_steps':     int(len(snrs)),
        'num_episodes':    NUM_EPISODES,
        'episode_length':  EPISODE_LENGTH,
    }

    return report


# ============================================================================
# REPORTING
# ============================================================================

def print_report(report):
    print("\n" + "=" * 72)
    print("DRL SWITCHING BEHAVIOR ANALYSIS  (seeded, reproducible)")
    print("=" * 72)
    print(f"  Seed: {SEED}  |  Episodes: {NUM_EPISODES} x {EPISODE_LENGTH} steps"
          f"  |  Total steps: {report['overall']['total_steps']}")

    g = report['global_blend']
    print("\n--- 1. GLOBAL AVERAGE BLEND ---")
    print(f"  ZF {g['ZF']:.1%}  /  MMSE {g['MMSE']:.1%}  /  MRT {g['MRT']:.1%}")
    print("  (NOTE: a global average is not meaningful alone for a switching")
    print("   policy — see the switching behavior below.)")

    s = report['switching']
    print("\n--- 2. SWITCHING BEHAVIOR ---")
    print(f"  Threshold for 'dominant': weight > {s['threshold']:.0%}")
    print(f"  Steps ZF-dominant:   {s['zf_dominant']:.1%}")
    print(f"  Steps MMSE-dominant: {s['mmse_dominant']:.1%}")
    print(f"  Steps MRT-dominant:  {s['mrt_dominant']:.1%}")
    print(f"  Steps mixed:         {s['mixed']:.1%}")

    print("\n--- 3. PER-STEP TRANSITION RATE ---")
    print(f"  Dominant algorithm flips on {report['transition_rate']:.1%} "
          f"of consecutive steps")

    print("\n--- 4. PER-SNR BLEND BREAKDOWN ---")
    for label in ['Low', 'Med', 'High']:
        if label in report['per_snr']:
            r = report['per_snr'][label]
            print(f"  {label:4s} ({r['snr_range']:>9s}): "
                  f"ZF {r['ZF']:.1%} / MMSE {r['MMSE']:.1%} / MRT {r['MRT']:.1%}"
                  f"   rate={r['avg_rate']:.2f}  (n={r['samples']})")
            print(f"        of which: ZF-dominant {r['zf_dominant_pct']:.0%}, "
                  f"MMSE-dominant {r['mmse_dominant_pct']:.0%}")

    print("\n--- 5. SNR CORRELATION ---")
    czf   = report['zf_snr_correlation']
    cmmse = report['mmse_snr_correlation']
    if czf is not None:
        tag = "theory-consistent (ZF rises with SNR)" if czf > 0 else "INVERSE — check"
        print(f"  ZF-SNR correlation:   {czf:+.3f}   ({tag})")
        print(f"  MMSE-SNR correlation: {cmmse:+.3f}")
    else:
        print("  Correlation not computable (blend variance too low).")

    o = report['overall']
    print("\n--- 6. OVERALL ---")
    print(f"  Mean sum rate: {o['mean_rate']:.3f} +/- {o['std_rate']:.3f} bits/s/Hz")

    print("\n" + "=" * 72)
    print("INTERPRETATION")
    print("=" * 72)
    zf_d, mmse_d, mix = s['zf_dominant'], s['mmse_dominant'], s['mixed']
    if (zf_d + mmse_d) > 0.6:
        print("  The model behaves as a NEAR-BINARY CONTEXTUAL SWITCHER:")
        print(f"  it commits to a near-pure algorithm on {zf_d + mmse_d:.0%} of steps,")
        print("  selecting per-step based on the instantaneous channel state.")
        print("  This is genuine context-aware routing — NOT a static blend.")
    else:
        print("  The model produces graded blends rather than discrete switching.")
    print("=" * 72)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 72)
    print("DRL SWITCHING ANALYZER")
    print("=" * 72)
    print(f"  Model: {os.path.basename(FINAL_MODEL_PATH)}")

    set_global_seed(SEED)
    env = EnsembleMIMOEnv()
    agent = load_agent(FINAL_MODEL_PATH, env)

    print(f"  Collecting trajectory: {NUM_EPISODES} episodes x "
          f"{EPISODE_LENGTH} steps (seeded)...")
    snrs, blends, rates = collect_trajectory(agent, env, NUM_EPISODES, EPISODE_LENGTH)

    report = analyze(snrs, blends, rates)
    print_report(report)

    report['model_path'] = FINAL_MODEL_PATH
    report['seed'] = SEED
    with open('drl_switching_analysis.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print("\nSaved: drl_switching_analysis.json")


if __name__ == "__main__":
    main()