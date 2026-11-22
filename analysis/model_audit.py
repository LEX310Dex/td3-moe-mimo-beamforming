"""
MODEL TRUST AUDIT v2 — PERFORMANCE-BASED
=========================================
For each saved .pth model:
  1. Load it into the CURRENT code (current architecture is ground truth)
  2. Evaluate in CURRENT META_ENV across all SNR ranges
  3. Measure: avg rate, per-SNR blending behavior, expert specialization
  4. Compare to CURRENT baselines (Pure ZF, Pure MMSE)
  5. Compare to its OWN JSON claims (just for cross-check, not for verdict)

Verdict logic (PERFORMANCE-FIRST, not JSON-first):
  ✅ EXCELLENT      : within 5% of best baseline AND shows SNR-correct routing
  ✅ GOOD           : within 10% of best baseline
  ⚠️  MEDIOCRE      : 10-25% below best baseline
  ❌ POOR           : >25% below best baseline
  💀 BROKEN         : won't load/evaluate

Notes flagged separately:
  - JSON state_dim/action_dim mismatch (just informational)
  - Self-consistency: measured vs claimed (within run)
"""

import os
import sys
import json
import glob
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO_ROOT)  # makes `drl_mimo_project.src...` importable

from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv
from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent


# ============================================================================
# DISCOVERY
# ============================================================================

def find_all_model_runs(base_dir: str = "drl_mimo_project/ensemble_results_ALL"):
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(base_dir, "ensemble_results_*"))):
        models_dir   = os.path.join(run_dir, "models")
        results_file = os.path.join(run_dir, "final_results.json")
        if os.path.isdir(models_dir):
            pth_files = sorted(glob.glob(os.path.join(models_dir, "*.pth")))
            if pth_files:
                runs.append({
                    'run_dir': run_dir,
                    'run_name': os.path.basename(run_dir),
                    'pth_files': pth_files,
                    'results_file': results_file if os.path.exists(results_file) else None
                })
    return runs


def parse_final_results(json_path):
    if json_path is None or not os.path.exists(json_path):
        return None
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        return {
            'state_dim':        data.get('config', {}).get('state_dim'),
            'action_dim':       data.get('config', {}).get('action_dim'),
            'total_timesteps':  data.get('config', {}).get('total_timesteps'),
            'claimed_avg':      data.get('final_metrics', {}).get('avg_sum_rate'),
            'claimed_max':      data.get('final_metrics', {}).get('max_sum_rate'),
            'claimed_blend':    data.get('final_metrics', {}).get('algorithm_usage'),
            'best_model_rate':  data.get('best_model', {}).get('sum_rate'),
            'best_model_step':  data.get('best_model', {}).get('step'),
            'claimed_fairness': data.get('final_metrics', {}).get('fairness'),
        }
    except Exception as e:
        return {'error': str(e)}


def extract_rate_from_filename(pth_path):
    name = os.path.basename(pth_path)
    if 'rate_' in name:
        try:
            return float(name.split('rate_')[1].replace('.pth', ''))
        except:
            return None
    return None


# ============================================================================
# BASELINES — measured ONCE up front
# ============================================================================

def measure_current_baselines(num_episodes: int = 15):
    print("Measuring current baselines (Pure ZF, MMSE, MRT, Uniform)...")
    env = EnsembleMIMOEnv()
    strategies = {
        'Pure ZF':       np.array([1.0, 0.0, 0.0]),
        'Pure MMSE':     np.array([0.0, 1.0, 0.0]),
        'Pure MRT':      np.array([0.0, 0.0, 1.0]),
        'Uniform Blend': np.array([1/3, 1/3, 1/3]),
    }
    power_eq = np.ones(env.num_users) / env.num_users
    results = {}
    for name, blend in strategies.items():
        action = np.concatenate([blend, power_eq])
        ep_rates = []
        for _ in range(num_episodes):
            obs, _ = env.reset()
            step_rates = []
            for _ in range(100):
                obs, _, term, trunc, info = env.step(action)
                step_rates.append(info.get('sum_rate', 0.0))
                if term or trunc:
                    break
            ep_rates.append(np.mean(step_rates))
        results[name] = float(np.mean(ep_rates))
        print(f"  {name:15s}: {results[name]:.3f} bits/s/Hz")
    return results


# ============================================================================
# DETAILED MODEL EVALUATION
# ============================================================================

def evaluate_pth_detailed(pth_path: str, num_episodes: int = 12, episode_length: int = 100):
    """Loads + evaluates one .pth, returns full performance profile."""
    result = {
        'pth_name': os.path.basename(pth_path),
        'loaded': False, 'evaluated': False, 'error': None,
        'state_dim_actual': None, 'action_dim_actual': None,
        'measured_rate': None, 'measured_std': None, 'measured_max': None,
        'measured_blend': None, 'measured_fairness': None,
        'per_snr_blend': None,        # {snr: {ZF: x, MMSE: y, MRT: z}}
        'per_snr_rate':  None,        # {snr: rate}
        'expert_specialized': None,   # bool: low→MMSE, high→ZF
        'snr_correlation_zf': None,   # +ve = prefers high SNR (correct theory)
    }

    env = EnsembleMIMOEnv()
    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    result['state_dim_actual']  = state_dim
    result['action_dim_actual'] = action_dim

    try:
        agent = EnsembleTD3Agent(
            state_dim=state_dim, action_dim=action_dim,
            num_algorithms=3, num_users=env.num_users,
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
        result['loaded'] = True
    except Exception as e:
        result['error'] = f"LOAD: {type(e).__name__}: {str(e)[:200]}"
        return result

    try:
        episode_rates, episode_fairness = [], []
        all_blends, all_snrs, all_rates = [], [], []

        for ep in range(num_episodes):
            obs, _ = env.reset()
            ep_rates, ep_fairness = [], []
            for _ in range(episode_length):
                state_tensor = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    action, _ = agent.actor(state_tensor, temperature=0.0)
                action = action.cpu().numpy().flatten()
                blend = action[:3] / (action[:3].sum() + 1e-10)
                power = action[3:] / (action[3:].sum() + 1e-10)
                action_norm = np.concatenate([blend, power])

                current_snr = float(env.snr_db) if hasattr(env, 'snr_db') else 12.5
                all_blends.append(blend)
                all_snrs.append(current_snr)

                obs, _, term, trunc, info = env.step(action_norm)
                sr = info.get('sum_rate', 0.0)
                fa = info.get('fairness', 0.0)
                ep_rates.append(sr); ep_fairness.append(fa); all_rates.append(sr)
                if term or trunc: break

            if ep_rates:
                episode_rates.append(np.mean(ep_rates))
                episode_fairness.append(np.mean(ep_fairness))

        if not episode_rates:
            result['error'] = "EVAL: no episode data"
            return result

        all_blends = np.array(all_blends)
        all_snrs   = np.array(all_snrs)
        all_rates  = np.array(all_rates)

        result['measured_rate']     = float(np.mean(episode_rates))
        result['measured_std']      = float(np.std(episode_rates))
        result['measured_max']      = float(np.max(episode_rates))
        result['measured_fairness'] = float(np.mean(episode_fairness))
        result['measured_blend']    = {
            'ZF':   float(np.mean(all_blends[:, 0])),
            'MMSE': float(np.mean(all_blends[:, 1])),
            'MRT':  float(np.mean(all_blends[:, 2]))
        }

        # Per-SNR analysis
        bins = [(5, 10, 'Low'), (10, 15, 'Med'), (15, 21, 'High')]
        per_snr_blend, per_snr_rate = {}, {}
        for lo, hi, label in bins:
            mask = (all_snrs >= lo) & (all_snrs < hi)
            if mask.sum() > 5:
                per_snr_blend[label] = {
                    'ZF':   float(all_blends[mask, 0].mean()),
                    'MMSE': float(all_blends[mask, 1].mean()),
                    'MRT':  float(all_blends[mask, 2].mean()),
                    'samples': int(mask.sum())
                }
                per_snr_rate[label] = float(all_rates[mask].mean())
        result['per_snr_blend'] = per_snr_blend
        result['per_snr_rate']  = per_snr_rate

        # Expert specialization check
        if 'Low' in per_snr_blend and 'High' in per_snr_blend:
            low_mmse  = per_snr_blend['Low']['MMSE']
            high_zf   = per_snr_blend['High']['ZF']
            result['expert_specialized'] = (low_mmse > 0.40) and (high_zf > 0.40)

        # SNR correlation with ZF
        if len(all_snrs) > 10 and all_blends[:, 0].std() > 0.01:
            result['snr_correlation_zf'] = float(np.corrcoef(all_snrs, all_blends[:, 0])[0, 1])

        result['evaluated'] = True
    except Exception as e:
        result['error'] = f"EVAL: {type(e).__name__}: {str(e)[:200]}"

    return result


# ============================================================================
# PERFORMANCE-BASED VERDICT
# ============================================================================

def assign_verdict(measured_rate, baselines, expert_specialized, snr_corr_zf):
    """
    Verdict based purely on real performance in current env.
    JSON mismatches are informational only.
    """
    if measured_rate is None:
        return 'BROKEN', 'Could not evaluate'

    best_baseline = max(baselines['Pure ZF'], baselines['Pure MMSE'])
    deficit_pct = (best_baseline - measured_rate) / best_baseline * 100

    snr_aware = (snr_corr_zf is not None and snr_corr_zf > 0.05) or expert_specialized

    if deficit_pct <= 5.0 and snr_aware:
        return 'EXCELLENT', f'within {deficit_pct:.1f}% of best baseline + SNR-aware routing'
    elif deficit_pct <= 5.0:
        return 'EXCELLENT (static)', f'within {deficit_pct:.1f}% of best baseline (but no SNR adaptation)'
    elif deficit_pct <= 10.0 and snr_aware:
        return 'GOOD', f'{deficit_pct:.1f}% below best baseline + SNR-aware'
    elif deficit_pct <= 10.0:
        return 'GOOD', f'{deficit_pct:.1f}% below best baseline'
    elif deficit_pct <= 25.0:
        return 'MEDIOCRE', f'{deficit_pct:.1f}% below best baseline'
    else:
        return 'POOR', f'{deficit_pct:.1f}% below best baseline'


def check_self_consistency(measured, claimed_avg, claimed_best, filename_rate):
    """Cross-check measured vs each claim. Just informational."""
    notes = []
    if measured is None: return notes
    for label, claim in [('filename', filename_rate),
                         ('best_in_json', claimed_best),
                         ('avg_in_json', claimed_avg)]:
        if claim is not None and claim > 0:
            dev = abs(measured - claim) / claim * 100
            if dev > 10:
                notes.append(f"{label}={claim:.2f} but measured={measured:.2f} (dev {dev:.1f}%)")
    return notes


# ============================================================================
# REPORTING
# ============================================================================

def audit_run(run_info, baselines, num_episodes=12):
    print(f"\n{'='*100}")
    print(f"RUN: {run_info['run_name']}")
    print(f"{'='*100}")

    claims = parse_final_results(run_info['results_file']) or {}
    if 'error' in claims:
        print(f"  ⚠️  JSON error: {claims['error']}")
        claims = {}
    else:
        sd, ad = claims.get('state_dim'), claims.get('action_dim')
        env_sd, env_ad = 28, 7
        if sd != env_sd or ad != env_ad:
            print(f"  ℹ️  JSON config: state_dim={sd}, action_dim={ad} (current env: {env_sd}, {env_ad}) — likely old typo, evaluating anyway")
        print(f"  📄 Claimed avg: {claims.get('claimed_avg')}")
        print(f"  📄 Best chkpt:  {claims.get('best_model_rate')} at step {claims.get('best_model_step')}")

    print(f"  📦 {len(run_info['pth_files'])} model(s)")

    models = []
    for pth in run_info['pth_files']:
        fname_rate = extract_rate_from_filename(pth)
        print(f"\n  ▶ {os.path.basename(pth)}")
        print(f"      filename rate: {fname_rate}")

        r = evaluate_pth_detailed(pth, num_episodes=num_episodes)

        if not r['evaluated']:
            print(f"      💀 {r['error']}")
            r['verdict'], r['reason'] = 'BROKEN', r['error']
        else:
            r['verdict'], r['reason'] = assign_verdict(
                r['measured_rate'], baselines,
                r['expert_specialized'], r['snr_correlation_zf']
            )
            r['self_consistency_notes'] = check_self_consistency(
                r['measured_rate'], claims.get('claimed_avg'),
                claims.get('best_model_rate'), fname_rate
            )

            print(f"      measured: {r['measured_rate']:.3f} ± {r['measured_std']:.3f}  (max {r['measured_max']:.3f})")
            print(f"      blend:    ZF {r['measured_blend']['ZF']:.0%} / MMSE {r['measured_blend']['MMSE']:.0%} / MRT {r['measured_blend']['MRT']:.0%}")
            print(f"      fairness: {r['measured_fairness']:.3f}")

            if r['per_snr_blend']:
                for label in ['Low', 'Med', 'High']:
                    if label in r['per_snr_blend']:
                        b = r['per_snr_blend'][label]
                        rate = r['per_snr_rate'][label]
                        print(f"      {label:4s} SNR: ZF {b['ZF']:.0%} / MMSE {b['MMSE']:.0%} / MRT {b['MRT']:.0%}  → {rate:.2f} bits/s/Hz  (n={b['samples']})")

            spec = "✓ specialized" if r['expert_specialized'] else "✗ NOT specialized"
            corr = r['snr_correlation_zf']
            corr_str = f"ZF-SNR corr: {corr:+.3f}" if corr is not None else "ZF-SNR corr: n/a"
            print(f"      experts:  {spec}  |  {corr_str}")

            emoji = {'EXCELLENT':'🏆','EXCELLENT (static)':'✅','GOOD':'✅','MEDIOCRE':'⚠️','POOR':'❌','BROKEN':'💀'}.get(r['verdict'], '?')
            print(f"      {emoji} {r['verdict']} — {r['reason']}")

            if r['self_consistency_notes']:
                for note in r['self_consistency_notes']:
                    print(f"      ⚠️  inconsistency: {note}")

        r['filename_rate'] = fname_rate
        r['claimed_avg']   = claims.get('claimed_avg')
        r['claimed_best']  = claims.get('best_model_rate')
        models.append(r)

    return {'run_name': run_info['run_name'], 'claims': claims, 'models': models}


def print_final_summary(all_audits, baselines):
    print("\n" + "="*110)
    print("FINAL AUDIT SUMMARY — performance in current env")
    print("="*110)
    print(f"  Current baselines:  Pure ZF={baselines['Pure ZF']:.3f}, Pure MMSE={baselines['Pure MMSE']:.3f}, Uniform={baselines['Uniform Blend']:.3f}")
    print()
    print(f"{'Model':<48} {'Rate':>7} {'vs Best':>9} {'Spec':>5} {'SNRcorr':>8} {'Verdict':>20}")
    print("-"*110)

    best_baseline = max(baselines['Pure ZF'], baselines['Pure MMSE'])
    all_models = []
    for a in all_audits:
        for m in a['models']:
            m['run_name'] = a['run_name']
            all_models.append(m)
    all_models.sort(key=lambda m: -(m['measured_rate'] or 0))

    for m in all_models:
        name = m['pth_name'][:46]
        rate = f"{m['measured_rate']:.2f}" if m['measured_rate'] else '—'
        vs = f"{(m['measured_rate']-best_baseline)/best_baseline*100:+.1f}%" if m['measured_rate'] else '—'
        spec = '✓' if m.get('expert_specialized') else '✗' if m.get('expert_specialized') is False else '?'
        corr = f"{m['snr_correlation_zf']:+.2f}" if m.get('snr_correlation_zf') is not None else '—'
        v = m.get('verdict', '?')
        print(f"{name:<48} {rate:>7} {vs:>9} {spec:>5} {corr:>8} {v:>20}")

    print("\n" + "="*110)
    print("🏆 TOP 2 FOR THESIS (highest measured rate among GOOD/EXCELLENT):")
    print("="*110)
    eligible = [m for m in all_models if m.get('verdict') in ('EXCELLENT', 'EXCELLENT (static)', 'GOOD')]
    for i, m in enumerate(eligible[:2], 1):
        print(f"\n  #{i}  {m['pth_name']}")
        print(f"      run:        {m['run_name']}")
        print(f"      rate:       {m['measured_rate']:.3f} ± {m['measured_std']:.3f}  ({(m['measured_rate']-best_baseline)/best_baseline*100:+.1f}% vs best baseline)")
        print(f"      blend:      ZF {m['measured_blend']['ZF']:.0%} / MMSE {m['measured_blend']['MMSE']:.0%} / MRT {m['measured_blend']['MRT']:.0%}")
        print(f"      fairness:   {m['measured_fairness']:.3f}")
        print(f"      specialized: {m.get('expert_specialized')}, ZF-SNR corr: {m.get('snr_correlation_zf')}")
        print(f"      verdict:    {m['verdict']} — {m['reason']}")

    return all_models


def main():
    print("="*100)
    print("MODEL TRUST AUDIT v2 — performance-based")
    print("="*100)

    runs = find_all_model_runs()
    if not runs:
        print("No runs found at drl_mimo_project/ensemble_results_*/models/*.pth")
        return
    print(f"Found {len(runs)} run(s), {sum(len(r['pth_files']) for r in runs)} model(s)\n")

    baselines = measure_current_baselines(num_episodes=15)

    all_audits = [audit_run(r, baselines, num_episodes=12) for r in runs]
    all_models = print_final_summary(all_audits, baselines)

    report = {
        'baselines': baselines,
        'best_baseline': max(baselines['Pure ZF'], baselines['Pure MMSE']),
        'runs_audited': len(runs),
        'models_total': len(all_models),
        'models_ranked': [{
            'run': m['run_name'],
            'pth': m['pth_name'],
            'measured_rate': m.get('measured_rate'),
            'measured_std': m.get('measured_std'),
            'measured_blend': m.get('measured_blend'),
            'per_snr_blend': m.get('per_snr_blend'),
            'per_snr_rate': m.get('per_snr_rate'),
            'expert_specialized': m.get('expert_specialized'),
            'snr_correlation_zf': m.get('snr_correlation_zf'),
            'fairness': m.get('measured_fairness'),
            'verdict': m.get('verdict'),
            'reason': m.get('reason'),
            'filename_rate': m.get('filename_rate'),
            'claimed_avg': m.get('claimed_avg'),
            'claimed_best': m.get('claimed_best'),
            'self_consistency_notes': m.get('self_consistency_notes', [])
        } for m in all_models]
    }
    with open('model_audit_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n📋 Full report: model_audit_report.json")


if __name__ == "__main__":
    main()