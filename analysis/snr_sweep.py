"""
FIGURE 1.4 GENERATOR — Real data SNR sweep
===========================================
Generates the ZF / MMSE / MRT performance vs SNR curve
using YOUR ACTUAL META_ENV, replacing the AI-generated
figure that showed wrong curves and "MMSE domine pour tous les SNR".

This figure is based on measured data from your environment,
not theoretical approximations.

Usage:
    python -m drl_mimo_project.src.environments.generate_fig14

Output:
    fig14_real_snr_sweep.pdf   (for LaTeX import)
    fig14_real_snr_sweep.png   (preview)
    fig14_snr_data.json        (raw data for verification)
"""

import random
import numpy as np
import sys
import os
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO_ROOT)  # makes `drl_mimo_project.src...` importable


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

SEED = 42

def set_global_seed(seed: int):
    import torch
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# ============================================================================
# CONFIG
# ============================================================================

# SNR points to sweep — covers your operational range 5-20 dB
SNR_POINTS   = [5, 7, 9, 10, 11, 12, 13, 15, 17, 19, 20]
SNR_WINDOW   = 0.5      # ±0.5 dB around each target point
EPISODES     = 15       # episodes per SNR point (enough for stable estimate)
EPISODE_LEN  = 100


# ============================================================================
# SWEEP
# ============================================================================

def measure_snr_point(env, blend_action, snr_target, episodes, ep_len):
    """
    Measure average sum rate for a fixed blend at a specific SNR point.
    Temporarily narrows the env SNR range to [snr_target - window, snr_target + window].
    """
    orig_min = env.snr_db_min
    orig_max = env.snr_db_max

    env.snr_db_min = snr_target - SNR_WINDOW
    env.snr_db_max = snr_target + SNR_WINDOW

    rates = []
    for ep in range(episodes):
        set_global_seed(SEED + ep + int(snr_target * 100))
        obs, _ = env.reset()
        ep_rates = []
        for _ in range(ep_len):
            obs, _, term, trunc, info = env.step(blend_action)
            ep_rates.append(info.get('sum_rate', 0.0))
            if term or trunc:
                break
        if ep_rates:
            rates.append(float(np.mean(ep_rates)))

    env.snr_db_min = orig_min
    env.snr_db_max = orig_max

    return float(np.mean(rates)), float(np.std(rates))


def run_sweep(env):
    """Sweep all SNR points for ZF, MMSE, MRT."""
    num_users = env.num_users
    power_eq  = np.ones(num_users) / num_users

    strategies = {
        'Pure ZF':   np.concatenate([np.array([1.0, 0.0, 0.0]), power_eq]),
        'Pure MMSE': np.concatenate([np.array([0.0, 1.0, 0.0]), power_eq]),
        'Pure MRT':  np.concatenate([np.array([0.0, 0.0, 1.0]), power_eq]),
    }

    results = {name: {'rates': [], 'stds': []} for name in strategies}

    total = len(SNR_POINTS) * len(strategies)
    done  = 0

    for snr in SNR_POINTS:
        for name, action in strategies.items():
            done += 1
            print(f"  [{done:>2}/{total}]  {name}  SNR={snr:4.1f} dB ...", end=' ', flush=True)
            mean_r, std_r = measure_snr_point(env, action, snr, EPISODES, EPISODE_LEN)
            results[name]['rates'].append(mean_r)
            results[name]['stds'].append(std_r)
            print(f"{mean_r:.3f} ± {std_r:.3f}")

    return results


# ============================================================================
# PLOTTING
# ============================================================================

def plot_fig14(snr_points, results, save_prefix='fig14_real_snr_sweep'):
    """
    Produce a clean publication-quality figure matching the style of
    the thesis (dark background optional, clean axes, French labels).
    """
    # ── Style ──────────────────────────────────────────────────────────────
    plt.rcParams.update({
        'font.family':     'serif',
        'font.size':       11,
        'axes.titlesize':  12,
        'axes.labelsize':  11,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi':      150,
    })

    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    colors = {
        'Pure ZF':   '#2563EB',   # blue
        'Pure MMSE': '#7C3AED',   # purple
        'Pure MRT':  '#16A34A',   # green
    }
    markers = {
        'Pure ZF':   'o',
        'Pure MMSE': 's',
        'Pure MRT':  '^',
    }
    labels_fr = {
        'Pure ZF':   'ZF (Zero-Forcing)',
        'Pure MMSE': 'MMSE',
        'Pure MRT':  'MRT (Maximum Ratio)',
    }

    for name in ['Pure ZF', 'Pure MMSE', 'Pure MRT']:
        rates = results[name]['rates']
        stds  = results[name]['stds']
        ax.plot(snr_points, rates,
                color=colors[name],
                marker=markers[name],
                linewidth=2.0,
                markersize=5,
                label=labels_fr[name])
        ax.fill_between(snr_points,
                        [r - s for r, s in zip(rates, stds)],
                        [r + s for r, s in zip(rates, stds)],
                        color=colors[name], alpha=0.10)

    # ── Operational range shading ───────────────────────────────────────────
    ax.axvspan(5, 20, alpha=0.04, color='gold',
               label='Plage opérationnelle (5–20 dB)')

    # ── Vertical dashed lines at regime boundaries ─────────────────────────
    ax.axvline(x=10, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.axvline(x=15, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(7.5,  ax.get_ylim()[0] + 0.5, 'Bas\n(5–10 dB)',
            ha='center', fontsize=8, color='gray')
    ax.text(12.5, ax.get_ylim()[0] + 0.5, 'Moyen\n(10–15 dB)',
            ha='center', fontsize=8, color='gray')
    ax.text(17.5, ax.get_ylim()[0] + 0.5, 'Haut\n(15–20 dB)',
            ha='center', fontsize=8, color='gray')

    # ── Axes ────────────────────────────────────────────────────────────────
    ax.set_xlabel('SNR [dB]')
    ax.set_ylabel('Débit somme moyen [bits/s/Hz]')
    ax.set_title(
        f'Performance des précodeurs statiques vs SNR\n'
        f'$N_T=16$, $N_R=2$, $K=4$ utilisateurs — environnement META\_ENV',
        pad=10
    )
    ax.set_xlim(4, 21)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.grid(True, which='major', alpha=0.3, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.1, linewidth=0.4)
    ax.legend(loc='upper left', framealpha=0.9)

    plt.tight_layout()

    # ── Save ────────────────────────────────────────────────────────────────
    pdf_path = f'{save_prefix}.pdf'
    png_path = f'{save_prefix}.png'
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
    fig.savefig(png_path, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(f'\n  Saved: {pdf_path}')
    print(f'  Saved: {png_path}')
    return pdf_path, png_path


# ============================================================================
# MAIN
# ============================================================================

def main():
    from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv

    print('=' * 65)
    print('FIGURE 1.4 GENERATOR — Real SNR sweep from META_ENV')
    print('=' * 65)
    print(f'  SNR points : {SNR_POINTS}')
    print(f'  Episodes   : {EPISODES} per point × {EPISODE_LEN} steps')
    print(f'  Strategies : Pure ZF, Pure MMSE, Pure MRT')
    print(f'  Seed       : {SEED}')
    print()

    set_global_seed(SEED)
    env = EnsembleMIMOEnv()

    print(f'  Environment: {env.num_tx}×{env.num_rx} MIMO, '
          f'{env.num_users} users, '
          f'{env.snr_db_min}–{env.snr_db_max} dB\n')

    print('Running SNR sweep...')
    results = run_sweep(env)

    # Add regime boundary annotation text after plot is drawn
    # (re-draw with correct ylim)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11})

    colors  = {'Pure ZF': '#2563EB', 'Pure MMSE': '#7C3AED', 'Pure MRT': '#16A34A'}
    markers = {'Pure ZF': 'o',       'Pure MMSE': 's',       'Pure MRT': '^'}
    labels  = {'Pure ZF': 'ZF (Zero-Forcing)', 'Pure MMSE': 'MMSE', 'Pure MRT': 'MRT'}

    for name in ['Pure ZF', 'Pure MMSE', 'Pure MRT']:
        rates = results[name]['rates']
        stds  = results[name]['stds']
        ax.plot(SNR_POINTS, rates, color=colors[name], marker=markers[name],
                linewidth=2.0, markersize=5, label=labels[name])
        ax.fill_between(SNR_POINTS,
                        [r - s for r, s in zip(rates, stds)],
                        [r + s for r, s in zip(rates, stds)],
                        color=colors[name], alpha=0.10)

    ax.axvspan(5, 20, alpha=0.04, color='gold')
    ax.axvline(x=10, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.axvline(x=15, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

    ymin, ymax = ax.get_ylim()
    y_label = ymin + (ymax - ymin) * 0.04
    ax.text(7.5,  y_label, 'Bas\n(5–10 dB)',   ha='center', fontsize=8, color='gray')
    ax.text(12.5, y_label, 'Moyen\n(10–15 dB)', ha='center', fontsize=8, color='gray')
    ax.text(17.5, y_label, 'Haut\n(15–20 dB)',  ha='center', fontsize=8, color='gray')

    ax.set_xlabel('SNR [dB]')
    ax.set_ylabel('Débit somme moyen [bits/s/Hz]')
    ax.set_title(
    'Performance des précodeurs statiques vs SNR\n'
    r'$N_T=16$, $N_R=2$, $K=4$ utilisateurs — environnement META\_ENV',
    pad=10,
    usetex=False
)
    ax.set_xlim(4, 21)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.grid(True, which='major', alpha=0.3, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.1, linewidth=0.4)
    ax.legend(loc='upper left', framealpha=0.9)
    plt.tight_layout()

    pdf_path = 'fig14_real_snr_sweep.pdf'
    png_path = 'fig14_real_snr_sweep.png'
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
    fig.savefig(png_path, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\n  Saved: {pdf_path}')
    print(f'  Saved: {png_path}')

    # Save raw data
    raw = {
        'snr_points': SNR_POINTS,
        'snr_window': SNR_WINDOW,
        'episodes_per_point': EPISODES,
        'episode_length': EPISODE_LEN,
        'seed': SEED,
        'results': {
            name: {
                'rates': results[name]['rates'],
                'stds':  results[name]['stds'],
            }
            for name in results
        }
    }
    with open('fig14_snr_data.json', 'w') as f:
        json.dump(raw, f, indent=2)
    print('  Saved: fig14_snr_data.json')

    # Print table for verification
    print('\n' + '='*65)
    print('VERIFICATION TABLE')
    print('='*65)
    print(f'{"SNR":>6}  {"Pure ZF":>12}  {"Pure MMSE":>12}  {"Pure MRT":>12}')
    print('-'*65)
    for i, snr in enumerate(SNR_POINTS):
        zf   = results['Pure ZF']['rates'][i]
        mmse = results['Pure MMSE']['rates'][i]
        mrt  = results['Pure MRT']['rates'][i]
        best = 'ZF' if zf >= mmse else 'MMSE'
        print(f'{snr:>5.0f}  {zf:>10.3f}    {mmse:>10.3f}    {mrt:>10.3f}'
              f'   ← {best} wins')

    print('\n  Done. Use fig14_real_snr_sweep.pdf in your LaTeX thesis.')
    print('  Replace: \\includegraphics{{Figures/DR.png}}')
    print('  With:    \\includegraphics{{Figures/fig14_real_snr_sweep.pdf}}')


if __name__ == '__main__':
    main()