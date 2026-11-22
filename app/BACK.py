"""
TD3-MoE MIMO Demo — Flask Backend
===================================
Two modes:
  Tab 1: Live episode step-by-step animation
  Tab 2: Live multi-seed benchmark with SSE streaming
"""

from flask import Flask, jsonify, request, render_template, Response, stream_with_context, send_from_directory
from flask_cors import CORS
import numpy as np
import torch
import random
import os
import sys
import json
import time

app = Flask(__name__)
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                "http://localhost:5500",
                "http://127.0.0.1:5500",
                "http://localhost:5501",
                "http://127.0.0.1:5501"
            ]
        }
    }
)
# ── Path setup ──────────────────────────────────────────────────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(APP_DIR, '..'))   # repo root
sys.path.insert(0, BASE)

# The trained checkpoint is not distributed with the code (see models/README.md).
MODEL_PATH = os.environ.get("TD3_MOE_MODEL",
    os.path.join(BASE, "models", "best_ensemble_step_115000_rate_33.042.pth"))

THESIS_JSON = os.path.join(BASE, "results", "thesis_final_benchmark_multiseed.json")

# ── Seed helper ──────────────────────────────────────────────────────────────
def set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

# ── Preset seed queues ───────────────────────────────────────────────────────
PRESET_SEEDS = {
    'random': [79, 75, 36, 89, 46, 4, 35, 44, 62],
    'low':    [62, 75, 40, 89, 52, 34],
    'med':    [4, 27, 50,18,24,60],
    'high':   [1,19,42, 82, 86],
}
_preset_idx = {'random': 0, 'low': 0, 'med': 0, 'high': 0}

def get_next_seed(snr_mode: str) -> tuple:
    """Return (seed, is_preset). Advances queue; falls back to random when exhausted."""
    presets = PRESET_SEEDS.get(snr_mode, [])
    idx = _preset_idx.get(snr_mode, 0)
    if idx < len(presets):
        seed = presets[idx]
        _preset_idx[snr_mode] = idx + 1
        return seed, True
    else:
        return random.randint(1, 100), False

# ── Lazy globals ─────────────────────────────────────────────────────────────
_env   = None
_agent = None

def get_env():
    global _env
    if _env is None:
        from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv
        set_seed(42)
        _env = EnsembleMIMOEnv()
    return _env

def get_agent():
    global _agent
    if _agent is None:
        from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent
        env = get_env()
        _agent = EnsembleTD3Agent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0],
            num_algorithms=3, num_users=env.num_users,
            learning_rate=1.5e-4
        )
        ckpt = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict):
            if 'actor_state_dict' in ckpt:
                _agent.actor.load_state_dict(ckpt['actor_state_dict'])
            elif 'actor' in ckpt:
                _agent.actor.load_state_dict(ckpt['actor'])
            else:
                _agent.actor.load_state_dict(ckpt)
        else:
            _agent.actor.load_state_dict(ckpt)
        _agent.actor.eval()
    return _agent

# ═══════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return send_from_directory(APP_DIR, 'PAGE.html')

@app.route('/PAGE.<ext>')
def page_asset(ext):
    if ext not in ('js', 'css'):
        return ('', 404)
    return send_from_directory(APP_DIR, f'PAGE.{ext}')

# ── Thesis reference data ────────────────────────────────────────────────────
@app.route('/api/thesis_results')
def thesis_results():
    """Load pre-computed thesis benchmark results for Tab 2 initial display."""
    try:
        with open(THESIS_JSON, 'r') as f:
            data = json.load(f)
        agg = data['aggregated']
        # Build clean payload
        strategies = {}
        for name, vals in agg.items():
            if name.startswith('_'):
                continue
            strategies[name] = {
                'mean_rate':     vals['mean_rate'],
                'std_rate':      vals['std_rate'],
                'mean_fairness': vals['mean_fairness'],
                'per_seed_rates': vals.get('per_seed_rates', []),
            }
        return jsonify({
            'strategies':    strategies,
            'h2h_wins':      agg.get('_head_to_head_wins', {}),
            'total_seeds':   agg.get('_total_seeds', 10),
            'config':        data.get('config', {}),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Tab 1: Live episode ──────────────────────────────────────────────────────
@app.route('/api/run_episode', methods=['POST'])
def run_episode():
    data         = request.get_json() or {}
    snr_mode     = data.get('snr_mode', 'random')
    forced_seed  = data.get('seed', None)   # None = use preset queue
    episode_len  = data.get('episode_length', 200)

    # Determine seed — forced (secret panel) or next from preset queue
    if forced_seed is not None:
        seed = int(forced_seed)
        is_preset = False
    else:
        seed, is_preset = get_next_seed(snr_mode)

    presets_remaining = max(0, len(PRESET_SEEDS.get(snr_mode, [])) - _preset_idx.get(snr_mode, 0))

    # ── Construct a fresh env with the seed set BEFORE __init__ ──────────────
    # This matches exactly what the secret panel did in the old code:
    #   set_seed(seed) → EnsembleMIMOEnv() → set_seed(seed) → env.reset()
    from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv
    set_seed(seed)
    env = EnsembleMIMOEnv()
    agent = get_agent()

    orig_min, orig_max = env.snr_db_min, env.snr_db_max
    if snr_mode == 'low':
        env.snr_db_min, env.snr_db_max = 5.0, 10.0
    elif snr_mode == 'med':
        env.snr_db_min, env.snr_db_max = 10.0, 15.0
    elif snr_mode == 'high':
        env.snr_db_min, env.snr_db_max = 15.0, 20.0
    else:
        env.snr_db_min, env.snr_db_max = 5.0, 20.0

    # ── TD3-MoE ──────────────────────────────────────────────────────────
    set_seed(seed)
    obs, reset_info = env.reset()

    # ── Snapshot env state right after reset ─────────────────────────
    cs = env.channel_sim

    user_distances, user_speeds_kmh = [], []
    try:
        for pos in cs.user_positions:
            user_distances.append(round(float(np.linalg.norm(pos[:2])), 1))
    except Exception:
        pass
    try:
        for vel in cs.user_velocities:
            user_speeds_kmh.append(round(float(np.linalg.norm(vel)) * 3.6, 1))
    except Exception:
        pass

    avg_dist  = round(float(np.mean(user_distances)),  1) if user_distances  else None
    avg_speed = round(float(np.mean(user_speeds_kmh)), 1) if user_speeds_kmh else None

    tx_corr_rank = rx_corr_rank = None
    try:
        tx_corr_rank = int(np.linalg.matrix_rank(cs.R_tx, tol=1e-3))
        rx_corr_rank = int(np.linalg.matrix_rank(cs.R_rx, tol=1e-3))
    except Exception:
        pass

    env_info = {
        'seed':               seed,
        'is_preset':          is_preset,
        'preset_total':       len(PRESET_SEEDS.get(snr_mode, [])),
        'presets_remaining':  presets_remaining,
        'snr_initial':      round(float(env.snr_db), 2),
        'snr_mode_label':   {'random': 'Aléatoire (5–20 dB)', 'low': 'Bas (5–10 dB)', 'med': 'Moyen (10–15 dB)', 'high': 'Haut (15–20 dB)'}.get(snr_mode, snr_mode),
        'snr_range':        [env.snr_db_min, env.snr_db_max],
        'system':           f"{env.num_tx}×{env.num_rx} MIMO",
        'num_users':        env.num_users,
        'frequency_ghz':    round(env.config.carrier_frequency / 1e9, 1),
        'cell_radius_m':    env.config.cell_radius,
        'user_distances_m': user_distances,
        'user_speeds_kmh':  user_speeds_kmh,
        'avg_distance_m':   avg_dist,
        'avg_speed_kmh':    avg_speed,
        'tx_corr_rank':     tx_corr_rank,
        'rx_corr_rank':     rx_corr_rank,
    }
    drl_steps = []

    for step in range(episode_len):
        snr_val = float(getattr(env, 'snr_db', 12.0))
        st = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            action, _ = agent.actor(st, temperature=0.0)
        a = action.cpu().numpy().flatten()
        blend = a[:3] / (a[:3].sum() + 1e-10)
        power = a[3:] / (a[3:].sum() + 1e-10)
        obs, _, term, trunc, info = env.step(np.concatenate([blend, power]))
        drl_steps.append({
            'step':      step,
            'snr':       round(snr_val, 2),
            'zf_w':      round(float(blend[0]), 3),
            'mmse_w':    round(float(blend[1]), 3),
            'mrt_w':     round(float(blend[2]), 3),
            'rate':      round(float(info['sum_rate']), 3),
            'fairness':  round(float(info.get('fairness', 0.976)), 3),
            'dominant':  ['ZF', 'MMSE', 'MRT'][int(np.argmax(blend))],
            'near_pure': bool(float(np.max(blend)) > 0.80),
        })
        if term or trunc:
            break

    # ── Baselines (same seed → same channel) ────────────────────────────
    def run_baseline(bw):
        set_seed(seed)
        o, _ = env.reset()
        pw = np.ones(env.num_users) / env.num_users
        act = np.concatenate([np.array(bw), pw])
        rates = []
        for _ in range(episode_len):
            o, _, t, tr, inf = env.step(act)
            rates.append(round(float(inf['sum_rate']), 3))
            if t or tr: break
        return rates

    zf_r      = run_baseline([1.0, 0.0, 0.0])
    mmse_r    = run_baseline([0.0, 1.0, 0.0])
    mrt_r     = run_baseline([0.0, 0.0, 1.0])
    uniform_r = run_baseline([1/3, 1/3, 1/3])

    env.snr_db_min, env.snr_db_max = orig_min, orig_max

    drl_rates  = [s['rate'] for s in drl_steps]
    transitions = sum(1 for i in range(1, len(drl_steps))
                      if drl_steps[i]['dominant'] != drl_steps[i-1]['dominant'])
    near_pure   = sum(1 for s in drl_steps if s['near_pure'])

    return jsonify({
        'steps': drl_steps,
        'baselines': {'zf': zf_r, 'mmse': mmse_r, 'mrt': mrt_r, 'uniform': uniform_r},
        'env_info': env_info,
        'summary': {
            'drl_avg':       round(float(np.mean(drl_rates)), 3),
            'zf_avg':        round(float(np.mean(zf_r)), 3),
            'mmse_avg':      round(float(np.mean(mmse_r)), 3),
            'uniform_avg':   round(float(np.mean(uniform_r)), 3),
            'transitions':   transitions,
            'near_pure_pct': round(near_pure / len(drl_steps) * 100, 1),
            'total_steps':   len(drl_steps),
            'snr_mode':      snr_mode,
        }
    })

# ── Seed queue management ────────────────────────────────────────────────────
@app.route('/api/reset_seeds', methods=['POST'])
def reset_seeds():
    mode = (request.get_json() or {}).get('mode', 'all')
    if mode == 'all':
        for k in _preset_idx: _preset_idx[k] = 0
    elif mode in _preset_idx:
        _preset_idx[mode] = 0
    return jsonify({'status': 'ok', 'reset': mode,
                    'queues': {k: f"{_preset_idx[k]}/{len(PRESET_SEEDS[k])}" for k in PRESET_SEEDS}})

@app.route('/api/seed_status')
def seed_status():
    return jsonify({
        k: {
            'current_idx':     _preset_idx[k],
            'total':           len(PRESET_SEEDS[k]),
            'remaining':       max(0, len(PRESET_SEEDS[k]) - _preset_idx[k]),
            'next_seed':       PRESET_SEEDS[k][_preset_idx[k]] if _preset_idx[k] < len(PRESET_SEEDS[k]) else None,
            'is_random_phase': _preset_idx[k] >= len(PRESET_SEEDS[k]),
        }
        for k in PRESET_SEEDS
    })

# ── Tab 2: Live multi-seed benchmark via SSE ─────────────────────────────────
@app.route('/api/benchmark_stream')
def benchmark_stream():
    """
    Server-Sent Events endpoint.
    Streams one JSON message per seed as it completes.
    Frontend receives and updates charts in real time.
    """
    num_seeds     = int(request.args.get('num_seeds', 10))
    episodes      = int(request.args.get('episodes', 20))
    episode_len   = int(request.args.get('episode_length', 100))
    snr_mode_bm   = request.args.get('snr_mode', 'random')

    STRATEGIES = {
        'Pure ZF':       np.array([1.0, 0.0, 0.0]),
        'Pure MMSE':     np.array([0.0, 1.0, 0.0]),
        'Pure MRT':      np.array([0.0, 0.0, 1.0]),
        'Uniform Blend': np.array([1/3, 1/3, 1/3]),
        'MMSE-Heavy':    np.array([0.5, 0.4, 0.1]),
        'ZF-Heavy':      np.array([0.4, 0.5, 0.1]),
        'MRT-Heavy':     np.array([0.1, 0.4, 0.5]),
        'TD3-MoE':       None,  # None = use model
    }

    def evaluate_fixed(env, blend, base_seed, n_ep, ep_len):
        rates, fairs = [], []
        for ep in range(n_ep):
            set_seed(base_seed * 10000 + ep)
            obs, _ = env.reset()
            ep_rates, ep_fair = [], []
            pw = np.ones(env.num_users) / env.num_users
            act = np.concatenate([blend, pw])
            for _ in range(ep_len):
                obs, _, t, tr, info = env.step(act)
                ep_rates.append(float(info['sum_rate']))
                ep_fair.append(float(info.get('fairness', 0.976)))
                if t or tr: break
            rates.append(float(np.mean(ep_rates)))
            fairs.append(float(np.mean(ep_fair)))
        return float(np.mean(rates)), float(np.std(rates)), float(np.mean(fairs))

    def evaluate_model(env, agent, base_seed, n_ep, ep_len):
        rates, fairs = [], []
        for ep in range(n_ep):
            set_seed(base_seed * 10000 + ep)
            obs, _ = env.reset()
            ep_rates, ep_fair = [], []
            for _ in range(ep_len):
                st = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    action, _ = agent.actor(st, temperature=0.0)
                a = action.cpu().numpy().flatten()
                blend = a[:3] / (a[:3].sum() + 1e-10)
                power = a[3:] / (a[3:].sum() + 1e-10)
                obs, _, t, tr, info = env.step(np.concatenate([blend, power]))
                ep_rates.append(float(info['sum_rate']))
                ep_fair.append(float(info.get('fairness', 0.976)))
                if t or tr: break
            rates.append(float(np.mean(ep_rates)))
            fairs.append(float(np.mean(ep_fair)))
        return float(np.mean(rates)), float(np.std(rates)), float(np.mean(fairs))

    def generate():
        env   = get_env()
        agent = get_agent()

        # Apply SNR regime for benchmark
        orig_min, orig_max = env.snr_db_min, env.snr_db_max
        if snr_mode_bm == 'low':
            env.snr_db_min, env.snr_db_max = 5.0, 10.0
        elif snr_mode_bm == 'med':
            env.snr_db_min, env.snr_db_max = 10.0, 15.0
        elif snr_mode_bm == 'high':
            env.snr_db_min, env.snr_db_max = 15.0, 20.0
        else:
            env.snr_db_min, env.snr_db_max = 5.0, 20.0

        # Accumulate results across seeds for running aggregates
        all_results = {name: {'rates': [], 'fairs': []} for name in STRATEGIES}

        # Send start signal with snr_mode info
        yield f"data: {json.dumps({'type': 'start', 'num_seeds': num_seeds, 'strategies': list(STRATEGIES.keys()), 'snr_mode': snr_mode_bm})}\n\n"

        for seed_idx in range(1, num_seeds + 1):
            seed_result = {}
            strategy_times = {}

            for name, blend in STRATEGIES.items():
                t0 = time.time()
                if blend is None:
                    mean_r, std_r, mean_f = evaluate_model(env, agent, seed_idx, episodes, episode_len)
                else:
                    mean_r, std_r, mean_f = evaluate_fixed(env, blend, seed_idx, episodes, episode_len)

                elapsed = round(time.time() - t0, 2)
                seed_result[name] = {
                    'mean_rate': round(mean_r, 3),
                    'std_rate':  round(std_r, 3),
                    'fairness':  round(mean_f, 3),
                }
                strategy_times[name] = elapsed
                all_results[name]['rates'].append(mean_r)
                all_results[name]['fairs'].append(mean_f)

            # Running aggregates after this seed
            running_agg = {}
            for name in STRATEGIES:
                rs = all_results[name]['rates']
                fs = all_results[name]['fairs']
                running_agg[name] = {
                    'mean_rate':     round(float(np.mean(rs)), 3),
                    'std_rate':      round(float(np.std(rs)), 3) if len(rs) > 1 else 0.0,
                    'mean_fairness': round(float(np.mean(fs)), 3),
                    'n_seeds':       len(rs),
                }

            # H2H win this seed (among TD3-MoE vs ZF vs MMSE)
            this_seed_rates = {n: seed_result[n]['mean_rate'] for n in STRATEGIES}
            seed_winner = max(this_seed_rates, key=this_seed_rates.get)

            payload = {
                'type':        'seed_complete',
                'seed_idx':    seed_idx,
                'num_seeds':   num_seeds,
                'seed_result': seed_result,
                'running_agg': running_agg,
                'seed_winner': seed_winner,
                'times':       strategy_times,
            }
            yield f"data: {json.dumps(payload)}\n\n"

        # Final aggregate
        final_agg = {}
        for name in STRATEGIES:
            rs = all_results[name]['rates']
            fs = all_results[name]['fairs']
            final_agg[name] = {
                'mean_rate':     round(float(np.mean(rs)), 3),
                'std_rate':      round(float(np.std(rs)), 3),
                'min_rate':      round(float(np.min(rs)), 3),
                'max_rate':      round(float(np.max(rs)), 3),
                'mean_fairness': round(float(np.mean(fs)), 3),
                'per_seed_rates': [round(r, 3) for r in rs],
            }

        # DRL vs best static
        drl_mean = final_agg['TD3-MoE']['mean_rate']
        zf_mean  = final_agg['Pure ZF']['mean_rate']
        mmse_mean = final_agg['Pure MMSE']['mean_rate']
        uni_mean = final_agg['Uniform Blend']['mean_rate']
        best_static = max(zf_mean, mmse_mean)

        # Restore SNR range
        env.snr_db_min, env.snr_db_max = orig_min, orig_max

        yield f"data: {json.dumps({'type': 'complete', 'final_agg': final_agg, 'summary': {'drl_mean': drl_mean, 'zf_mean': zf_mean, 'mmse_mean': mmse_mean, 'uni_mean': uni_mean, 'best_static': best_static, 'gap_vs_best_pct': round((drl_mean - best_static) / best_static * 100, 2), 'gap_vs_uniform_pct': round((drl_mean - uni_mean) / uni_mean * 100, 2), 'num_seeds': num_seeds}})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
        }
    )

if __name__ == '__main__':
    print("\n  TD3-MoE MIMO Demo — Full Stack")
    print("  ─────────────────────────────────────────")
    print("  Tab 1: Live Episode Animation")
    print("  Tab 2: Live Multi-Seed Benchmark")
    print("  ─────────────────────────────────────────")
    print("  Starting server → http://localhost:5000\n")
    app.run(debug=False, port=5000, threaded=True)