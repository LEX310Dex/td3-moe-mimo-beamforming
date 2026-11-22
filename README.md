<div align="center">

# TD3-MoE: Attention-Routed Experts for Adaptive MU-MIMO Precoding

**A deep reinforcement learning agent that learns, channel by channel, how to mix the classical 5G precoders ZF, MMSE and MRT. It reaches 99 % of the analytical optimum with the lowest variance of every strategy tested.**

![Python](https://img.shields.io/badge/Python-3.12-0f172a?logo=python&logoColor=fbbf24)
![PyTorch](https://img.shields.io/badge/PyTorch-TD3%20%2B%20MoE-0f172a?logo=pytorch&logoColor=EE4C2C)
![Gymnasium](https://img.shields.io/badge/Gymnasium-custom%20env-0f172a)
![3GPP](https://img.shields.io/badge/3GPP-TR%2038.901%20UMa-0f172a)
![Flask](https://img.shields.io/badge/Flask-live%20demo-0f172a?logo=flask&logoColor=white)
[![CI](https://github.com/LEX310Dex/td3-moe-mimo-beamforming/actions/workflows/ci.yml/badge.svg)](https://github.com/LEX310Dex/td3-moe-mimo-beamforming/actions/workflows/ci.yml)

<img src="docs/app-live-episode.jpg" alt="Live demo: TD3-MoE episode at medium SNR with MMSE-dominant routing, instantaneous SNR and mixture weights" width="100%">

*Master's thesis project · École Nationale Polytechnique d'Oran (2026)*

</div>

---

## The problem

Multi-user MIMO is a cornerstone of 5G. The classical linear precoders each win in different conditions:
- **ZF** cancels interference and dominates at high SNR.
- **MMSE** balances noise and interference, which helps at low SNR.
- **MRT** maximises signal power when noise dominates.

All three are *static*: derived analytically and blind to how the channel evolves. Picking one fixes the trade-off in advance.

**This project learns the choice.** A TD3 agent observes the channel state at every step and outputs a **mixture** of ZF / MMSE / MRT plus a per-user power allocation. It is trained in a 3GPP TR 38.901-compliant Urban Macro environment, with no prior knowledge of which precoder is best.

## Results

All strategies were evaluated on the **same 200 independent channel realizations** (10 seeds × 20 episodes × 100 steps), with a 16×2 MIMO system, 4 users, 3.5 GHz and SNR drawn from 5–20 dB.

<img src="results/benchmark_thesis.png" alt="Mean sum rate with inter-seed standard deviation for all eight strategies: TD3-MoE 33.434 bits/s/Hz, 1.3 % below ZF and 1.0 % below MMSE" width="100%">

| Strategy | Mean sum rate (bits/s/Hz) | Std across seeds | Jain fairness |
|---|---|---|---|
| Pure ZF *(analytical)* | 33.89 | 0.44 | 0.989 |
| Pure MMSE *(analytical)* | 33.77 | 0.47 | 0.988 |
| **TD3-MoE (this work)** | **33.43** | **0.36** *(lowest)* | 0.976 |
| Fixed blends (MMSE-, ZF-, MRT-heavy) | 22.80 – 29.89 | 0.41 – 0.66 | ≈ 0.986 |
| Uniform blend | 25.27 | 0.61 | 0.987 |
| Pure MRT *(analytical)* | 16.54 | 0.43 | 0.982 |

**What this shows:**
- **99 % of the analytical optimum, learned from scratch.** TD3-MoE is within 1.3 % of ZF and 1.0 % of MMSE, without being told which precoder suits which channel.
- **+32 % over uniform blending, and better than every fixed mixture.** Learning *when* to mix is worth far more than any static mix.
- **Most stable strategy.** It has the lowest seed-to-seed standard deviation (0.36) of all eight.
- **Honest ceiling.** On average sum rate it does not beat the best single analytical precoder. Its gain is adaptability without hand-tuning, at a small cost in fairness (0.976 vs 0.989; all strategies stay above the 0.95 5G QoS threshold).

### What the agent learned

<img src="results/routing_by_snr.png" alt="Learned mixture weights per SNR regime: ZF 87 % at high SNR, MMSE 51 % at medium SNR, MMSE 40 % at low SNR" width="72%">

The routing policy that emerged is consistent with information theory:
- **ZF at high SNR:** 87 % of the mixture weight.
- **MMSE-reinforced at low and medium SNR:** 40–51 %.
- **MRT almost never used:** 0.02 %.

Decisions are near-discrete (**90.7 %** of steps put more than 80 % weight on one expert), and the agent switches expert on **45.6 %** of steps as conditions change. A static precoder can't do this.

### Training

<img src="results/training_three_phases.png" alt="TD3-MoE evaluation sum rate over 140k training steps in three phases, closing the gap to pure ZF from −20 % to about −1 %" width="100%">

Training runs in three phases over 140k steps. Evaluated sum rate climbs from the uniform-blend level (26.2) to within about 1 % of pure ZF (33.9); the lower panel tracks the gap to ZF.

<details>
<summary><b>Episode-level training progress</b></summary>
<br>
<img src="results/training_progress.png" alt="Per-episode sum rate during training, raw and smoothed, against uniform blend and pure ZF" width="80%">
</details>

## Architecture

```mermaid
flowchart LR
    S[Channel state<br/>28-D: CSI features, SNR,<br/>user geometry, history] --> E[Multimodal<br/>context encoder]
    E --> A[Multi-head attention<br/>4 heads]
    A --> R[Differentiable router]
    R --> X1[Expert: low SNR]
    R --> X2[Expert: mid SNR]
    R --> X3[Expert: high SNR]
    X1 & X2 & X3 --> O[Action 7-D<br/>ZF/MMSE/MRT mixture + 4 user powers]
    O --> P[Mixed precoder]
    P --> ENV[3GPP UMa MU-MIMO<br/>sum rate + fairness reward]
    ENV -->|TD3: twin critics,<br/>delayed policy updates| E
```

| Component | Detail |
|---|---|
| **Environment** | Gymnasium env over a 3GPP TR 38.901 Urban Macro channel (`channel_V3.py`): 16 Tx × 2 Rx, 4 mobile users, 200 m cell, 3.5 GHz, SNR 5–20 dB |
| **Action** | 7-D: mixture weights over ZF / MMSE / MRT (simplex) + per-user power allocation |
| **Reward** | Sum rate, with fairness (Jain) and diversity bonuses |
| **Actor** | Context-aware MoE actor (`INTELECT.py`): multimodal context encoder → 4-head attention → differentiable routing over 3 SNR-specialised experts (194 k params) |
| **Learning** | TD3 ensemble agent (`AGENT_META.py`): twin critics, target smoothing, delayed actor updates, replay buffer (228 k critic params) |
| **Selection** | 3 candidate checkpoints compared on 10 seeds; the chosen one won head-to-head on 7/10 |

## Interactive demo

<img src="docs/app-live-charts.jpg" alt="Live episode: instantaneous SNR, current MoE routing weights and real-time sum rate of TD3-MoE against pure ZF and pure MMSE" width="100%">

<img src="docs/app-episode-results.jpg" alt="Episode summary: cumulative decision distribution and per-episode results for TD3-MoE, ZF, MMSE and uniform blend" width="100%">

*One 100-step demo episode (seed 99, medium SNR). Here TD3-MoE edges out both static precoders (34.62 vs 34.60 / 34.58 bits/s/Hz). Single episodes vary; the multi-seed results above are the reference.*

```bash
python app/BACK.py          # → http://localhost:5000   (needs the trained checkpoint, see models/)
```

- **Live episode:** step-by-step routing, instantaneous SNR, per-step mixture weights and sum rate against static precoders, with SNR-regime presets.
- **Multi-condition benchmark:** streams a fresh multi-seed benchmark (5–10 seeds) live against the thesis reference results.

> The live-episode tab first replays a fixed queue of demonstration seeds per SNR regime (`PRESET_SEEDS` in `app/BACK.py`), then falls back to random seeds. Use the benchmark tab, or `analysis/benchmark_multiseed.py`, for unbiased figures.

## Reproduce

```bash
pip install -r requirements.txt                          # PyTorch for your platform first
python -m pytest -q tests/test_smoke.py                  # env + agent, no checkpoint needed
python results/make_charts.py                            # routing chart from committed results

python -m drl_mimo_project.src.training.META_pipe        # train (~140k steps)
python analysis/benchmark_multiseed.py                   # 10 seeds × 20 episodes, all strategies
python analysis/switching_analysis.py                    # routing behaviour per SNR regime
python analysis/snr_sweep.py                             # ZF / MMSE / MRT vs SNR
```

## Project structure

```text
.
├── drl_mimo_project/src/
│   ├── channel_models/channel_V3.py      # 3GPP TR 38.901 UMa MU-MIMO channel
│   ├── environments/META_ENV.py          # Gymnasium env: precoder mixing + power allocation
│   ├── beamforming/deep_rl/INTELECT.py   # context encoder, attention, MoE actor
│   ├── beamforming/deep_rl/AGENT_META.py # TD3 ensemble agent + replay buffer
│   └── training/META_pipe.py             # training pipeline (TensorBoard, checkpoints)
├── analysis/                             # multi-seed benchmark, switching analysis, SNR sweep, model audit
├── app/                                  # Flask backend + interactive front end
├── results/                              # benchmark/switching/SNR JSON, benchmark + training figures, routing chart
├── models/                               # checkpoints go here (not distributed)
└── tests/                                # smoke test (CI)
```

## Author & license

**Walid Slimani**, AI / ML engineer and AI PhD researcher, ELTE Budapest. Master's thesis *"Routage Expert par Attention pour le Beamforming MIMO Multi-utilisateurs via Apprentissage par Renforcement"*, École Nationale Polytechnique d'Oran – Maurice Audin, 2026.

© 2026 Walid Slimani, all rights reserved. See [LICENSE](LICENSE). Trained weights are not included.

<div align="center">
<br>

[Portfolio](https://walid-slimani.vercel.app) · [LinkedIn](https://www.linkedin.com/in/walidslimani310)

</div>
