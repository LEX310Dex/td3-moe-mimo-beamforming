"""Build README charts from the committed result files (no model or GPU needed).

  results/benchmark.png       mean sum rate ± std over 10 seeds x 20 episodes (200 channel realizations)
  results/routing_by_snr.png  learned ZF / MMSE / MRT mixture per SNR regime

Usage: python results/make_charts.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
bench = json.loads((HERE / "thesis_final_benchmark_multiseed.json").read_text())["aggregated"]
switch = json.loads((HERE / "drl_switching_analysis.json").read_text())

BG, FG, MUTED, GRID = "#0f172a", "#e2e8f0", "#94a3b8", "#1e293b"
ACCENT, ZF, MMSE, MRT = "#fbbf24", "#60a5fa", "#f472b6", "#fb923c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def style(ax):
    ax.set_facecolor(BG); ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


# ---- benchmark --------------------------------------------------------------
order = [("Pure ZF", "Pure ZF"), ("Pure MMSE", "Pure MMSE"), ("Model_#3_step115K_b", "TD3-MoE (ours)"),
         ("MMSE-Heavy", "MMSE-heavy"), ("ZF-Heavy", "ZF-heavy"), ("Uniform Blend", "Uniform blend"),
         ("MRT-Heavy", "MRT-heavy"), ("Pure MRT", "Pure MRT")]
means = [bench[k]["mean_rate"] for k, _ in order]
stds = [bench[k]["std_rate"] for k, _ in order]
colors = [ACCENT if "ours" in lab else ("#64748b" if k.startswith("Pure") else "#334155") for k, lab in order]

fig, ax = plt.subplots(figsize=(13, 5.2), facecolor=BG)
bars = ax.bar(range(len(order)), means, yerr=stds, color=colors, width=0.62,
              error_kw={"ecolor": MUTED, "elinewidth": 1.2, "capsize": 4})
for b, m in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, m + 0.9, f"{m:.2f}", ha="center", color=FG, fontsize=11, fontweight="bold")
ax.set_xticks(range(len(order)), [lab for _, lab in order], color=FG)
ax.set_ylabel("Mean sum rate (bits/s/Hz)", color=FG); ax.set_ylim(0, 40); style(ax)
ax.set_title("MU-MIMO precoding · 16×2, 4 users, 3GPP UMa, SNR 5–20 dB · 200 channel realizations (10 seeds × 20 episodes)",
             color=FG, fontsize=12, loc="left", pad=12)
fig.tight_layout(); fig.savefig(HERE / "benchmark.png", dpi=150, facecolor=BG); plt.close(fig)

# ---- routing by SNR -----------------------------------------------------------
regimes = ["Low", "Med", "High"]
labels = [f"{r} SNR\n{switch['per_snr'][r]['snr_range']}" for r in regimes]
w = {alg: [switch["per_snr"][r][alg] for r in regimes] for alg in ("ZF", "MMSE", "MRT")}
fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=BG)
bottom = [0.0] * 3
for alg, col in (("MMSE", MMSE), ("ZF", ZF), ("MRT", MRT)):
    ax.bar(labels, w[alg], bottom=bottom, color=col, width=0.55, label=alg)
    for i, v in enumerate(w[alg]):
        if v > 0.06:
            ax.text(i, bottom[i] + v / 2, f"{v:.0%}", ha="center", va="center", color=BG, fontweight="bold")
    bottom = [b + v for b, v in zip(bottom, w[alg])]
ax.set_ylim(0, 1); ax.set_ylabel("Mean mixture weight", color=FG); style(ax)
ax.tick_params(axis="x", colors=FG)
ax.legend(frameon=False, labelcolor=FG, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
ax.set_title(f"Learned routing · transition rate {switch['transition_rate']:.1%} · "
             f"near-pure decisions {1 - switch['switching']['mixed']:.1%}", color=FG, fontsize=12, loc="left", pad=12)
fig.tight_layout(); fig.savefig(HERE / "routing_by_snr.png", dpi=150, facecolor=BG); plt.close(fig)
print("saved results/benchmark.png, results/routing_by_snr.png")
