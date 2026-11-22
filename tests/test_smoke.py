"""Smoke test: environment + TD3-MoE agent run end to end without a trained checkpoint.

Run from the repo root:  python -m pytest -q tests/test_smoke.py   (or: python tests/test_smoke.py)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from drl_mimo_project.src.environments.META_ENV import EnsembleMIMOEnv  # noqa: E402
from drl_mimo_project.src.beamforming.deep_rl.AGENT_META import EnsembleTD3Agent  # noqa: E402


def test_env_and_agent_episode():
    np.random.seed(0); torch.manual_seed(0)
    env = EnsembleMIMOEnv()
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape

    agent = EnsembleTD3Agent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0],
                             num_algorithms=3, num_users=env.num_users, learning_rate=1.5e-4)
    agent.actor.eval()
    rates = []
    for _ in range(5):
        with torch.no_grad():
            action, _ = agent.actor(torch.FloatTensor(obs).unsqueeze(0), temperature=0.0)
        a = action.cpu().numpy().flatten()
        blend = a[:3] / (a[:3].sum() + 1e-10)          # ZF / MMSE / MRT mixture weights
        power = a[3:] / (a[3:].sum() + 1e-10)          # per-user power allocation
        assert np.isclose(blend.sum(), 1.0, atol=1e-4) and (blend >= -1e-6).all()
        obs, reward, term, trunc, info = env.step(np.concatenate([blend, power]))
        assert np.isfinite(reward)
        rates.append(info.get("sum_rate", reward))
        if term or trunc:
            obs, _ = env.reset()
    assert all(np.isfinite(r) for r in rates)


if __name__ == "__main__":
    test_env_and_agent_episode()
    print("smoke test passed")
