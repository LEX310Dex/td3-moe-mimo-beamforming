# Model checkpoints

Trained weights are **not distributed** with this repository.

The code expects the selected checkpoint at:

```
models/best_ensemble_step_115000_rate_33.042.pth
```

or at any path given by the `TD3_MOE_MODEL` environment variable. `analysis/benchmark_multiseed.py`
also compares two further candidate checkpoints (`best_ensemble_step_115000_rate_33.877.pth`,
`best_ensemble_step_70000_rate_33.023.pth`).

To train your own: `python -m drl_mimo_project.src.training.META_pipe` (≈140k steps).
