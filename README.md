# Staggered Environment Resets Improve Massively Parallel On-Policy Reinforcement Learning

## Abstract:

Massively parallel GPU simulation environments have accelerated reinforcement
learning (RL) research by enabling fast data collection for on-policy RL algorithms
like Proximal Policy Optimization (PPO). To maximize throughput, it is common
to use short rollouts per policy update, increasing the update-to-data (UTD) ra-
tio. However, we find that, in this setting, standard synchronous resets introduce
harmful nonstationarity, skewing the learning signal and destabilizing training. We
introduce staggered resets, a simple yet effective technique where environments are
initialized and reset at varied points within the task horizon. This yields training
batches with greater temporal diversity, reducing the nonstationarity induced by
synchronized rollouts. We characterize dimensions along which RL environments
can benefit significantly from staggered resets through illustrative toy environ-
ments. We then apply this technique to challenging high-dimensional robotics
environments, achieving significantly higher sample efficiency, faster wall-clock
convergence, and stronger final performance. Finally, this technique scales better
with more parallel environments compared to naive synchronized rollouts.

It includes:
- `maniskill/ppo_fast.py`: main ManiSkill PPO trainer with **staggered resets on/off** toggle.
- `toy/fluid.py`: toy ablation for **progression probability** (`pprog`, Figure 2c).
- `toy/steps_saturate.py`: toy ablations for **horizon length** (`H`, Figure 2a) and **reset stochasticity** (`lambda_R`, Figure 2b).
- `toy/plot_master.py`: publication-style plotting utility for all toy ablation outputs.
- `toy/toy_core.py`: shared toy environment + PPO training code used by both toy runners.

## 1) Setup

### Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r public_release/requirements.txt
```

### ManiSkill assets (only needed for `maniskill/ppo_fast.py`)
Download assets for the task(s) you run. Example:
```bash
python -m mani_skill.utils.download_asset StackCube-v1
```

## 2) Run ManiSkill PPO (staggered vs non-staggered)

From repo root:

### Non-staggered baseline
```bash
python public_release/maniskill/ppo_fast.py \
  --env_id=StackCube-v1 \
  --num_envs=4096 \
  --num_steps=8 \
  --num_eval_steps=50 \
  --update_epochs=12 \
  --gamma=0.8 \
  --gae_lambda=0.9
```

### Staggered resets enabled
```bash
python public_release/maniskill/ppo_fast.py \
  --env_id=StackCube-v1 \
  --num_envs=4096 \
  --num_steps=8 \
  --num_eval_steps=50 \
  --update_epochs=12 \
  --gamma=0.8 \
  --gae_lambda=0.9 \
  --staggered_resets=uniform_2
```

## 3) Run toy ablations

Run commands from `public_release/toy` (or keep full paths if running from repo root).

### A) Progression probability ablation (Figure 2c)
```bash
python fluid.py \
  --seeds 42,123,999 \
  --staggered-mode both
```

Output:
- `results_prog_prob_experiment/organized_prog_prob_experiment_results.npz`
- `results_prog_prob_experiment/all_runs_prog_prob.npy`

### B) Horizon length ablation (Figure 2a)
```bash
python steps_saturate.py \
  --ablation horizon \
  --seeds 42,123,999 \
  --staggered-mode both
```

Output:
- `results_horizon_experiment/organized_horizon_experiment_results.npz`
- `results_horizon_experiment/all_horizon_experiment_runs.npy`

### C) Reset stochasticity ablation (Figure 2b)
```bash
python steps_saturate.py \
  --ablation reset \
  --seeds 42,123,999 \
  --staggered-mode both
```

Output:
- `results_reset_experiment/organized_reset_experiment_results.npz`
- `results_reset_experiment/all_reset_experiment_runs.npy`

## 4) Plot results

### Progression (`pprog`)
```bash
python plot_master.py \
  --experiment prog_prob \
  --results-file results_prog_prob_experiment/organized_prog_prob_experiment_results.npz \
  --output-dir publication_plots
```

### Horizon (`H`)
```bash
python plot_master.py \
  --experiment horizon \
  --results-file results_horizon_experiment/organized_horizon_experiment_results.npz \
  --output-dir publication_plots
```

### Reset homogeneity (`lambda_R`)
```bash
python plot_master.py \
  --experiment reset \
  --results-file results_reset_experiment/organized_reset_experiment_results.npz \
  --output-dir publication_plots
```

Generated plots are saved as both `.png` and `.pdf`.

## 5) Notes

- Toy defaults match the paper ablation settings:
  - Figure 2a: vary `H`, fixed `K=5`, `L=5`, `pprog=0.5`, `lambda_R=0`.
  - Figure 2b: vary `lambda_R`, fixed `H=50`, `K=5`, `L=5`, `pprog=1.0`.
  - Figure 2c: vary `pprog`, fixed `H=200`, `K=5`, `L=5`, `lambda_R=0`.
- Use `--device cpu` in toy scripts for CPU-only execution.
- For quicker smoke tests, reduce `--total-updates` and/or `--num-envs`.
