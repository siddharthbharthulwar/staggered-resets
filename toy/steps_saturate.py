"""Horizon and reset-homogeneity toy ablations.

This script provides two ablation modes from Figure 2:
1) `horizon`: vary episode horizon H (Figure 2a).
2) `reset`: vary reset stochasticity lambda_R (Figure 2b).

Both modes compare staggered and non-staggered training.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from typing import Dict, List, Sequence

import numpy as np

from toy_core import (
    TrainConfig,
    parse_float_list,
    parse_int_list,
    staggered_modes,
    summarize_matrix,
    train_single_seed,
)


DEFAULT_HORIZONS = "50,100,200,300,400,500"
DEFAULT_RESET_LAMBDAS = "0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0"
DEFAULT_SEEDS = "42,123,999"


def _build_split_summary(values_matrix: np.ndarray, seeds: List[int]) -> Dict[str, object]:
    means, stds = summarize_matrix(values_matrix)
    return {
        "returns_by_seed": {int(seed): values_matrix[i].tolist() for i, seed in enumerate(seeds)},
        "mean_returns": means,
        "std_returns": stds,
    }


def _run_sweep(
    sweep_values: Sequence[float],
    seeds: List[int],
    modes: List[bool],
    base_cfg: TrainConfig,
    set_value_fn,
    device: str | None,
) -> Dict[bool, Dict[str, np.ndarray]]:
    returns = {
        False: np.full((len(seeds), len(sweep_values)), np.nan, dtype=float),
        True: np.full((len(seeds), len(sweep_values)), np.nan, dtype=float),
    }
    successes = {
        False: np.full((len(seeds), len(sweep_values)), np.nan, dtype=float),
        True: np.full((len(seeds), len(sweep_values)), np.nan, dtype=float),
    }

    raw_runs: List[Dict[str, object]] = []

    for value_idx, value in enumerate(sweep_values):
        for staggered in modes:
            for seed_idx, seed in enumerate(seeds):
                cfg = set_value_fn(base_cfg, value, staggered)
                result = train_single_seed(cfg, seed=seed, device=device)
                raw_runs.append(result)

                returns[staggered][seed_idx, value_idx] = result["final_test_results"]["avg_return"]
                successes[staggered][seed_idx, value_idx] = result["final_test_results"]["success_rate"]

                print(
                    f"[value={value}] staggered={staggered} seed={seed} "
                    f"return={returns[staggered][seed_idx, value_idx]:.4f} "
                    f"success={successes[staggered][seed_idx, value_idx]:.4f}",
                    flush=True,
                )

    return {
        False: {"returns": returns[False], "successes": successes[False]},
        True: {"returns": returns[True], "successes": successes[True]},
        "raw_runs": raw_runs,
    }


def run_horizon_ablation(args: argparse.Namespace) -> Dict[str, object]:
    horizons = [int(x) for x in parse_float_list(args.horizon_lengths)]
    seeds = parse_int_list(args.seeds)
    modes = staggered_modes(args.staggered_mode)

    # Figure 2(a) defaults from the paper appendix.
    base_cfg = TrainConfig(
        max_steps=200,  # overwritten per sweep value
        block_length=5,
        num_categories=args.num_categories,
        num_envs=args.num_envs,
        num_eval_envs=args.num_eval_envs,
        rollout_steps=5,
        total_updates=args.total_updates,
        learning_rate=args.learning_rate,
        progression_prob=0.5,
        k_correct_for_mastery=args.k_correct_for_mastery,
        reset_stochasticity_lambda=0.0,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        target_kl=args.target_kl,
    )

    def _set_value(cfg: TrainConfig, horizon: int, staggered: bool) -> TrainConfig:
        return replace(cfg, max_steps=int(horizon), apply_staggered=staggered)

    sweep = _run_sweep(horizons, seeds, modes, base_cfg, _set_value, args.device)

    results = {
        "horizon_lengths": np.array(horizons, dtype=int),
        "seeds": np.array(seeds, dtype=int),
        "fixed_progression_prob": float(base_cfg.progression_prob),
        "fixed_reset_lambda": float(base_cfg.reset_stochasticity_lambda),
        "fixed_rollout_steps": int(base_cfg.rollout_steps),
        "staggered": _build_split_summary(sweep[True]["returns"], seeds),
        "non_staggered": _build_split_summary(sweep[False]["returns"], seeds),
        "staggered_success": _build_split_summary(sweep[True]["successes"], seeds),
        "non_staggered_success": _build_split_summary(sweep[False]["successes"], seeds),
    }

    os.makedirs(args.output_dir, exist_ok=True)
    organized_npz = os.path.join(args.output_dir, "organized_horizon_experiment_results.npz")
    raw_npy = os.path.join(args.output_dir, "all_horizon_experiment_runs.npy")

    np.savez(
        organized_npz,
        horizon_lengths=results["horizon_lengths"],
        seeds=results["seeds"],
        fixed_progression_prob=results["fixed_progression_prob"],
        fixed_reset_lambda=results["fixed_reset_lambda"],
        fixed_rollout_steps=results["fixed_rollout_steps"],
        staggered=np.array(results["staggered"], dtype=object),
        non_staggered=np.array(results["non_staggered"], dtype=object),
        staggered_success=np.array(results["staggered_success"], dtype=object),
        non_staggered_success=np.array(results["non_staggered_success"], dtype=object),
    )
    np.save(raw_npy, np.array(sweep["raw_runs"], dtype=object))

    print(f"Saved organized horizon results to {organized_npz}", flush=True)
    print(f"Saved raw run records to {raw_npy}", flush=True)
    return results


def run_reset_ablation(args: argparse.Namespace) -> Dict[str, object]:
    reset_lambdas = parse_float_list(args.reset_lambdas)
    seeds = parse_int_list(args.seeds)
    modes = staggered_modes(args.staggered_mode)

    # Figure 2(b) defaults from the paper appendix.
    base_cfg = TrainConfig(
        max_steps=50,
        block_length=5,
        num_categories=args.num_categories,
        num_envs=args.num_envs,
        num_eval_envs=args.num_eval_envs,
        rollout_steps=5,
        total_updates=args.total_updates,
        learning_rate=args.learning_rate,
        progression_prob=1.0,
        k_correct_for_mastery=args.k_correct_for_mastery,
        reset_stochasticity_lambda=0.0,  # overwritten per sweep value
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        target_kl=args.target_kl,
    )

    def _set_value(cfg: TrainConfig, reset_lambda: float, staggered: bool) -> TrainConfig:
        return replace(cfg, reset_stochasticity_lambda=float(reset_lambda), apply_staggered=staggered)

    sweep = _run_sweep(reset_lambdas, seeds, modes, base_cfg, _set_value, args.device)

    results = {
        "reset_lambdas": np.array(reset_lambdas, dtype=float),
        "seeds": np.array(seeds, dtype=int),
        "fixed_horizon": int(base_cfg.max_steps),
        "fixed_progression_prob": float(base_cfg.progression_prob),
        "fixed_rollout_steps": int(base_cfg.rollout_steps),
        "staggered": _build_split_summary(sweep[True]["returns"], seeds),
        "non_staggered": _build_split_summary(sweep[False]["returns"], seeds),
        "staggered_success": _build_split_summary(sweep[True]["successes"], seeds),
        "non_staggered_success": _build_split_summary(sweep[False]["successes"], seeds),
    }

    os.makedirs(args.output_dir, exist_ok=True)
    organized_npz = os.path.join(args.output_dir, "organized_reset_experiment_results.npz")
    raw_npy = os.path.join(args.output_dir, "all_reset_experiment_runs.npy")

    np.savez(
        organized_npz,
        reset_lambdas=results["reset_lambdas"],
        seeds=results["seeds"],
        fixed_horizon=results["fixed_horizon"],
        fixed_progression_prob=results["fixed_progression_prob"],
        fixed_rollout_steps=results["fixed_rollout_steps"],
        staggered=np.array(results["staggered"], dtype=object),
        non_staggered=np.array(results["non_staggered"], dtype=object),
        staggered_success=np.array(results["staggered_success"], dtype=object),
        non_staggered_success=np.array(results["non_staggered_success"], dtype=object),
    )
    np.save(raw_npy, np.array(sweep["raw_runs"], dtype=object))

    print(f"Saved organized reset results to {organized_npz}", flush=True)
    print(f"Saved raw run records to {raw_npy}", flush=True)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run horizon/reset toy ablations.")
    parser.add_argument("--ablation", choices=["horizon", "reset"], required=True)
    parser.add_argument("--seeds", type=str, default=DEFAULT_SEEDS)
    parser.add_argument("--staggered-mode", choices=["both", "staggered", "non_staggered"], default="both")
    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--horizon-lengths", type=str, default=DEFAULT_HORIZONS)
    parser.add_argument("--reset-lambdas", type=str, default=DEFAULT_RESET_LAMBDAS)

    # Shared training knobs.
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--num-eval-envs", type=int, default=128)
    parser.add_argument("--num-categories", type=int, default=20)
    parser.add_argument("--k-correct-for-mastery", type=int, default=3)
    parser.add_argument("--total-updates", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--target-kl", type=float, default=0.015)
    parser.add_argument("--device", type=str, default=None, help="e.g. 'cpu' or 'cuda:0'")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.output_dir is None:
        if args.ablation == "horizon":
            args.output_dir = "results_horizon_experiment"
        else:
            args.output_dir = "results_reset_experiment"

    if args.ablation == "horizon":
        run_horizon_ablation(args)
    else:
        run_reset_ablation(args)


if __name__ == "__main__":
    main()
