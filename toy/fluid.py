"""Progression-probability ablation for toy staggered-reset experiments.

This script reproduces the Figure 2(c)-style toy ablation:
- Sweep progression probability `pprog`.
- Compare staggered vs non-staggered rollouts.
- Save organized results for downstream plotting.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from typing import Dict, List

import numpy as np

from toy_core import (
    TrainConfig,
    parse_float_list,
    parse_int_list,
    staggered_modes,
    summarize_matrix,
    train_single_seed,
)


DEFAULT_PROGRESSION_PROBS = "0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0"
DEFAULT_SEEDS = "42,123,999"


def _build_split_summary(values_matrix: np.ndarray, seeds: List[int]) -> Dict[str, object]:
    means, stds = summarize_matrix(values_matrix)
    return {
        "returns_by_seed": {int(seed): values_matrix[i].tolist() for i, seed in enumerate(seeds)},
        "mean_returns": means,
        "std_returns": stds,
    }


def run_progression_ablation(args: argparse.Namespace) -> Dict[str, object]:
    progression_probs = parse_float_list(args.progression_probs)
    seeds = parse_int_list(args.seeds)
    modes = staggered_modes(args.staggered_mode)

    # Figure 2(c) defaults from the paper appendix.
    base_cfg = TrainConfig(
        max_steps=200,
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

    # Matrices are indexed [seed_idx, progression_prob_idx].
    returns = {
        False: np.full((len(seeds), len(progression_probs)), np.nan, dtype=float),
        True: np.full((len(seeds), len(progression_probs)), np.nan, dtype=float),
    }
    successes = {
        False: np.full((len(seeds), len(progression_probs)), np.nan, dtype=float),
        True: np.full((len(seeds), len(progression_probs)), np.nan, dtype=float),
    }

    raw_runs: List[Dict[str, object]] = []

    for prob_idx, pprog in enumerate(progression_probs):
        for staggered in modes:
            for seed_idx, seed in enumerate(seeds):
                cfg = replace(base_cfg, progression_prob=pprog, apply_staggered=staggered)
                result = train_single_seed(cfg, seed=seed, device=args.device)
                raw_runs.append(result)

                returns[staggered][seed_idx, prob_idx] = result["final_test_results"]["avg_return"]
                successes[staggered][seed_idx, prob_idx] = result["final_test_results"]["success_rate"]

                print(
                    f"[pprog={pprog:.2f}] staggered={staggered} seed={seed} "
                    f"return={returns[staggered][seed_idx, prob_idx]:.4f} "
                    f"success={successes[staggered][seed_idx, prob_idx]:.4f}",
                    flush=True,
                )

    results = {
        "progression_probs": np.array(progression_probs, dtype=float),
        "seeds": np.array(seeds, dtype=int),
        "fixed_horizon": int(base_cfg.max_steps),
        "fixed_rollout_steps": int(base_cfg.rollout_steps),
        "fixed_reset_lambda": float(base_cfg.reset_stochasticity_lambda),
        "staggered": _build_split_summary(returns[True], seeds),
        "non_staggered": _build_split_summary(returns[False], seeds),
        "staggered_success": _build_split_summary(successes[True], seeds),
        "non_staggered_success": _build_split_summary(successes[False], seeds),
    }

    os.makedirs(args.output_dir, exist_ok=True)
    organized_npz = os.path.join(args.output_dir, "organized_prog_prob_experiment_results.npz")
    raw_npy = os.path.join(args.output_dir, "all_runs_prog_prob.npy")

    np.savez(
        organized_npz,
        progression_probs=results["progression_probs"],
        seeds=results["seeds"],
        fixed_horizon=results["fixed_horizon"],
        fixed_rollout_steps=results["fixed_rollout_steps"],
        fixed_reset_lambda=results["fixed_reset_lambda"],
        staggered=np.array(results["staggered"], dtype=object),
        non_staggered=np.array(results["non_staggered"], dtype=object),
        staggered_success=np.array(results["staggered_success"], dtype=object),
        non_staggered_success=np.array(results["non_staggered_success"], dtype=object),
    )
    np.save(raw_npy, np.array(raw_runs, dtype=object))

    print(f"Saved organized results to {organized_npz}", flush=True)
    print(f"Saved raw run records to {raw_npy}", flush=True)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run progression-probability toy ablation.")
    parser.add_argument("--progression-probs", type=str, default=DEFAULT_PROGRESSION_PROBS)
    parser.add_argument("--seeds", type=str, default=DEFAULT_SEEDS)
    parser.add_argument("--staggered-mode", choices=["both", "staggered", "non_staggered"], default="both")
    parser.add_argument("--output-dir", type=str, default="results_prog_prob_experiment")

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
    run_progression_ablation(args)


if __name__ == "__main__":
    main()
