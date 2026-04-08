"""Plot helper for toy ablation result files.

Supported experiments:
- horizon (Figure 2a style)
- reset (Figure 2b style)
- prog_prob (Figure 2c style)
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


def setup_publication_style() -> None:
    """Set conservative publication-friendly matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.5,
            "lines.linewidth": 1.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load_results(path: str) -> Dict[str, object]:
    """Load `.npz` or `.npy` results into a plain dictionary."""
    if path.endswith(".npz"):
        data = np.load(path, allow_pickle=True)
        out: Dict[str, object] = {}
        for key in data.files:
            value = data[key]
            if isinstance(value, np.ndarray) and value.dtype == object and value.ndim == 0:
                out[key] = value.item()
            else:
                out[key] = value
        return out

    value = np.load(path, allow_pickle=True)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    raise ValueError(f"Unsupported .npy payload format in {path}")


def _extract_split(results: Dict[str, object], split_key: str) -> Tuple[np.ndarray, np.ndarray]:
    split = results[split_key]
    if isinstance(split, np.ndarray) and split.dtype == object:
        split = split.item()
    if not isinstance(split, dict):
        raise ValueError(f"Expected dict split for key '{split_key}', got {type(split)}")

    return np.asarray(split["mean_returns"], dtype=float), np.asarray(split["std_returns"], dtype=float)


def _plot_main_and_gap(
    x: np.ndarray,
    mean_non: np.ndarray,
    std_non: np.ndarray,
    mean_stag: np.ndarray,
    std_stag: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    prefix: str,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # Main plot.
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(x, mean_non, "o-", color="tab:blue", label="Non-Staggered")
    ax.fill_between(x, mean_non - std_non, mean_non + std_non, color="tab:blue", alpha=0.2)

    ax.plot(x, mean_stag, "o-", color="tab:red", label="Staggered")
    ax.fill_between(x, mean_stag - std_stag, mean_stag + std_stag, color="tab:red", alpha=0.2)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()

    main_png = os.path.join(output_dir, f"{prefix}_comparison.png")
    main_pdf = os.path.join(output_dir, f"{prefix}_comparison.pdf")
    fig.savefig(main_png)
    fig.savefig(main_pdf)
    plt.close(fig)

    # Gap plot (staggered minus non-staggered).
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    gap = mean_stag - mean_non
    gap_std = np.sqrt(std_stag**2 + std_non**2)
    ax.errorbar(x, gap, yerr=gap_std, fmt="D-", color="tab:purple", capsize=4, label="Staggered - Non-Staggered")
    ax.axhline(0.0, color="gray", linewidth=1.0, alpha=0.7)

    ax.set_xlabel(x_label)
    ax.set_ylabel("Performance Gap")
    ax.set_title(f"{title} (Gap)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()

    gap_png = os.path.join(output_dir, f"{prefix}_gap.png")
    gap_pdf = os.path.join(output_dir, f"{prefix}_gap.pdf")
    fig.savefig(gap_png)
    fig.savefig(gap_pdf)
    plt.close(fig)

    print(f"Saved: {main_png}")
    print(f"Saved: {main_pdf}")
    print(f"Saved: {gap_png}")
    print(f"Saved: {gap_pdf}")


def plot_horizon(results_file: str, output_dir: str) -> None:
    results = _load_results(results_file)

    x = np.asarray(results["horizon_lengths"], dtype=float)
    mean_stag, std_stag = _extract_split(results, "staggered")
    mean_non, std_non = _extract_split(results, "non_staggered")

    _plot_main_and_gap(
        x=x,
        mean_non=mean_non,
        std_non=std_non,
        mean_stag=mean_stag,
        std_stag=std_stag,
        x_label="Horizon Length (H)",
        y_label="Final Test Average Return",
        title="Toy Ablation: Horizon Length",
        prefix="horizon_length",
        output_dir=output_dir,
    )


def plot_reset(results_file: str, output_dir: str) -> None:
    results = _load_results(results_file)

    lambdas = np.asarray(results["reset_lambdas"], dtype=float)
    mean_stag, std_stag = _extract_split(results, "staggered")
    mean_non, std_non = _extract_split(results, "non_staggered")

    # Paper visualization convention: higher value means more homogeneous reset.
    x = 2.0 - lambdas
    order = np.argsort(x)

    _plot_main_and_gap(
        x=x[order],
        mean_non=mean_non[order],
        std_non=std_non[order],
        mean_stag=mean_stag[order],
        std_stag=std_stag[order],
        x_label="Reset Homogeneity (2 - λR)",
        y_label="Final Test Average Return",
        title="Toy Ablation: Reset Homogeneity",
        prefix="reset_heterogeneity",
        output_dir=output_dir,
    )


def plot_progression(results_file: str, output_dir: str) -> None:
    results = _load_results(results_file)

    x = np.asarray(results["progression_probs"], dtype=float)
    mean_stag, std_stag = _extract_split(results, "staggered")
    mean_non, std_non = _extract_split(results, "non_staggered")

    _plot_main_and_gap(
        x=x,
        mean_non=mean_non,
        std_non=std_non,
        mean_stag=mean_stag,
        std_stag=std_stag,
        x_label="Progression Probability (pprog)",
        y_label="Final Test Average Return",
        title="Toy Ablation: Progression Probability",
        prefix="prog_prob",
        output_dir=output_dir,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot toy ablation results.")
    parser.add_argument("--experiment", choices=["horizon", "reset", "prog_prob"], required=True)
    parser.add_argument("--results-file", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="publication_plots")
    return parser


def main() -> None:
    setup_publication_style()
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.results_file is None:
        if args.experiment == "horizon":
            args.results_file = "results_horizon_experiment/organized_horizon_experiment_results.npz"
        elif args.experiment == "reset":
            args.results_file = "results_reset_experiment/organized_reset_experiment_results.npz"
        else:
            args.results_file = "results_prog_prob_experiment/organized_prog_prob_experiment_results.npz"

    if not os.path.exists(args.results_file):
        raise FileNotFoundError(f"Results file not found: {args.results_file}")

    if args.experiment == "horizon":
        plot_horizon(args.results_file, args.output_dir)
    elif args.experiment == "reset":
        plot_reset(args.results_file, args.output_dir)
    else:
        plot_progression(args.results_file, args.output_dir)


if __name__ == "__main__":
    main()
