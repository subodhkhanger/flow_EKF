from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from flows import FlowBasedFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate evaluation plots.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/simulation.npz"),
        help="Dataset produced during simulation.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing evaluation artifacts.",
    )
    parser.add_argument(
        "--flow-checkpoint",
        type=Path,
        default=Path("models/flow_filter.pt"),
        help="Trained flow checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("plots"),
        help="Destination for generated figures.",
    )
    parser.add_argument(
        "--sequence-index",
        type=int,
        default=0,
        help="Trajectory index to visualise.",
    )
    parser.add_argument(
        "--time-index",
        type=int,
        default=50,
        help="Timestep to visualise posterior samples.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2000,
        help="Number of flow samples for posterior plot.",
    )
    return parser.parse_args()


def covariance_ellipse(
    mean: np.ndarray,
    cov: np.ndarray,
    n_std: float = 2.0,
    **kwargs,
) -> Ellipse:
    vals, vecs = np.linalg.eigh(cov[:2, :2])
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    return Ellipse(xy=mean[:2], width=width, height=height, angle=angle, **kwargs)


def plot_trajectory(
    ground_truth: np.ndarray,
    ekf_mean: np.ndarray,
    flow_mean: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(ground_truth[:, 0], ground_truth[:, 1], label="Ground Truth", color="k")
    ax.plot(ekf_mean[:, 0], ekf_mean[:, 1], label="EKF", color="tab:red")
    ax.plot(flow_mean[:, 0], flow_mean[:, 1], label="Flow Filter", color="tab:blue")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Trajectory Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_posterior(
    priors: np.ndarray,
    measurements: np.ndarray,
    ekf_mean: np.ndarray,
    ekf_cov: np.ndarray,
    flow_model: FlowBasedFilter,
    ground_truth: np.ndarray,
    output_path: Path,
    num_samples: int,
) -> None:
    context = np.concatenate([priors, measurements], axis=-1)
    samples = flow_model.sample(context, num_samples=num_samples)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(samples[:, 0], samples[:, 1], s=4, alpha=0.2, label="Flow Samples")
    ellipse = covariance_ellipse(
        ekf_mean,
        ekf_cov,
        n_std=2.0,
        edgecolor="tab:red",
        facecolor="none",
        linewidth=2.0,
    )
    ax.add_patch(ellipse)
    ax.scatter(
        [ekf_mean[0]], [ekf_mean[1]], color="tab:red", label="EKF Mean", s=60, marker="x"
    )
    ax.scatter(
        [ground_truth[0]],
        [ground_truth[1]],
        color="k",
        label="Ground Truth",
        s=60,
        marker="*",
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Posterior Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_error_curves(
    ground_truth: np.ndarray,
    ekf_mean: np.ndarray,
    flow_mean: np.ndarray,
    output_path: Path,
) -> None:
    ekf_error = np.sqrt(((ekf_mean[..., :2] - ground_truth[..., :2]) ** 2).sum(axis=-1))
    flow_error = np.sqrt(((flow_mean[..., :2] - ground_truth[..., :2]) ** 2).sum(axis=-1))
    ekf_rmse = ekf_error.mean(axis=0)
    flow_rmse = flow_error.mean(axis=0)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ekf_rmse, label="EKF RMSE", color="tab:red")
    ax.plot(flow_rmse, label="Flow RMSE", color="tab:blue")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Position RMSE")
    ax.set_title("Position RMSE per Timestep")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    eval_path = args.results_dir / "evaluation.npz"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Missing evaluation artefacts at {eval_path}. Run evaluation first."
        )

    evaluation = np.load(eval_path)
    dataset = np.load(args.dataset)

    ground_truth = evaluation["ground_truth"]
    ekf_means = evaluation["ekf_means"]
    flow_means = evaluation["flow_means"]
    ekf_covs = evaluation["ekf_covs"]
    priors = dataset["priors"]
    measurements = dataset["measurements"]

    flow_model = FlowBasedFilter.load(str(args.flow_checkpoint))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    seq = args.sequence_index
    time_idx = min(args.time_index, ground_truth.shape[1] - 1)

    plot_trajectory(
        ground_truth[seq],
        ekf_means[seq],
        flow_means[seq],
        args.output_dir / "trajectory_comparison.png",
    )
    plot_posterior(
        priors[seq, time_idx],
        measurements[seq, time_idx],
        ekf_means[seq, time_idx],
        ekf_covs[seq, time_idx],
        flow_model,
        ground_truth[seq, time_idx],
        args.output_dir / "posterior_comparison.png",
        num_samples=args.samples,
    )
    plot_error_curves(
        ground_truth,
        ekf_means,
        flow_means,
        args.output_dir / "error_metrics.png",
    )
    print(f"Plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()

