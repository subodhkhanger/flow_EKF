from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import Normalize

from flows import FlowBasedFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate EKF vs flow posterior heatmaps over time."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/simulation.npz"),
        help="Path to the simulator dataset (NPZ).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/evaluation.npz"),
        help="Evaluation artefacts produced by main.py --evaluate.",
    )
    parser.add_argument(
        "--flow-checkpoint",
        type=Path,
        default=Path("models/flow_filter.pt"),
        help="Trained flow checkpoint used for sampling.",
    )
    parser.add_argument(
        "--sequence-index",
        type=int,
        default=0,
        help="Trajectory index to animate.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2000,
        help="Number of flow samples per frame.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=80,
        help="Number of bins per axis for the density grid.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=12.0,
        help="Frames per second for the saved animation.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output resolution for the animation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/posterior_heatmap_animation.mp4"),
        help="Destination for the animation (mp4 or gif).",
    )
    parser.add_argument(
        "--use-dataset-priors",
        action="store_true",
        help="Condition the flow on stored simulator priors instead of recursive flow estimates.",
    )
    return parser.parse_args()


def load_sequence(
    dataset_path: Path,
    results_path: Path,
    sequence_index: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = np.load(dataset_path)
    results = np.load(results_path)

    states = dataset["states"][sequence_index]
    priors = dataset["priors"][sequence_index]
    measurements = dataset["measurements"][sequence_index]
    ekf_means = results["ekf_means"][sequence_index]
    ekf_covs = results["ekf_covs"][sequence_index]
    return states, priors, measurements, ekf_means, ekf_covs


def gaussian_pdf(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
) -> np.ndarray:
    cov_2d = cov[:2, :2]
    cov_2d = cov_2d + np.eye(2) * 1e-6
    inv_cov = np.linalg.inv(cov_2d)
    det_cov = np.linalg.det(cov_2d)
    diff = np.stack([grid_x - mean[0], grid_y - mean[1]], axis=-1)
    exponent = np.einsum("...i,ij,...j->...", diff, inv_cov, diff)
    norm = 1.0 / (2.0 * np.pi * np.sqrt(det_cov))
    return norm * np.exp(-0.5 * exponent)


def histogram_density(
    samples: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    hist, _, _ = np.histogram2d(
        samples[:, 0],
        samples[:, 1],
        bins=(x_edges, y_edges),
    )
    bin_area = np.diff(x_edges)[0] * np.diff(y_edges)[0]
    density = hist.T / (samples.shape[0] * bin_area)
    return density


def main() -> None:
    args = parse_args()
    states, priors, measurements, ekf_means, ekf_covs = load_sequence(
        args.dataset, args.results, args.sequence_index
    )

    flow_model = FlowBasedFilter.load(str(args.flow_checkpoint))
    num_steps = states.shape[0]

    all_points = np.concatenate([states[:, :2], ekf_means[:, :2]], axis=0)
    x_min, y_min = all_points.min(axis=0) - 0.5
    x_max, y_max = all_points.max(axis=0) + 0.5

    grid_size = max(args.grid_size, 20)
    x_edges = np.linspace(x_min, x_max, grid_size + 1)
    y_edges = np.linspace(y_min, y_max, grid_size + 1)
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
    grid_x, grid_y = np.meshgrid(x_centres, y_centres)

    fig, (ax_ekf, ax_flow) = plt.subplots(
        1, 2, figsize=(10, 4), sharex=True, sharey=True, constrained_layout=True
    )
    norm = Normalize(vmin=0.0, vmax=None)

    ekf_img = ax_ekf.imshow(
        np.zeros((grid_size, grid_size)),
        extent=(x_min, x_max, y_min, y_max),
        origin="lower",
        cmap="viridis",
        norm=norm,
        interpolation="nearest",
    )
    flow_img = ax_flow.imshow(
        np.zeros((grid_size, grid_size)),
        extent=(x_min, x_max, y_min, y_max),
        origin="lower",
        cmap="magma",
        norm=norm,
        interpolation="nearest",
    )

    ax_ekf.set_title("EKF Gaussian posterior")
    ax_flow.set_title("Flow posterior samples")
    for ax in (ax_ekf, ax_flow):
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

    time_text = fig.text(0.5, 0.92, "", ha="center", va="center", fontsize=12)

    scatter_gt = ax_flow.plot([], [], marker="*", color="white", markersize=8, lw=0)[0]

    def init():
        ekf_img.set_data(np.zeros_like(ekf_img.get_array()))
        flow_img.set_data(np.zeros_like(flow_img.get_array()))
        time_text.set_text("")
        scatter_gt.set_data([], [])
        return ekf_img, flow_img, time_text, scatter_gt

    def update(frame: int):
        mean = ekf_means[frame, :2]
        cov = ekf_covs[frame]
        density_ekf = gaussian_pdf(grid_x, grid_y, mean, cov)
        ekf_img.set_data(density_ekf)
        norm.vmax = max(norm.vmax or 0.0, density_ekf.max())

        if args.use_dataset_priors:
            prior_mean = priors[frame]
        else:
            prior_mean = ekf_means[frame - 1] if frame > 0 else priors[0]
        measurement = measurements[frame]
        context = np.concatenate([prior_mean, measurement], axis=-1)
        samples = flow_model.sample(context, num_samples=args.samples)
        density_flow = histogram_density(samples, x_edges, y_edges)
        flow_img.set_data(density_flow)
        norm.vmax = max(norm.vmax, density_flow.max())

        scatter_gt.set_data([states[frame, 0]], [states[frame, 1]])
        time_text.set_text(f"timestep = {frame}")
        return ekf_img, flow_img, time_text, scatter_gt

    interval_ms = 1000.0 / args.fps
    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=num_steps,
        interval=interval_ms,
        blit=False,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=args.fps)
    else:
        writer = animation.FFMpegWriter(fps=args.fps)
    anim.save(str(args.output), writer=writer, dpi=args.dpi)
    print(f"Saved animation to {args.output}")


if __name__ == "__main__":
    main()
