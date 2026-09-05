from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Ellipse
from evaluation_artifacts import load_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate EKF vs flow covariance ellipses along the trajectory."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/evaluation.npz"),
        help="Evaluation artefacts containing means and covariances.",
    )
    parser.add_argument(
        "--sequence-index",
        type=int,
        default=0,
        help="Trajectory index to animate.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=12.0,
        help="Frames per second for the animation.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output resolution.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/uncertainty_ellipses_animation.mp4"),
        help="Destination for the animation file (mp4 or gif).",
    )
    parser.add_argument(
        "--n-std",
        type=float,
        default=2.0,
        help="Number of standard deviations to visualise in the ellipses.",
    )
    return parser.parse_args()


def load_sequence(results_path: Path, sequence_index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = load_evaluation(results_path)
    ground_truth = data["ground_truth"][sequence_index]
    ekf_means = data["ekf_means"][sequence_index]
    flow_means = data["flow_means"][sequence_index]
    flow_covs = data["flow_covs"][sequence_index]
    ekf_covs = data["ekf_covs"][sequence_index]
    return ground_truth, ekf_means, flow_means, ekf_covs, flow_covs


def covariance_to_ellipse(mean: np.ndarray, cov: np.ndarray, n_std: float) -> Tuple[float, float, float]:
    cov_2d = cov[:2, :2] + np.eye(2) * 1e-6
    vals, vecs = np.linalg.eigh(cov_2d)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    return width, height, angle


def main() -> None:
    args = parse_args()
    (
        ground_truth,
        ekf_means,
        flow_means,
        ekf_covs,
        flow_covs,
    ) = load_sequence(args.results, args.sequence_index)

    num_steps = ground_truth.shape[0]
    all_points = np.concatenate([ground_truth[:, :2], ekf_means[:, :2], flow_means[:, :2]], axis=0)
    x_min, y_min = all_points.min(axis=0) - 0.5
    x_max, y_max = all_points.max(axis=0) + 0.5

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Uncertainty Ellipses: EKF vs Flow")

    (gt_line,) = ax.plot([], [], color="black", lw=2.0, label="Ground Truth")
    (ekf_path,) = ax.plot([], [], color="tab:red", lw=1.5, label="EKF mean")
    (flow_path,) = ax.plot([], [], color="tab:blue", lw=1.5, label="Flow mean")
    ekf_point = ax.scatter([], [], color="tab:red", s=40, zorder=3)
    flow_point = ax.scatter([], [], color="tab:blue", s=40, zorder=3)

    ekf_ellipse = Ellipse(
        (0.0, 0.0),
        width=0.0,
        height=0.0,
        angle=0.0,
        edgecolor="tab:red",
        facecolor="none",
        linewidth=2.0,
        alpha=0.8,
        zorder=2,
        label=f"EKF {args.n_std:.0f}σ",
    )
    flow_ellipse = Ellipse(
        (0.0, 0.0),
        width=0.0,
        height=0.0,
        angle=0.0,
        edgecolor="tab:blue",
        facecolor="none",
        linewidth=2.0,
        linestyle="--",
        alpha=0.8,
        zorder=2,
        label=f"Flow {args.n_std:.0f}σ",
    )
    ax.add_patch(ekf_ellipse)
    ax.add_patch(flow_ellipse)
    ax.legend(loc="upper right")

    text_box = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
    )

    def init():
        gt_line.set_data([], [])
        ekf_path.set_data([], [])
        flow_path.set_data([], [])
        empty_offsets = np.empty((0, 2))
        ekf_point.set_offsets(empty_offsets)
        flow_point.set_offsets(empty_offsets)
        ekf_ellipse.set_visible(False)
        flow_ellipse.set_visible(False)
        text_box.set_text("")
        return gt_line, ekf_path, flow_path, ekf_point, flow_point, ekf_ellipse, flow_ellipse, text_box

    def update(frame: int):
        gt_line.set_data(ground_truth[: frame + 1, 0], ground_truth[: frame + 1, 1])
        ekf_path.set_data(ekf_means[: frame + 1, 0], ekf_means[: frame + 1, 1])
        flow_path.set_data(flow_means[: frame + 1, 0], flow_means[: frame + 1, 1])
        ekf_point.set_offsets(ekf_means[frame, :2][None, :])
        flow_point.set_offsets(flow_means[frame, :2][None, :])

        width, height, angle = covariance_to_ellipse(ekf_means[frame], ekf_covs[frame], args.n_std)
        ekf_ellipse.center = ekf_means[frame, :2]
        ekf_ellipse.width = width
        ekf_ellipse.height = height
        ekf_ellipse.angle = angle
        ekf_ellipse.set_visible(True)

        width_f, height_f, angle_f = covariance_to_ellipse(flow_means[frame], flow_covs[frame], args.n_std)
        flow_ellipse.center = flow_means[frame, :2]
        flow_ellipse.width = width_f
        flow_ellipse.height = height_f
        flow_ellipse.angle = angle_f
        flow_ellipse.set_visible(True)

        ekf_err = np.linalg.norm(ekf_means[frame, :2] - ground_truth[frame, :2])
        flow_err = np.linalg.norm(flow_means[frame, :2] - ground_truth[frame, :2])
        text_box.set_text(
            f"t = {frame}\n"
            f"EKF err : {ekf_err:5.3f} m\n"
            f"Flow err: {flow_err:5.3f} m"
        )

        return gt_line, ekf_path, flow_path, ekf_point, flow_point, ekf_ellipse, flow_ellipse, text_box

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
