from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate EKF and flow localization trajectories for sharing."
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
        help="Path to the evaluation artefacts (NPZ).",
    )
    parser.add_argument(
        "--sequence-index",
        type=int,
        default=0,
        help="Trajectory index to animate.",
    )
    parser.add_argument(
        "--tail-length",
        type=int,
        default=15,
        help="How many recent steps to highlight for EKF/flow markers.",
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
        help="Dots per inch for the saved animation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/trajectory_animation.mp4"),
        help="Destination for the animation (mp4 or gif).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Flow vs EKF Localization",
        help="Title displayed on the animation.",
    )
    parser.add_argument(
        "--figure-size",
        type=float,
        nargs=2,
        default=(6.0, 6.0),
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches.",
    )
    return parser.parse_args()


def load_data(
    dataset_path: Path, results_path: Path, sequence_index: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    data = np.load(dataset_path)
    results = np.load(results_path)

    states = data["states"][sequence_index]
    ekf_means = results["ekf_means"][sequence_index]
    flow_means = results["flow_means"][sequence_index]
    dt = float(data["dt"])

    return states, ekf_means, flow_means, dt


def compute_bounds(*arrays: np.ndarray, margin: float = 0.5) -> Tuple[float, float, float, float]:
    stacked = np.concatenate(arrays, axis=0)
    x_min, y_min = np.min(stacked[:, 0]), np.min(stacked[:, 1])
    x_max, y_max = np.max(stacked[:, 0]), np.max(stacked[:, 1])
    x_range = x_max - x_min
    y_range = y_max - y_min
    pad_x = margin * max(x_range, 1.0)
    pad_y = margin * max(y_range, 1.0)
    return x_min - pad_x, x_max + pad_x, y_min - pad_y, y_max + pad_y


def main() -> None:
    args = parse_args()
    states, ekf_means, flow_means, dt = load_data(
        args.dataset, args.results, args.sequence_index
    )

    num_steps = states.shape[0]
    tail = max(args.tail_length, 1)

    x_min, x_max, y_min, y_max = compute_bounds(states, ekf_means, flow_means)

    fig, ax = plt.subplots(figsize=tuple(args.figure_size))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.set_title(args.title)

    (gt_line,) = ax.plot([], [], color="black", lw=2.0, label="Ground truth")
    (ekf_path,) = ax.plot([], [], color="#1f77b4", lw=1.5, label="EKF")
    (flow_path,) = ax.plot([], [], color="#ff7f0e", lw=1.5, label="Flow")
    (ekf_point,) = ax.plot([], [], "o", color="#1f77b4", markersize=6)
    (flow_point,) = ax.plot([], [], "o", color="#ff7f0e", markersize=6)

    annotation = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, edgecolor="none"),
    )

    ax.legend(loc="upper right")

    def init():
        gt_line.set_data([], [])
        ekf_path.set_data([], [])
        flow_path.set_data([], [])
        ekf_point.set_data([], [])
        flow_point.set_data([], [])
        annotation.set_text("")
        return gt_line, ekf_path, flow_path, ekf_point, flow_point, annotation

    def update(frame: int):
        gt_line.set_data(states[: frame + 1, 0], states[: frame + 1, 1])

        ekf_start = max(0, frame - tail + 1)
        flow_start = ekf_start
        ekf_path.set_data(
            ekf_means[ekf_start : frame + 1, 0], ekf_means[ekf_start : frame + 1, 1]
        )
        flow_path.set_data(
            flow_means[flow_start : frame + 1, 0], flow_means[flow_start : frame + 1, 1]
        )
        ekf_point.set_data([ekf_means[frame, 0]], [ekf_means[frame, 1]])
        flow_point.set_data([flow_means[frame, 0]], [flow_means[frame, 1]])

        time_s = frame * dt
        ekf_err = np.linalg.norm(ekf_means[frame, :2] - states[frame, :2])
        flow_err = np.linalg.norm(flow_means[frame, :2] - states[frame, :2])
        annotation.set_text(
            f"t = {time_s:5.2f} s\n"
            f"EKF error  : {ekf_err:5.3f} m\n"
            f"Flow error : {flow_err:5.3f} m"
        )

        return gt_line, ekf_path, flow_path, ekf_point, flow_point, annotation

    interval_ms = 1000.0 / args.fps
    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=num_steps,
        interval=interval_ms,
        blit=True,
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
