from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from filters import ExtendedKalmanFilter
from flows import FlowBasedFilter
from simulation import SimulationConfig, RobotSimulator


def make_motion_functions(config: SimulationConfig):
    F, G = config.motion_matrix()

    def motion_fn(state: np.ndarray, control: np.ndarray) -> np.ndarray:
        return F @ state + G @ control

    def motion_jac(state: np.ndarray, control: np.ndarray) -> np.ndarray:
        return F

    return motion_fn, motion_jac


def initialize_config_from_dataset(data: Dict[str, np.ndarray]) -> SimulationConfig:
    process_noise_cov = data["process_noise_cov"]
    measurement_noise_cov = data["measurement_noise_cov"]
    process_std = np.sqrt(np.diag(process_noise_cov))
    measurement_std = np.sqrt(np.diag(measurement_noise_cov))

    return SimulationConfig(
        dt=float(data["dt"]),
        sequence_length=int(data["states"].shape[1]),
        process_noise_std=process_std,
        measurement_noise_std=measurement_std,
        init_state_mean=data["init_state_mean"],
        init_state_cov=data["init_state_cov"],
    )


def run_simulation(args: argparse.Namespace) -> None:
    config = SimulationConfig(
        sequence_length=args.sequence_length,
    )
    simulator = RobotSimulator(config, seed=args.seed)
    output_path = simulator.generate_dataset(
        num_sequences=args.num_sequences,
        num_steps=args.sequence_length,
        output_path=Path(args.output),
        seed=args.seed,
    )
    print(f"Wrote dataset to {output_path}")


def gaussian_log_prob(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    d = mean.size
    diff = x - mean
    inv_cov = np.linalg.inv(cov)
    log_det = np.linalg.slogdet(cov)[1]
    return float(
        -0.5 * (diff.T @ inv_cov @ diff + log_det + d * np.log(2 * np.pi))
    )


def evaluate_dataset(
    dataset_path: Path,
    flow_checkpoint: Path,
    results_dir: Path,
    device: str = "cpu",
    samples: int = 512,
    use_dataset_priors: bool = False,
) -> Dict[str, float]:
    data = np.load(dataset_path)
    config = initialize_config_from_dataset(data)
    motion_fn, motion_jac = make_motion_functions(config)

    measurement_fn = RobotSimulator.measurement_function
    measurement_jac = RobotSimulator.measurement_jacobian

    ekf = ExtendedKalmanFilter(
        dim_x=config.init_state_mean.size,
        dim_z=data["measurements"].shape[-1],
        motion_fn=motion_fn,
        motion_jacobian=motion_jac,
        measurement_fn=measurement_fn,
        measurement_jacobian=measurement_jac,
        process_noise=config.process_noise_cov,
        measurement_noise=config.measurement_noise_cov,
    )
    ekf.initialize(config.init_state_mean, config.init_state_cov)

    flow_model = FlowBasedFilter.load(
        str(flow_checkpoint), device=device
    )

    states = data["states"]
    controls = data["controls"]
    measurements = data["measurements"]
    priors = data["priors"]

    num_sequences, num_steps, state_dim = states.shape
    measurement_dim = measurements.shape[-1]

    ekf_means = np.zeros_like(states)
    ekf_covs = np.zeros((num_sequences, num_steps, state_dim, state_dim))
    flow_means = np.zeros_like(states)
    flow_covs = np.zeros_like(ekf_covs)

    for seq in range(num_sequences):
        ekf.initialize(config.init_state_mean, config.init_state_cov)
        flow_mean = config.init_state_mean.copy()
        flow_cov = config.init_state_cov.copy()

        for t in range(num_steps):
            control = controls[seq, t]
            measurement = measurements[seq, t]

            if use_dataset_priors:
                prior_mean = priors[seq, t]
            else:
                prior_mean = motion_fn(flow_mean, control)

            ekf_prior_mean, ekf_prior_cov = ekf.predict(control)
            ekf_post_mean, ekf_post_cov = ekf.update(measurement)
            ekf_means[seq, t] = ekf_post_mean
            ekf_covs[seq, t] = ekf_post_cov

            flow_mean, flow_cov = flow_model.posterior_statistics(
                prior_mean, measurement, num_samples=samples
            )
            flow_means[seq, t] = flow_mean
            flow_covs[seq, t] = flow_cov

    flat_states = states.reshape(-1, state_dim)
    flat_priors = priors.reshape(-1, state_dim)
    flat_measurements = measurements.reshape(-1, measurement_dim)
    contexts = np.concatenate([flat_priors, flat_measurements], axis=-1)
    flow_log_prob = flow_model.log_prob(flat_states, contexts).mean()

    ekf_log_probs = []
    for seq in range(num_sequences):
        for t in range(num_steps):
            ekf_log_probs.append(
                gaussian_log_prob(
                    states[seq, t],
                    ekf_means[seq, t],
                    ekf_covs[seq, t],
                )
            )
    ekf_log_prob = float(np.mean(ekf_log_probs))

    position_rmse_ekf = np.sqrt(
        np.mean((ekf_means[..., :2] - states[..., :2]) ** 2)
    )
    position_rmse_flow = np.sqrt(
        np.mean((flow_means[..., :2] - states[..., :2]) ** 2)
    )

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        results_dir / "evaluation.npz",
        ekf_means=ekf_means,
        ekf_covs=ekf_covs,
        flow_means=flow_means,
        flow_covs=flow_covs,
        ground_truth=states,
        flow_log_prob=flow_log_prob,
        ekf_log_prob=ekf_log_prob,
        position_rmse_ekf=position_rmse_ekf,
        position_rmse_flow=position_rmse_flow,
    )

    metrics = {
        "position_rmse_ekf": float(position_rmse_ekf),
        "position_rmse_flow": float(position_rmse_flow),
        "ekf_log_prob": float(ekf_log_prob),
        "flow_log_prob": float(flow_log_prob),
    }
    return metrics


def run_evaluation(args: argparse.Namespace) -> None:
    results = evaluate_dataset(
        dataset_path=args.dataset,
        flow_checkpoint=args.flow_checkpoint,
        results_dir=args.results_dir,
        device=args.device,
        samples=args.samples,
        use_dataset_priors=args.use_dataset_priors,
    )

    print(f"Saved evaluation artefacts to {args.results_dir}")
    print(
        f"RMSE position -> EKF: {results['position_rmse_ekf']:.4f}, "
        f"Flow: {results['position_rmse_flow']:.4f}"
    )
    print(
        f"Mean log probability -> EKF: {results['ekf_log_prob']:.4f}, "
        f"Flow: {results['flow_log_prob']:.4f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Flow-based localization pipeline.")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Generate synthetic robot trajectories.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run EKF and flow-based filters on the dataset.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/simulation.npz"),
        help="Path to the dataset generated by --simulate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/simulation.npz"),
        help="Destination for generated simulation data.",
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=64,
        help="Number of trajectories to simulate.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=150,
        help="Number of steps per trajectory during simulation.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--flow-checkpoint",
        type=Path,
        default=Path("models/flow_filter.pt"),
        help="Path to a trained flow model.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory to persist evaluation outputs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for flow inference (cpu or cuda).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=512,
        help="Number of samples to approximate flow posterior statistics.",
    )
    parser.add_argument(
        "--use-dataset-priors",
        action="store_true",
        help="Feed the stored simulator priors to the flow instead of the recursive estimate.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.simulate:
        run_simulation(args)
    if args.evaluate:
        if not Path(args.flow_checkpoint).exists():
            raise FileNotFoundError(
                f"Missing flow checkpoint at {args.flow_checkpoint}. Train a flow model first."
            )
        run_evaluation(args)
    if not args.simulate and not args.evaluate:
        parser.print_help()


if __name__ == "__main__":
    main()
