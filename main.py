from __future__ import annotations

import argparse
import json
import time
import torch
from pathlib import Path

import numpy as np

from flows import FlowBasedFilter
from simulation import SimulationConfig, RobotSimulator
from filtering import CONTEXT_SCHEMA, CONTEXT_DIM, run_reference_filter
from experiment_data import load_dataset, trajectory_fingerprints, file_sha256, model_signature
from metrics import gaussian_log_density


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


def gaussian_log_prob(x, mean, cov):
    return gaussian_log_density(x, mean, cov)


def evaluate_dataset(dataset_path, flow_checkpoint, results_dir, device="cpu", samples=512,
                     use_dataset_priors=False, seed=17, allow_seen_data=False):
    if use_dataset_priors:
        raise ValueError("Truth-derived priors are not valid filtering inputs. Retrain using train_flow.py.")
    if samples < 2 or seed < 0:
        raise ValueError("At least two samples and a nonnegative seed are required.")
    data = load_dataset(dataset_path)
    model = FlowBasedFilter.load(str(flow_checkpoint), device=device)
    if model.config.context_schema != CONTEXT_SCHEMA or model.config.context_dim != CONTEXT_DIM:
        raise ValueError("Incompatible context schema. Retrain using causal EKF priors and covariances.")
    metadata = model.training_metadata
    if not metadata.get("train_trajectories") or not metadata.get("validation_trajectories"):
        raise ValueError("Checkpoint lacks training/validation provenance. Retrain with train_flow.py.")
    seen = set(metadata["train_trajectories"]) | set(metadata["validation_trajectories"])
    overlap = seen & set(trajectory_fingerprints(data))
    if overlap and not allow_seen_data:
        raise ValueError("Evaluation overlaps training or validation trajectories. Use a held-out test split.")
    if metadata.get("model_signature") != model_signature(data):
        raise ValueError("Dataset model differs from the model used for training.")
    start = time.perf_counter()
    contexts, ekf_means, ekf_covs = run_reference_filter(data)
    ekf_seconds = time.perf_counter() - start
    states = data["states"]
    ns, nt, dim = states.shape
    flow_means = np.empty_like(states)
    flow_covs = np.empty_like(ekf_covs)
    sampling_seeds = np.arange(ns * nt, dtype=np.int64).reshape(ns, nt) + seed
    start = time.perf_counter()
    for n in range(ns):
        for t in range(nt):
            flow_means[n, t], flow_covs[n, t] = model.posterior_statistics(
                contexts[n, t], num_samples=samples, seed=int(sampling_seeds[n, t]))
    flow_log_densities = model.log_prob(states.reshape(-1, dim), contexts.reshape(-1, CONTEXT_DIM)).reshape(ns, nt)
    flow_seconds = time.perf_counter() - start
    ekf_log_densities = np.array([[gaussian_log_density(states[n,t], ekf_means[n,t], ekf_covs[n,t])
                                 for t in range(nt)] for n in range(ns)])
    if not np.isfinite(flow_log_densities).all() or not np.isfinite(ekf_log_densities).all():
        raise FloatingPointError("Nonfinite log density; no valid metrics produced.")
    per_sequence_mse_ekf = np.mean((ekf_means[..., :2] - states[..., :2]) ** 2, axis=(1, 2))
    per_sequence_mse_flow = np.mean((flow_means[..., :2] - states[..., :2]) ** 2, axis=(1, 2))
    metrics = dict(position_rmse_ekf=float(np.sqrt(per_sequence_mse_ekf.mean())),
                   position_rmse_flow=float(np.sqrt(per_sequence_mse_flow.mean())),
                   ekf_log_prob=float(ekf_log_densities.mean()), flow_log_prob=float(flow_log_densities.mean()),
                   held_out=not bool(overlap), sequences=ns, steps=nt, samples=samples, seed=seed,
                   context_schema=CONTEXT_SCHEMA, rmse_definition="root mean squared error over both position coordinates",
                   density_definition="mean log density of the full four-dimensional state in original units")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(results_dir / "evaluation.npz", format_version=2,
                        flow_contexts=contexts, sampling_seeds=sampling_seeds, dt=float(data["dt"]),
                        ekf_means=ekf_means, ekf_covs=ekf_covs, flow_means=flow_means, flow_covs=flow_covs,
                        ground_truth=states, flow_log_densities=flow_log_densities, ekf_log_densities=ekf_log_densities,
                        per_sequence_mse_ekf=per_sequence_mse_ekf, per_sequence_mse_flow=per_sequence_mse_flow,
                        dataset_sha256=file_sha256(dataset_path), checkpoint_sha256=file_sha256(flow_checkpoint),
                        **metrics)
    details = dict(metrics, dataset_sha256=file_sha256(dataset_path), checkpoint_sha256=file_sha256(flow_checkpoint),
                   training_metadata=metadata, timing=dict(ekf_context_seconds=ekf_seconds,
                   flow_sampling_and_scoring_seconds=flow_seconds, note="Flow requires the EKF context stage as well."))
    (results_dir / "metrics.json").write_text(json.dumps(details, indent=2) + "\n")
    return metrics


def run_evaluation(args: argparse.Namespace) -> None:
    results = evaluate_dataset(
        dataset_path=args.dataset,
        flow_checkpoint=args.flow_checkpoint,
        results_dir=args.results_dir,
        device=args.device,
        samples=args.samples,
        use_dataset_priors=args.use_dataset_priors,
        seed=args.seed, allow_seen_data=args.allow_seen_data,
    )

    print(f"Saved evaluation artefacts to {args.results_dir}")
    print(
        f"Coordinate RMSE -> EKF: {results['position_rmse_ekf']:.4f}, "
        f"Flow: {results['position_rmse_flow']:.4f}"
    )
    print(
        f"Mean log density -> EKF: {results['ekf_log_prob']:.4f}, "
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
        default=Path("data/splits/test.npz"),
        help="Held-out test trajectories.",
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
        help="Removed unsafe mode: raises an error. Retrain with causal contexts.",
    )
    parser.add_argument("--allow-seen-data", action="store_true", help="Explicit diagnostic evaluation on seen data; labelled not held out.")
    parser.add_argument("--threads", type=int, default=1)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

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
