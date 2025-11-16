from __future__ import annotations

import argparse
from pathlib import Path

from main import evaluate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained filters.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/simulation.npz"),
        help="Dataset generated via main.py --simulate.",
    )
    parser.add_argument(
        "--flow-checkpoint",
        type=Path,
        default=Path("models/flow_filter.pt"),
        help="Path to the trained flow model weights.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Where to save evaluation artefacts.",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Device for flow inference."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=512,
        help="Number of flow samples for posterior statistics.",
    )
    parser.add_argument(
        "--use-dataset-priors",
        action="store_true",
        help="Condition the flow on the stored simulator priors instead of the recursive prediction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_dataset(
        dataset_path=args.dataset,
        flow_checkpoint=args.flow_checkpoint,
        results_dir=args.results_dir,
        device=args.device,
        samples=args.samples,
        use_dataset_priors=args.use_dataset_priors,
    )
    print(
        f"RMSE position -> EKF: {metrics['position_rmse_ekf']:.4f}, "
        f"Flow: {metrics['position_rmse_flow']:.4f}"
    )
    print(
        f"Mean log probability -> EKF: {metrics['ekf_log_prob']:.4f}, "
        f"Flow: {metrics['flow_log_prob']:.4f}"
    )


if __name__ == "__main__":
    main()
