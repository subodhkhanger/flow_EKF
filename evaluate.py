from __future__ import annotations

import argparse
from pathlib import Path

from main import evaluate_dataset
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained filters.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/splits/test.npz"),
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
        help="Removed unsafe mode; raises an error.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--allow-seen-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    metrics = evaluate_dataset(
        dataset_path=args.dataset,
        flow_checkpoint=args.flow_checkpoint,
        results_dir=args.results_dir,
        device=args.device,
        samples=args.samples,
        use_dataset_priors=args.use_dataset_priors,
        seed=args.seed, allow_seen_data=args.allow_seen_data,
    )
    print(
        f"Coordinate RMSE -> EKF: {metrics['position_rmse_ekf']:.4f}, "
        f"Flow: {metrics['position_rmse_flow']:.4f}"
    )
    print(
        f"Mean log density -> EKF: {metrics['ekf_log_prob']:.4f}, "
        f"Flow: {metrics['flow_log_prob']:.4f}"
    )


if __name__ == "__main__":
    main()
