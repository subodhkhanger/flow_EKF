from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from flows import FlowBasedFilter, FlowConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the normalizing flow filter.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/simulation.npz"),
        help="Path to the simulated dataset (NPZ).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/flow_filter.pt"),
        help="Where to store the trained flow weights.",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width.")
    parser.add_argument(
        "--num-coupling",
        type=int,
        default=6,
        help="Number of RealNVP coupling layers.",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Computation device (cpu or cuda).",
    )
    return parser.parse_args()


def load_training_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    states = data["states"]
    priors = data["priors"]
    measurements = data["measurements"]

    flat_states = states.reshape(-1, states.shape[-1])
    flat_priors = priors.reshape(-1, priors.shape[-1])
    flat_measurements = measurements.reshape(-1, measurements.shape[-1])
    contexts = np.concatenate([flat_priors, flat_measurements], axis=-1)
    return flat_states, contexts


def main() -> None:
    args = parse_args()
    states, contexts = load_training_data(args.dataset)

    state_mean = states.mean(axis=0).astype(np.float32)
    state_std = np.clip(states.std(axis=0), 1e-4, None).astype(np.float32)
    context_mean = contexts.mean(axis=0).astype(np.float32)
    context_std = np.clip(contexts.std(axis=0), 1e-4, None).astype(np.float32)

    config = FlowConfig(
        state_dim=states.shape[-1],
        context_dim=contexts.shape[-1],
        hidden_dim=args.hidden_dim,
        num_coupling_layers=args.num_coupling,
        lr=args.lr,
        batch_size=args.batch_size,
        device=args.device,
        state_mean=state_mean,
        state_std=state_std,
        context_mean=context_mean,
        context_std=context_std,
    )
    model = FlowBasedFilter(config)
    model.fit(states, contexts, epochs=args.epochs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    print(f"Saved trained flow to {args.output}")


if __name__ == "__main__":
    main()
