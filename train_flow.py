"""Train an EKF-conditioned density estimator using disjoint trajectory splits."""
from __future__ import annotations
import argparse
import json
import platform
import subprocess
from pathlib import Path
import numpy as np
import torch
from flows import FlowBasedFilter, FlowConfig
from filtering import CONTEXT_SCHEMA, CONTEXT_DIM, run_reference_filter
from experiment_data import load_dataset, trajectory_fingerprints, file_sha256, assert_disjoint, model_signature


def load_training_data(path):
    data = load_dataset(path)
    contexts, _, _ = run_reference_filter(data)
    return data["states"].reshape(-1, 4), contexts.reshape(-1, CONTEXT_DIM)


def train(dataset, validation_dataset, output, epochs=60, batch_size=256, hidden_dim=128,
          num_coupling=6, lr=1e-3, device="cpu", seed=17):
    train_data, validation_data = load_dataset(dataset), load_dataset(validation_dataset)
    assert_disjoint(train_data, validation_data)
    if model_signature(train_data) != model_signature(validation_data):
        raise ValueError("Training and validation simulator models differ.")
    states, contexts = load_training_data(dataset)
    validation = load_training_data(validation_dataset)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    config = FlowConfig(4, CONTEXT_DIM, hidden_dim=hidden_dim, num_coupling_layers=num_coupling,
                        lr=lr, batch_size=batch_size, device=device, seed=seed, context_schema=CONTEXT_SCHEMA,
                        state_mean=states.mean(0).astype(np.float32),
                        state_std=np.clip(states.std(0), 1e-4, None).astype(np.float32),
                        context_mean=contexts.mean(0).astype(np.float32),
                        context_std=np.clip(contexts.std(0), 1e-4, None).astype(np.float32))
    model = FlowBasedFilter(config)
    fit = model.fit(states, contexts, epochs=epochs, validation=validation)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              text=True, capture_output=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).parent,
                           text=True, capture_output=True)
    model.training_metadata = dict(
        context_schema=CONTEXT_SCHEMA, train_sha256=file_sha256(dataset), validation_sha256=file_sha256(validation_dataset),
        train_trajectories=trajectory_fingerprints(train_data), validation_trajectories=trajectory_fingerprints(validation_data),
        train_sequences=len(train_data["states"]), validation_sequences=len(validation_data["states"]),
        model_signature=model_signature(train_data), seed=seed, epochs=epochs, selected_epoch=fit["selected_epoch"],
        git_revision=revision.stdout.strip(), git_dirty=bool(dirty.stdout.strip()),
        python=platform.python_version(), numpy=str(np.__version__), torch=str(torch.__version__),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    output.with_suffix(".training.json").write_text(json.dumps({**model.training_metadata, **fit}, indent=2) + "\n")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/splits/train.npz"))
    parser.add_argument("--validation-dataset", type=Path, default=Path("data/splits/validation.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/flow_filter.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-coupling", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = vars(parse_args())
    torch.set_num_threads(args.pop("threads"))
    train(**args)
    print(f"Saved selected model to {args['output']}")
