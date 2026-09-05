"""Dataset provenance and trajectory-level split validation."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

TRAJECTORY_KEYS = ("states", "controls", "measurements", "priors", "sequence_ids")
MODEL_KEYS = ("dt", "process_noise_cov", "measurement_noise_cov", "init_state_mean", "init_state_cov")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    for key in ("states", "controls", "measurements", *MODEL_KEYS):
        data[key] = np.asarray(data[key], dtype=np.float64)
    if not np.isfinite(data["dt"]) or float(data["dt"]) <= 0:
        raise ValueError("Time step must be finite and positive.")
    if data["init_state_mean"].shape != (4,) or not np.isfinite(data["init_state_mean"]).all():
        raise ValueError("Invalid initial mean.")
    for key, dim in (("process_noise_cov",4),("measurement_noise_cov",2),("init_state_cov",4)):
        cov = data[key]
        if cov.shape != (dim,dim) or not np.isfinite(cov).all() or not np.allclose(cov,cov.T,atol=1e-12,rtol=0):
            raise ValueError(f"Invalid covariance: {key}.")
        smallest = np.linalg.eigvalsh(cov).min()
        if smallest < 0 or (key == "measurement_noise_cov" and smallest <= 0):
            raise ValueError(f"Invalid covariance: {key}.")
    states = data["states"]
    if states.ndim != 3 or states.shape[-1] != 4 or not all(states.shape):
        raise ValueError("States must have shape (nonzero sequences, nonzero steps, 4).")
    if not np.isfinite(states).all():
        raise ValueError("States must be finite.")
    for key in ("controls", "measurements"):
        if data[key].shape != (*states.shape[:2], 2):
            raise ValueError(f"Invalid {key} shape.")
    return data


def trajectory_fingerprints(data):
    # Hash observed trajectories, not targets, to also reject relabelled duplicates.
    fingerprints = []
    for n in range(len(data["controls"])):
        h = hashlib.sha256()
        for key in ("controls", "measurements"):
            array = np.asarray(data[key][n], dtype="<f8", order="C")
            h.update(str(array.shape).encode())
            h.update(array.tobytes())
        fingerprints.append(h.hexdigest())
    return fingerprints


def model_signature(data):
    return {key: np.asarray(data[key]).tolist() for key in MODEL_KEYS}


def assert_disjoint(first, second):
    if set(trajectory_fingerprints(first)) & set(trajectory_fingerprints(second)):
        raise ValueError("Trajectory overlap detected between dataset partitions.")


def split_dataset(dataset_path, output_dir, validation_fraction=.15, test_fraction=.15, seed=17):
    data = load_dataset(dataset_path)
    n = len(data["states"])
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1 and validation_fraction + test_fraction < 1):
        raise ValueError("Split fractions must be positive and leave a training partition.")
    nv, nt = max(1, int(n * validation_fraction)), max(1, int(n * test_fraction))
    if n - nv - nt < 1:
        raise ValueError("At least three trajectories are required for nonempty splits.")
    if len(set(trajectory_fingerprints(data))) != n:
        raise ValueError("Duplicate trajectories in source dataset; refusing to split.")
    order = np.random.default_rng(seed).permutation(n)
    groups = {"train": order[:n-nv-nt], "validation": order[n-nv-nt:n-nt], "test": order[n-nt:]}
    output_dir = Path(output_dir)
    destinations = {name: output_dir / f"{name}.npz" for name in groups}
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError("Split files already exist. Choose a new output directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, indexes in groups.items():
        subset = {key: value[indexes] if key in TRAJECTORY_KEYS else value for key, value in data.items()}
        subset.update(sequence_ids=data.get("sequence_ids", np.arange(n))[indexes],
                      split_name=name, split_seed=seed, source_sha256=file_sha256(dataset_path))
        np.savez_compressed(destinations[name], **subset)
    return {name: len(indexes) for name, indexes in groups.items()}
