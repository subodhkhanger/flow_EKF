"""Causal EKF contexts shared by training and evaluation."""
from __future__ import annotations

import numpy as np
from filters import ExtendedKalmanFilter
from simulation import RobotSimulator

CONTEXT_SCHEMA = "ekf-prior-mean-upper-cov-measurement-v1"
CONTEXT_DIM = 16  # four means, ten upper-triangle covariances, two observations


def make_context(mean, covariance, measurement):
    return np.concatenate([mean, covariance[np.triu_indices(4)], measurement])


def run_reference_filter(data):
    """Never reads target states or the simulator's privileged `priors` array."""
    dt = float(data["dt"])
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
    controls, measurements = data["controls"], data["measurements"]
    if controls.shape != measurements.shape or controls.ndim != 3 or controls.shape[-1] != 2:
        raise ValueError("Controls and measurements must have shape (sequences, steps, 2).")
    if not controls.shape[0] or not controls.shape[1]:
        raise ValueError("Dataset must contain nonempty complete trajectories.")
    if not np.isfinite(controls).all() or not np.isfinite(measurements).all():
        raise ValueError("Controls and measurements must be finite.")
    ekf = ExtendedKalmanFilter(
        4, 2, lambda x, u: F @ x + G @ u, lambda x, u: F,
        RobotSimulator.measurement_function, RobotSimulator.measurement_jacobian,
        data["process_noise_cov"], data["measurement_noise_cov"],
    )
    shape = controls.shape[:2]
    contexts = np.empty((*shape, CONTEXT_DIM))
    means = np.empty((*shape, 4))
    covariances = np.empty((*shape, 4, 4))
    for n in range(shape[0]):
        ekf.initialize(data["init_state_mean"], data["init_state_cov"])
        for t in range(shape[1]):
            mean, covariance = ekf.predict(controls[n, t])
            contexts[n, t] = make_context(mean, covariance, measurements[n, t])
            means[n, t], covariances[n, t] = ekf.update(measurements[n, t])
    if not all(np.isfinite(x).all() for x in (contexts, means, covariances)):
        raise FloatingPointError("Reference filter produced nonfinite values.")
    return contexts, means, covariances
