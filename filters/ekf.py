from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


State = np.ndarray
Control = np.ndarray
Measurement = np.ndarray

MotionFunction = Callable[[State, Control], State]
MotionJacobian = Callable[[State, Control], np.ndarray]
MeasurementFunction = Callable[[State], Measurement]
MeasurementJacobian = Callable[[State], np.ndarray]


class ExtendedKalmanFilter:
    """Basic Extended Kalman Filter implementation."""

    def __init__(
        self,
        dim_x: int,
        dim_z: int,
        motion_fn: MotionFunction,
        motion_jacobian: Callable[[State, Control], np.ndarray],
        measurement_fn: MeasurementFunction,
        measurement_jacobian: MeasurementJacobian,
        process_noise: np.ndarray,
        measurement_noise: np.ndarray,
    ) -> None:
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.f = motion_fn
        self.F_jac = motion_jacobian
        self.h = measurement_fn
        self.H_jac = measurement_jacobian
        self.Q = process_noise
        self.R = measurement_noise

        self.mean: Optional[State] = None
        self.cov: Optional[np.ndarray] = None

    def initialize(self, mean: State, cov: np.ndarray) -> None:
        self.mean = mean.copy()
        self.cov = cov.copy()

    def predict(self, control: Control) -> Tuple[State, np.ndarray]:
        if self.mean is None or self.cov is None:
            raise RuntimeError("Filter not initialized.")

        prior_mean = self.f(self.mean, control)
        F = self.F_jac(self.mean, control)
        prior_cov = F @ self.cov @ F.T + self.Q

        self.mean = prior_mean
        self.cov = prior_cov
        return prior_mean, prior_cov

    def update(self, measurement: Measurement) -> Tuple[State, np.ndarray]:
        if self.mean is None or self.cov is None:
            raise RuntimeError("Filter not initialized.")

        H = self.H_jac(self.mean)
        S = H @ self.cov @ H.T + self.R
        K = np.linalg.solve(S, H @ self.cov).T

        innovation = measurement - self.h(self.mean)
        self.mean = self.mean + K @ innovation
        I = np.eye(self.dim_x)
        # Joseph formulation to keep symmetry
        self.cov = (I - K @ H) @ self.cov @ (I - K @ H).T + K @ self.R @ K.T

        self.cov = 0.5 * (self.cov + self.cov.T)
        return self.mean, self.cov

