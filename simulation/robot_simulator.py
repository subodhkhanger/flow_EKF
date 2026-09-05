from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


State = np.ndarray
Control = np.ndarray
Measurement = np.ndarray


@dataclass
class SimulationConfig:
    """Parameters used to generate synthetic robot data."""

    dt: float = 0.1
    sequence_length: int = 150
    process_noise_std: np.ndarray = field(
        default_factory=lambda: np.array([0.05, 0.05, 0.02, 0.02])
    )
    measurement_noise_std: np.ndarray = field(default_factory=lambda: np.array([0.3, 0.1]))
    control_std: np.ndarray = field(default_factory=lambda: np.array([0.6, 0.3]))
    init_state_mean: np.ndarray = field(
        default_factory=lambda: np.array([-2.5, 0.0, 1.2, 0.0])
    )
    init_state_cov: np.ndarray = field(
        default_factory=lambda: np.diag([0.2, 0.2, 0.05, 0.05])
    )

    def motion_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return constant system matrices for the CV model."""
        dt = self.dt
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        G = np.array(
            [
                [0.5 * dt**2, 0.0],
                [0.0, 0.5 * dt**2],
                [dt, 0.0],
                [0.0, dt],
            ]
        )
        return F, G

    @property
    def process_noise_cov(self) -> np.ndarray:
        return np.diag(self.process_noise_std**2)

    @property
    def measurement_noise_cov(self) -> np.ndarray:
        return np.diag(self.measurement_noise_std**2)


class RobotSimulator:
    """Synthetic 2D robot environment with nonlinear measurements."""

    def __init__(self, config: SimulationConfig, seed: Optional[int] = None) -> None:
        self.config = config
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._F, self._G = self.config.motion_matrix()

    @staticmethod
    def measurement_function(state: State) -> Measurement:
        x, y = state[0], state[1]
        return np.array([x**2, y])

    @staticmethod
    def measurement_jacobian(state: State) -> np.ndarray:
        x = state[0]
        return np.array([[2.0 * x, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    def simulate_sequence(
        self, num_steps: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """Simulate a single trajectory.

        Returns a dictionary with state trajectory, controls, measurements, and
        truth-derived one-step means before process noise. These are privileged
        diagnostic values and must not be used as filtering inputs.
        """
        cfg = self.config
        steps = cfg.sequence_length if num_steps is None else num_steps
        if steps < 1:
            raise ValueError("Sequence length must be positive.")

        state = self._rng.multivariate_normal(cfg.init_state_mean, cfg.init_state_cov)
        controls = []
        priors = []
        states = []
        measurements = []

        for _ in range(steps):
            control = self._rng.normal(loc=0.0, scale=cfg.control_std, size=2)
            process_noise = self._rng.normal(scale=cfg.process_noise_std, size=4)

            prior_mean = self._F @ state + self._G @ control
            next_state = prior_mean + process_noise

            meas_noise = self._rng.normal(scale=cfg.measurement_noise_std, size=2)
            measurement = self.measurement_function(next_state) + meas_noise

            controls.append(control)
            priors.append(prior_mean)
            states.append(next_state)
            measurements.append(measurement)

            state = next_state

        return {
            "states": np.asarray(states),
            "controls": np.asarray(controls),
            "measurements": np.asarray(measurements),
            "priors": np.asarray(priors),
        }

    def generate_dataset(
        self,
        num_sequences: int,
        output_path: Path,
        num_steps: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Path:
        """Generate and persist a dataset of trajectories in NPZ format."""
        if num_sequences < 1:
            raise ValueError("Number of sequences must be positive.")
        if seed is not None:
            self.seed = seed
            self._rng = np.random.default_rng(seed)

        all_states = []
        all_controls = []
        all_measurements = []
        all_priors = []

        for _ in range(num_sequences):
            sample = self.simulate_sequence(num_steps=num_steps)
            all_states.append(sample["states"])
            all_controls.append(sample["controls"])
            all_measurements.append(sample["measurements"])
            all_priors.append(sample["priors"])

        dataset = {
            "states": np.array(all_states),
            "controls": np.array(all_controls),
            "measurements": np.array(all_measurements),
            "priors": np.array(all_priors),
            "dt": self.config.dt,
            "simulation_seed": self.seed if self.seed is not None else -1,
            "control_std": self.config.control_std,
            "process_noise_cov": self.config.process_noise_cov,
            "measurement_noise_cov": self.config.measurement_noise_cov,
            "init_state_mean": self.config.init_state_mean,
            "init_state_cov": self.config.init_state_cov,
        }
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **dataset)
        return output_path
