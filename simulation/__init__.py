"""
Simulation package for the flow-based localization project.

Exposes the core utilities for generating synthetic robot trajectories
and their corresponding observations.
"""

from .robot_simulator import SimulationConfig, RobotSimulator

__all__ = ["SimulationConfig", "RobotSimulator"]

