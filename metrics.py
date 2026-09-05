"""Consistent scoring conventions for tables and plots."""
import numpy as np


def coordinate_rmse_per_step(estimate, truth):
    return np.sqrt(np.mean((estimate[..., :2] - truth[..., :2]) ** 2, axis=(0, 2)))


def gaussian_log_density(x, mean, covariance):
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, x - mean)
    return float(-.5 * (whitened @ whitened + 2 * np.log(np.diag(chol)).sum() + len(mean) * np.log(2 * np.pi)))
