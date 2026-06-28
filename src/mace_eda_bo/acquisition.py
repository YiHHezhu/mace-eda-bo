from __future__ import annotations

import math

import numpy as np


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def mace(
    mu: np.ndarray,
    var: np.ndarray,
    best_y: float,
    kappa: float = 2.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """Return HEBO-style minimization objectives [LCB, -log(EI), -log(PI)]."""

    mu = np.asarray(mu, dtype=float).reshape(-1)
    sigma = np.sqrt(np.maximum(np.asarray(var, dtype=float).reshape(-1), 1e-12))
    normed = (best_y - eps - mu) / sigma
    phi = np.exp(-0.5 * normed**2) / math.sqrt(2.0 * math.pi)
    pi = np.clip(_normal_cdf(normed), 1e-300, 1.0)
    ei = np.clip(sigma * (pi * normed + phi), 1e-300, None)
    lcb = mu - kappa * sigma
    return np.column_stack([lcb, -np.log(ei), -np.log(pi)])


def pareto_front(values: np.ndarray) -> np.ndarray:
    """Boolean mask for non-dominated rows in a minimization objective matrix."""

    vals = np.asarray(values, dtype=float)
    n = vals.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominates_i = np.all(vals <= vals[i], axis=1) & np.any(vals < vals[i], axis=1)
        if np.any(dominates_i):
            keep[i] = False
    return keep
