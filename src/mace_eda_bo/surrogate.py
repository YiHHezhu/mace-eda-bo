from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.neighbors import KernelDensity, NearestNeighbors


class Surrogate(Protocol):
    noise: float

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Surrogate":
        ...

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ...


class EnsembleSurrogate:
    """Base class for tree ensembles with uncertainty from estimator disagreement."""

    model_cls = ExtraTreesRegressor

    def __init__(
        self,
        n_estimators: int = 128,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
        **kwargs,
    ):
        self.model = self.model_cls(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            **kwargs,
        )
        self.noise = 1e-8

    def fit(self, x: np.ndarray, y: np.ndarray) -> "EnsembleSurrogate":
        y = np.asarray(y, dtype=float).reshape(-1)
        self.model.fit(x, y)
        pred = self.model.predict(x)
        if len(y) > 1:
            self.noise = float(max(np.mean((pred - y) ** 2), 1e-8))
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        per_tree = np.asarray([tree.predict(x) for tree in self.model.estimators_], dtype=float)
        mu = per_tree.mean(axis=0)
        var = per_tree.var(axis=0) + self.noise
        return mu.reshape(-1, 1), np.maximum(var.reshape(-1, 1), 1e-12)


class ExtraTreesSurrogate(EnsembleSurrogate):
    """ExtraTrees surrogate with uncertainty from tree disagreement."""

    def __init__(
        self,
        n_estimators: int = 128,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ):
        super().__init__(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            bootstrap=False,
        )


class RandomForestSurrogate(EnsembleSurrogate):
    """RandomForest surrogate with uncertainty from tree disagreement."""

    model_cls = RandomForestRegressor

    def __init__(
        self,
        n_estimators: int = 128,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ):
        super().__init__(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            bootstrap=True,
        )


class GaussianProcessSurrogate:
    """Small sklearn GP surrogate for continuous-ish low-dimensional spaces."""

    def __init__(self, random_state: int | None = None, alpha: float = 1e-6):
        self.model = GaussianProcessRegressor(
            kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1e-5),
            alpha=alpha,
            normalize_y=True,
            random_state=random_state,
        )
        self.noise = 1e-8

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GaussianProcessSurrogate":
        y = np.asarray(y, dtype=float).reshape(-1)
        self.model.fit(x, y)
        pred = self.model.predict(x)
        if len(y) > 1:
            self.noise = float(max(np.mean((pred - y) ** 2), 1e-8))
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, std = self.model.predict(x, return_std=True)
        var = std**2 + self.noise
        return mu.reshape(-1, 1), np.maximum(var.reshape(-1, 1), 1e-12)


class TPESurrogate:
    """TPE-style density-ratio surrogate.

    This returns a MACE-compatible pseudo-mean where smaller values indicate
    candidates that look more like the good set than the bad set.
    """

    def __init__(
        self,
        gamma: float = 0.25,
        bandwidth: float | None = None,
        min_good: int = 3,
        random_state: int | None = None,
    ):
        self.gamma = gamma
        self.bandwidth = bandwidth
        self.min_good = min_good
        self.random_state = random_state
        self.noise = 1e-8
        self._fallback: ExtraTreesSurrogate | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TPESurrogate":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) < 2 * self.min_good:
            self._fallback = ExtraTreesSurrogate(n_estimators=64, min_samples_leaf=1, random_state=self.random_state).fit(x, y)
            return self

        order = np.argsort(y)
        n_good = max(self.min_good, int(np.ceil(len(y) * self.gamma)))
        n_good = min(n_good, len(y) - self.min_good)
        self.good_x = x[order[:n_good]]
        self.bad_x = x[order[n_good:]]
        bandwidth = self.bandwidth or _median_bandwidth(x)
        self.good_kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(self.good_x)
        self.bad_kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(self.bad_x)
        self.nn = NearestNeighbors(n_neighbors=1).fit(x)
        self.noise = float(max(np.var(y) * 1e-3, 1e-8))
        self._fallback = None
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        if self._fallback is not None:
            return self._fallback.predict(x)

        log_good = self.good_kde.score_samples(x)
        log_bad = self.bad_kde.score_samples(x)
        mu = log_bad - log_good

        dist, _ = self.nn.kneighbors(x)
        density_uncertainty = np.exp(-0.5 * (log_good + log_bad - np.max(log_good + log_bad)))
        var = dist.reshape(-1) ** 2 + density_uncertainty + self.noise
        return mu.reshape(-1, 1), np.maximum(var.reshape(-1, 1), 1e-12)


SURROGATES = {
    "extra_trees": ExtraTreesSurrogate,
    "et": ExtraTreesSurrogate,
    "random_forest": RandomForestSurrogate,
    "rf": RandomForestSurrogate,
    "gaussian_process": GaussianProcessSurrogate,
    "gp": GaussianProcessSurrogate,
    "tpe": TPESurrogate,
}


def make_surrogate(name: str | Surrogate = "extra_trees", **kwargs) -> Surrogate:
    if not isinstance(name, str):
        return name
    key = name.lower().replace("-", "_")
    if key not in SURROGATES:
        valid = ", ".join(sorted(SURROGATES))
        raise ValueError(f"unknown surrogate {name!r}; expected one of: {valid}")
    return SURROGATES[key](**kwargs)


def _median_bandwidth(x: np.ndarray) -> float:
    if len(x) < 2:
        return 1.0
    sample = x[: min(len(x), 256)]
    diffs = sample[:, None, :] - sample[None, :, :]
    dists = np.sqrt(np.sum(diffs**2, axis=2))
    dists = dists[np.triu_indices_from(dists, k=1)]
    positive = dists[dists > 0]
    if len(positive) == 0:
        return 1.0
    return float(max(np.median(positive), 1e-3))
