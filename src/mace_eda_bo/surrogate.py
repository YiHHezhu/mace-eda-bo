from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


class ExtraTreesSurrogate:
    """Tree ensemble surrogate with uncertainty from tree disagreement."""

    def __init__(
        self,
        n_estimators: int = 128,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ):
        self.model = ExtraTreesRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            bootstrap=False,
        )
        self.noise = 1e-8

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ExtraTreesSurrogate":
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
