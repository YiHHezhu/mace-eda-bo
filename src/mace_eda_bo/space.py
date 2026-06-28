from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Variable:
    name: str
    type: str
    lb: float | int | None = None
    ub: float | int | None = None
    categories: tuple[Any, ...] = ()

    @staticmethod
    def from_dict(spec: dict[str, Any]) -> "Variable":
        kind = spec["type"]
        if kind in {"num", "float"}:
            return Variable(spec["name"], "num", float(spec["lb"]), float(spec["ub"]))
        if kind == "int":
            return Variable(spec["name"], "int", int(round(spec["lb"])), int(round(spec["ub"])))
        if kind == "bool":
            return Variable(spec["name"], "bool", 0, 1)
        if kind in {"cat", "categorical"}:
            cats = tuple(spec["categories"])
            if not cats:
                raise ValueError(f"categorical variable {spec['name']} must have categories")
            return Variable(spec["name"], "cat", 0, len(cats) - 1, cats)
        raise ValueError(f"unsupported variable type: {kind}")


class DesignSpace:
    """Small mixed-variable space used by the first MACE-EDA optimizer."""

    def __init__(self, variables: Sequence[dict[str, Any] | Variable]):
        self.variables = [v if isinstance(v, Variable) else Variable.from_dict(v) for v in variables]
        self.names = [v.name for v in self.variables]
        if len(set(self.names)) != len(self.names):
            raise ValueError("variable names must be unique")

    @property
    def dim(self) -> int:
        return len(self.variables)

    def sample(self, rng: np.random.Generator, n: int = 1) -> list[dict[str, Any]]:
        return [self.decode(row) for row in self.sample_array(rng, n)]

    def sample_array(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        x = np.zeros((n, self.dim), dtype=float)
        for i, var in enumerate(self.variables):
            if var.type == "num":
                x[:, i] = rng.uniform(float(var.lb), float(var.ub), size=n)
            elif var.type == "int":
                x[:, i] = rng.integers(int(var.lb), int(var.ub) + 1, size=n)
            elif var.type == "bool":
                x[:, i] = rng.integers(0, 2, size=n)
            elif var.type == "cat":
                x[:, i] = rng.integers(0, len(var.categories), size=n)
        return x

    def unit_to_array(self, unit: np.ndarray) -> np.ndarray:
        """Map points from [0, 1]^d to this mixed-variable encoded space."""

        unit = np.asarray(unit, dtype=float)
        if unit.ndim == 1:
            unit = unit.reshape(1, -1)
        if unit.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} columns, got {unit.shape[1]}")

        eps = np.finfo(float).eps
        u = np.clip(unit, 0.0, 1.0 - eps)
        x = np.zeros_like(u, dtype=float)
        for i, var in enumerate(self.variables):
            if var.type == "num":
                x[:, i] = float(var.lb) + u[:, i] * (float(var.ub) - float(var.lb))
            elif var.type == "int":
                count = int(var.ub) - int(var.lb) + 1
                x[:, i] = int(var.lb) + np.floor(u[:, i] * count)
            elif var.type == "bool":
                x[:, i] = np.floor(u[:, i] * 2)
            elif var.type == "cat":
                x[:, i] = np.floor(u[:, i] * len(var.categories))
        return x

    def decode_array(self, rows: np.ndarray) -> list[dict[str, Any]]:
        return [self.decode(row) for row in rows]

    def encode(self, configs: Iterable[dict[str, Any]]) -> np.ndarray:
        rows = []
        for cfg in configs:
            row = []
            for var in self.variables:
                value = cfg[var.name]
                if var.type == "num":
                    row.append(float(value))
                elif var.type == "int":
                    row.append(float(int(round(value))))
                elif var.type == "bool":
                    row.append(1.0 if bool(value) else 0.0)
                elif var.type == "cat":
                    row.append(float(var.categories.index(value)))
            rows.append(row)
        return np.asarray(rows, dtype=float)

    def decode(self, row: Sequence[float]) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        for value, var in zip(row, self.variables):
            if var.type == "num":
                cfg[var.name] = float(np.clip(value, float(var.lb), float(var.ub)))
            elif var.type == "int":
                cfg[var.name] = int(np.clip(round(value), int(var.lb), int(var.ub)))
            elif var.type == "bool":
                cfg[var.name] = bool(value > 0.5)
            elif var.type == "cat":
                idx = int(np.clip(round(value), 0, len(var.categories) - 1))
                cfg[var.name] = var.categories[idx]
        return cfg

    def mutate(self, cfg: dict[str, Any], rng: np.random.Generator, strength: float = 0.2) -> dict[str, Any]:
        row = self.encode([cfg])[0].copy()
        for i, var in enumerate(self.variables):
            if rng.random() > 0.5:
                continue
            if var.type == "num":
                width = float(var.ub) - float(var.lb)
                row[i] += rng.normal(0.0, max(width * strength, 1e-12))
            elif var.type == "int":
                span = max(1, int(var.ub) - int(var.lb))
                step = max(1, int(round(span * strength)))
                row[i] += rng.integers(-step, step + 1)
            elif var.type == "bool":
                row[i] = 1.0 - row[i]
            elif var.type == "cat":
                row[i] = rng.integers(0, len(var.categories))
        return self.decode(row)
