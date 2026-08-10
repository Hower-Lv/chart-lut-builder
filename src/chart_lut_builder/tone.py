from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToneCurve:
    """Monotonic mapping from encoded channel value to relative linear value."""

    encoded: np.ndarray
    linear: np.ndarray

    def __post_init__(self) -> None:
        encoded = np.asarray(self.encoded, dtype=np.float64)
        linear = np.asarray(self.linear, dtype=np.float64)
        if encoded.ndim != 1 or linear.ndim != 1 or encoded.size != linear.size:
            raise ValueError("encoded and linear must be one-dimensional arrays of equal length")
        if encoded.size < 2 or np.any(np.diff(encoded) <= 0):
            raise ValueError("encoded knots must be strictly increasing")
        if np.any(np.diff(linear) < 0):
            raise ValueError("linear knots must be monotonic")
        object.__setattr__(self, "encoded", encoded)
        object.__setattr__(self, "linear", linear)

    @classmethod
    def from_samples(
        cls,
        encoded: np.ndarray,
        linear: np.ndarray,
        *,
        enforce_monotonic: bool = True,
    ) -> ToneCurve:
        x = np.asarray(encoded, dtype=np.float64)
        y = np.asarray(linear, dtype=np.float64)
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        unique_x = np.unique(x)
        unique_y = np.asarray([np.median(y[x == value]) for value in unique_x], dtype=np.float64)
        if enforce_monotonic:
            unique_y = np.maximum.accumulate(unique_y)
        return cls(unique_x, unique_y)

    def decode(self, encoded_rgb: np.ndarray) -> np.ndarray:
        values = np.asarray(encoded_rgb, dtype=np.float64)
        return np.interp(
            np.clip(values, self.encoded[0], self.encoded[-1]),
            self.encoded,
            self.linear,
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {"encoded": self.encoded.tolist(), "linear": self.linear.tolist()}
