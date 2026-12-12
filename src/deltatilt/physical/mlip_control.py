"""A common pilot-fitted energy control for the two arms of the independent reference."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FourSourceControl:
    mean_differences: np.ndarray
    slopes: np.ndarray
    offset: float
    rank: int

    @classmethod
    def fit(cls, source_log_weights, target_log_weights):
        """All columns include the same Jacobian/proposal term, which cancels in the fit."""
        sources = np.asarray(source_log_weights, dtype=float)
        target = np.asarray(target_log_weights, dtype=float)
        if sources.shape != (*target.shape, 4) or target.size < 5:
            raise ValueError(
                "Four aligned source values per reference pilot observation are required"
            )
        if not np.isfinite(sources).all() or not np.isfinite(target).all():
            raise ValueError("Nonfinite reference pilot")
        x = sources.reshape(-1, 4)
        differences = x[:, :3] - x[:, 3, None]
        residual = target.ravel() - x[:, 3]
        center, offset = differences.mean(axis=0), residual.mean()
        slopes, _, rank, _ = np.linalg.lstsq(
            differences - center, residual - offset, rcond=1e-10
        )
        return cls(center, slopes, float(offset), int(rank))

    def predict(self, source_log_weights):
        source = np.asarray(source_log_weights, dtype=float)
        if source.shape[-1] != 4:
            raise ValueError("Unexpected source order or shape")
        return (
            source[..., 3]
            + self.offset
            + (source[..., :3] - source[..., 3, None] - self.mean_differences)
            @ self.slopes
        )

    def record(self):
        return {
            "source_order": [
                "off23_large",
                "off23_medium",
                "aimnet2_mean",
                "off24_medium",
            ],
            "coefficients": [*self.slopes.tolist(), float(1 - self.slopes.sum())],
            "pilot_rank": self.rank,
            "mean_differences": self.mean_differences.tolist(),
            "offset_from_off24": self.offset,
        }
