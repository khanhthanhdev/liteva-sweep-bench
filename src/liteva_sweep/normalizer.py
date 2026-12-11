"""Normalization utilities for SWEEP-Bench Panda 8-D (or 9-D speed-conditioned) states and actions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

SPEED_CENTER = 0.25
SPEED_SCALE = 0.15
DEFAULT_SPEED_NORM: dict[str, float] = {"center": SPEED_CENTER, "scale": SPEED_SCALE}


def normalize_belt_speed(speed: float, speed_norm: Mapping[str, float] = DEFAULT_SPEED_NORM) -> float:
    """Normalize a non-negative belt speed in m/s using SWEEP-Bench's standard affine scaling."""

    if isinstance(speed, bool) or not isinstance(speed, (int, float, np.floating)):
        raise ValueError(f"belt speed must be numeric, got {speed!r}")
    val = float(speed)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"belt speed must be finite and >= 0, got {val!r}")
    return (val - float(speed_norm["center"])) / float(speed_norm["scale"])


def compute_norm_stats(
    states: np.ndarray,
    actions: np.ndarray,
    *,
    speed_norm: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute quantile, min/max, and mean/std statistics for states `[N, S]` and actions `[N, A]`."""

    states_f = np.asarray(states, dtype=np.float64)
    actions_f = np.asarray(actions, dtype=np.float64)
    if states_f.ndim != 2 or actions_f.ndim != 2:
        raise ValueError(f"expected 2D arrays for states and actions, got {states_f.shape} and {actions_f.shape}")
    if len(states_f) == 0 or len(actions_f) == 0:
        raise ValueError("cannot compute normalization statistics on empty arrays")

    def _summarize(arr: np.ndarray) -> dict[str, list[float]]:
        return {
            "q01": np.quantile(arr, 0.01, axis=0).astype(np.float64).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).astype(np.float64).tolist(),
            "min": arr.min(axis=0).astype(np.float64).tolist(),
            "max": arr.max(axis=0).astype(np.float64).tolist(),
            "mean": arr.mean(axis=0).astype(np.float64).tolist(),
            "std": arr.std(axis=0).astype(np.float64).tolist(),
        }

    artifact: dict[str, Any] = {
        "state_dim": int(states_f.shape[1]),
        "action_dim": int(actions_f.shape[1]),
        "num_frames": int(len(states_f)),
        "norm_stats": {
            "state": _summarize(states_f),
            "action": _summarize(actions_f),
        },
    }
    if speed_norm is not None:
        artifact["speed_norm"] = {
            "center": float(speed_norm["center"]),
            "scale": float(speed_norm["scale"]),
        }
    return artifact


class SweepNormalizer:
    """Apply `bounds_99`, `minmax`, `meanstd`, or `identity` normalization to SWEEP-Bench tensors.

    When `speed_norm` is present in the artifact, the trailing state dimension is assumed to be the
    belt speed (in m/s) and is normalized with `(speed - center) / scale` instead of quantile bounds.
    """

    def __init__(self, artifact: str | Path | Mapping[str, Any], mode: str = "bounds_99") -> None:
        if mode not in {"bounds_99", "minmax", "meanstd", "identity"}:
            raise ValueError(f"unsupported normalization mode: {mode!r}")
        payload = (
            dict(artifact)
            if isinstance(artifact, Mapping)
            else json.loads(Path(artifact).read_text(encoding="utf-8"))
        )
        if "norm_stats" not in payload:
            raise ValueError("normalization artifact must contain 'norm_stats'")
        self.artifact = payload
        self.mode = mode
        self.state_dim = int(payload["state_dim"])
        self.action_dim = int(payload["action_dim"])
        self.speed_norm: dict[str, float] | None = (
            {"center": float(payload["speed_norm"]["center"]), "scale": float(payload["speed_norm"]["scale"])}
            if payload.get("speed_norm") is not None
            else None
        )
        self._state_low, self._state_high = self._extract_bounds(payload["norm_stats"]["state"], self.state_dim)
        self._action_low, self._action_high = self._extract_bounds(payload["norm_stats"]["action"], self.action_dim)

    def _extract_bounds(self, stats: Mapping[str, Any], dim: int) -> tuple[Tensor, Tensor]:
        if self.mode == "bounds_99":
            low, high = stats["q01"], stats["q99"]
        elif self.mode == "minmax":
            low, high = stats["min"], stats["max"]
        elif self.mode == "meanstd":
            low, high = stats["mean"], stats["std"]
        else:
            low, high = [0.0] * dim, [1.0] * dim
        low_t = torch.tensor(low, dtype=torch.float32)
        high_t = torch.tensor(high, dtype=torch.float32)
        if low_t.shape != (dim,) or high_t.shape != (dim,):
            raise ValueError(f"expected stats of length {dim}, got {tuple(low_t.shape)} / {tuple(high_t.shape)}")
        return low_t, high_t

    def normalize_state(self, state: Tensor) -> Tensor:
        """Normalize `[..., S]` states; if speed-conditioned, `[..., S+1]` appends normalized belt speed."""

        expected_dim = self.state_dim + (1 if self.speed_norm is not None else 0)
        if state.shape[-1] != expected_dim:
            raise ValueError(f"state must end in dim {expected_dim}, got {tuple(state.shape)}")
        if self.speed_norm is None:
            return self._normalize(state, self._state_low, self._state_high)
        base = self._normalize(state[..., : self.state_dim], self._state_low, self._state_high)
        speed = (state[..., self.state_dim :] - self.speed_norm["center"]) / self.speed_norm["scale"]
        return torch.cat((base, speed), dim=-1)

    def normalize_action(self, action: Tensor) -> Tensor:
        """Normalize `[..., A]` actions."""

        if action.shape[-1] != self.action_dim:
            raise ValueError(f"action must end in dim {self.action_dim}, got {tuple(action.shape)}")
        return self._normalize(action, self._action_low, self._action_high)

    def unnormalize_action(self, action: Tensor) -> Tensor:
        """Convert normalized `[..., A]` actions back to physical units."""

        if action.shape[-1] != self.action_dim:
            raise ValueError(f"action must end in dim {self.action_dim}, got {tuple(action.shape)}")
        return self._unnormalize(action, self._action_low, self._action_high)

    def _normalize(self, value: Tensor, low: Tensor, high: Tensor) -> Tensor:
        low, high = low.to(value), high.to(value)
        if self.mode == "identity":
            return value
        if self.mode == "meanstd":
            return (value - low) / (high + 1e-6)
        return (value - low) / (high - low + 1e-6) * 2.0 - 1.0

    def _unnormalize(self, value: Tensor, low: Tensor, high: Tensor) -> Tensor:
        low, high = low.to(value), high.to(value)
        if self.mode == "identity":
            return value
        if self.mode == "meanstd":
            return value * (high + 1e-6) + low
        return (value + 1.0) / 2.0 * (high - low + 1e-6) + low
