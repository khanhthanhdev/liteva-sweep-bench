"""SWEEP-Bench client adapter for LiteVA (`liteva-sweep-serve`)."""

from __future__ import annotations

from collections import deque
from typing import cast

import numpy as np
import torch

from sweep_bench.policies.base import Obs
from sweep_bench.policies.ee_dom import validate_declared_camera_vintage
from sweep_bench.policies.openpi import OpenPiDroidPolicy, _AgentData


class LiteVAPolicy(OpenPiDroidPolicy):
    """Adapter for LiteVA checkpoints served via `liteva-sweep-serve`."""

    MODEL = "liteva"

    def __init__(self, host: str, port: int, prompt: str = "", replan_every: int = 8) -> None:
        super().__init__(host=host, port=port, prompt=prompt, replan_every=replan_every)
        metadata = self._client.get_server_metadata()
        if metadata.get("model") != self.MODEL:
            raise ValueError(
                f"server at {host}:{port} declares model {metadata.get('model')!r}, expected {self.MODEL!r}"
            )
        validate_declared_camera_vintage(metadata.get("bench_schema"), expected=self._SCHEMA.name)
        horizon = int(metadata.get("action_horizon", replan_every))
        self.replan_every = min(replan_every, horizon)
        self._state_history_len = max(1, int(metadata.get("state_history_len", 1)))
        self._state_episode: deque[np.ndarray] = deque(maxlen=self._state_history_len)
        self._state_stacks: deque[tuple[Obs, np.ndarray]] = deque(maxlen=self._HISTORY_SLACK)

    def reset(self, env_idx: torch.Tensor | None = None) -> None:
        super().reset(env_idx)
        with self._lock:
            self._state_episode.clear()
            self._state_stacks.clear()

    def _extract_state(self, obs: Obs) -> np.ndarray:
        agent = cast("_AgentData", obs["agent"])
        qpos = agent["qpos"]
        joint_position = qpos[0, :7].detach().cpu().numpy().astype(np.float32)
        gripper_position = np.array([qpos[0, 7].item() / self._PANDA_FINGER_MAX], dtype=np.float32)
        return np.concatenate([joint_position, gripper_position]).astype(np.float32)

    def observe(self, obs: Obs) -> None:
        super().observe(obs)
        if self._state_history_len <= 1:
            return
        state = self._extract_state(obs)
        with self._lock:
            self._state_episode.append(state)
            last = len(self._state_episode) - 1
            indices = [max(0, last - (self._state_history_len - 1) + i) for i in range(self._state_history_len)]
            stack = np.stack([self._state_episode[i] for i in indices], axis=0).astype(np.float32)
            self._state_stacks.append((obs, stack))

    def _state_stack(self, obs: Obs) -> np.ndarray:
        with self._lock:
            stack = next((s for seen, s in reversed(self._state_stacks) if seen is obs), None)
        if stack is None:
            state = self._extract_state(obs)
            return np.repeat(state[None, :], self._state_history_len, axis=0)
        return stack

    def _make_request(self, obs: Obs) -> dict[str, np.ndarray | str | float]:
        req = super()._make_request(obs)
        if self._state_history_len > 1:
            req["observation/state_history"] = self._state_stack(obs)
        return req
