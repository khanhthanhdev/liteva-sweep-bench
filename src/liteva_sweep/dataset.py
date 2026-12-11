"""SWEEP-Bench LeRobot v2.1 parquet dataset adapter for LiteVA."""

from __future__ import annotations

import io
import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from va_model.data.task_registry import TaskRegistry
from va_model.data.transforms import (
    ImageSize,
    normalize_image_size,
    preprocess_rgb_fast,
    random_crop_fraction,
)
from va_model.types import PolicyBatch

from .normalizer import SweepNormalizer, compute_norm_stats

EXPECTED_SCHEMA = "droid_panda_v3"
EXTERIOR_COL = "exterior_image_1_left"
WRIST_COL = "wrist_image_left"


@dataclass(frozen=True)
class EpisodeRecord:
    """Metadata for one episode across one or more SWEEP-Bench dataset roots."""

    parquet_path: Path
    episode_index: int
    length: int
    task_prompt: str
    task_id: int
    belt_speed: float | None


def _decode_rgb_bytes(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _validate_exterior_history(offsets: Sequence[int] | None, n_vision_history: int) -> tuple[int, ...]:
    if n_vision_history == 1:
        if offsets:
            raise ValueError("exterior_history must be empty when n_vision_history == 1")
        return ()
    if offsets is None:
        return tuple(range(-(n_vision_history - 1), 0))
    parsed = tuple(int(o) for o in offsets)
    if len(parsed) != n_vision_history - 1:
        raise ValueError(
            f"exterior_history must have length n_vision_history - 1 ({n_vision_history - 1}), got {parsed}"
        )
    if any(o >= 0 for o in parsed) or list(parsed) != sorted(set(parsed)):
        raise ValueError(f"exterior_history must be strictly increasing negative ints, got {parsed}")
    return parsed


def _load_belt_speeds_for_root(root: Path) -> dict[int, float]:
    provenance_path = root / "meta" / "bench_episode_provenance.jsonl"
    speeds: dict[int, float] = {}
    if provenance_path.is_file():
        for line in provenance_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "belt_speed" in row and row["belt_speed"] is not None:
                speeds[int(row["episode_index"])] = float(row["belt_speed"])
    return speeds


def scan_sweep_roots(
    roots: Sequence[str | Path],
    *,
    task_registry: TaskRegistry | None = None,
    max_episodes: int | None = None,
    speed_conditioned: bool = False,
) -> tuple[list[EpisodeRecord], TaskRegistry]:
    """Scan one or more SWEEP-Bench dataset roots and build episode metadata + task registry."""

    if not roots:
        raise ValueError("at least one SWEEP-Bench dataset root is required")

    raw_episodes: list[tuple[Path, int, int, str, float | None]] = []
    prompts_seen: set[str] = set()

    for root_item in roots:
        root = Path(root_item)
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"SWEEP-Bench dataset info.json not found: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        stamp = info.get("bench_schema")
        if not isinstance(stamp, dict) or stamp.get("name") != EXPECTED_SCHEMA:
            raise ValueError(f"{root} declares camera schema {stamp!r}; expected {EXPECTED_SCHEMA!r}")
        chunk_size = int(info.get("chunks_size", 1000))
        is_static_collection = str(info.get("bench_collection", {}).get("task_id", "")).startswith("Static")
        speeds = _load_belt_speeds_for_root(root)

        episodes_jsonl = root / "meta" / "episodes.jsonl"
        if not episodes_jsonl.is_file():
            raise FileNotFoundError(f"episodes.jsonl not found: {episodes_jsonl}")
        for line in episodes_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ep_idx = int(row["episode_index"])
            length = int(row["length"])
            tasks = row.get("tasks") or []
            if not tasks:
                raise ValueError(f"{root} episode {ep_idx} has no task prompt in episodes.jsonl")
            prompt = str(tasks[0])
            chunk = ep_idx // chunk_size
            parquet_path = root / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
            if not parquet_path.is_file():
                raise FileNotFoundError(f"episode parquet missing: {parquet_path}")
            belt_speed = speeds.get(ep_idx)
            if belt_speed is None and is_static_collection:
                belt_speed = 0.0
            if speed_conditioned and belt_speed is None:
                raise ValueError(
                    f"{root} episode {ep_idx} has no belt_speed in meta/bench_episode_provenance.jsonl "
                    "(required for speed-conditioned training)"
                )
            prompts_seen.add(prompt)
            raw_episodes.append((parquet_path, ep_idx, length, prompt, belt_speed))
            if max_episodes is not None and len(raw_episodes) >= max_episodes:
                break
        if max_episodes is not None and len(raw_episodes) >= max_episodes:
            break

    if not raw_episodes:
        raise ValueError("no episodes found in the provided SWEEP-Bench dataset roots")

    if task_registry is None:
        task_registry = TaskRegistry({prompt: idx for idx, prompt in enumerate(sorted(prompts_seen))})
    else:
        missing = [p for p in sorted(prompts_seen) if p not in task_registry.task_to_id]
        if missing:
            raise ValueError(f"dataset contains prompts absent from task_registry: {missing[:5]}")

    records = [
        EpisodeRecord(
            parquet_path=pq_path,
            episode_index=ep_idx,
            length=length,
            task_prompt=prompt,
            task_id=task_registry.task_to_id[prompt],
            belt_speed=belt_speed,
        )
        for pq_path, ep_idx, length, prompt, belt_speed in raw_episodes
    ]
    return records, task_registry


def compute_dataset_norm_stats(
    episodes: Sequence[EpisodeRecord],
    *,
    speed_norm: dict[str, float] | None = None,
) -> dict[str, object]:
    """Compute exact state/action normalization statistics across all scanned episodes."""

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    for ep in episodes:
        table = pq.read_table(ep.parquet_path, columns=["joint_position", "gripper_position", "actions"])
        joints = np.asarray(table.column("joint_position").to_pylist(), dtype=np.float32)
        gripper = np.asarray(table.column("gripper_position").to_pylist(), dtype=np.float32)
        actions = np.asarray(table.column("actions").to_pylist(), dtype=np.float32)
        all_states.append(np.concatenate([joints, gripper], axis=1))
        all_actions.append(actions)
    return compute_norm_stats(
        np.concatenate(all_states, axis=0),
        np.concatenate(all_actions, axis=0),
        speed_norm=speed_norm,
    )


class _LoadedEpisode:
    __slots__ = ("ext_bytes", "wrist_bytes", "states", "actions")

    def __init__(self, path: Path) -> None:
        table = pq.read_table(
            path,
            columns=[EXTERIOR_COL, WRIST_COL, "joint_position", "gripper_position", "actions"],
        )
        self.ext_bytes = table.column(EXTERIOR_COL).combine_chunks().field("bytes").to_pylist()
        self.wrist_bytes = table.column(WRIST_COL).combine_chunks().field("bytes").to_pylist()
        joints = np.asarray(table.column("joint_position").to_pylist(), dtype=np.float32)
        gripper = np.asarray(table.column("gripper_position").to_pylist(), dtype=np.float32)
        self.states = np.concatenate([joints, gripper], axis=1)
        self.actions = np.asarray(table.column("actions").to_pylist(), dtype=np.float32)


class SweepBenchDataset(Dataset[PolicyBatch]):
    """Read SWEEP-Bench episodes into LiteVA's canonical `PolicyBatch` format."""

    def __init__(
        self,
        episodes: Sequence[EpisodeRecord],
        normalizer: SweepNormalizer,
        *,
        action_horizon: int = 16,
        n_history: int = 5,
        n_vision_history: int = 1,
        exterior_history: Sequence[int] | None = None,
        image_size: ImageSize = 224,
        random_crop: bool = False,
        crop_margin: float = 0.06,
        cache_episodes: int = 64,
    ) -> None:
        if action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if n_history < 1 or n_vision_history < 1:
            raise ValueError("n_history and n_vision_history must be positive")
        self.episodes = list(episodes)
        self.normalizer = normalizer
        self.action_horizon = int(action_horizon)
        self.n_history = int(n_history)
        self.n_vision_history = int(n_vision_history)
        self.exterior_history = _validate_exterior_history(exterior_history, n_vision_history)
        self.image_size = normalize_image_size(image_size)
        self.random_crop = bool(random_crop)
        self.crop_margin = float(crop_margin)
        self.cache_episodes = max(1, int(cache_episodes))
        self._cache: OrderedDict[int, _LoadedEpisode] = OrderedDict()

        # Flat index mapping dataset sample idx -> (episode_list_idx, frame_idx)
        self._index: list[tuple[int, int]] = []
        for ep_i, ep in enumerate(self.episodes):
            for t in range(ep.length):
                self._index.append((ep_i, t))

    def __len__(self) -> int:
        return len(self._index)

    def _get_episode(self, ep_i: int) -> _LoadedEpisode:
        cached = self._cache.get(ep_i)
        if cached is not None:
            self._cache.move_to_end(ep_i)
            return cached
        loaded = _LoadedEpisode(self.episodes[ep_i].parquet_path)
        self._cache[ep_i] = loaded
        if len(self._cache) > self.cache_episodes:
            self._cache.popitem(last=False)
        return loaded

    def _append_speed(self, states: np.ndarray, belt_speed: float | None) -> np.ndarray:
        if self.normalizer.speed_norm is None:
            return states
        if belt_speed is None:
            raise ValueError("speed_norm is active but episode has belt_speed=None")
        speed_col = np.full((states.shape[0], 1), belt_speed, dtype=np.float32)
        return np.concatenate([states, speed_col], axis=1)

    def __getitem__(self, idx: int) -> PolicyBatch:
        ep_i, t = self._index[idx]
        rec = self.episodes[ep_i]
        ep = self._get_episode(ep_i)
        length = ep.states.shape[0]

        crop_frac = random_crop_fraction() if self.random_crop else None

        def _proc(raw_bytes: bytes) -> np.ndarray:
            rgb = _decode_rgb_bytes(raw_bytes)
            return preprocess_rgb_fast(
                rgb,
                self.image_size,
                random_crop=self.random_crop,
                crop_fraction=crop_frac,
                crop_margin=self.crop_margin,
            )

        if self.n_vision_history == 1:
            ext_img = _proc(ep.ext_bytes[t])
            wrist_img = _proc(ep.wrist_bytes[t])
            images = torch.from_numpy(np.stack([ext_img, wrist_img], axis=0))
            image_mask = torch.ones((2,), dtype=torch.bool)
        else:
            # Match SWEEP-Bench's OpenPiDroidPolicy: historical steps carry exterior frames only;
            # wrist view is valid only at the current timestep (masked out for historical frames).
            wrist_cur = _proc(ep.wrist_bytes[t])
            zeros_wrist = np.zeros_like(wrist_cur)
            frames = []
            mask_rows = []
            for offset in self.exterior_history:
                hist_t = max(0, t + offset)
                frames.append(np.stack([_proc(ep.ext_bytes[hist_t]), zeros_wrist], axis=0))
                mask_rows.append([True, False])
            frames.append(np.stack([_proc(ep.ext_bytes[t]), wrist_cur], axis=0))
            mask_rows.append([True, True])
            images = torch.from_numpy(np.stack(frames, axis=0))
            image_mask = torch.tensor(mask_rows, dtype=torch.bool)

        # Causal proprioceptive state history [n_history, S]
        hist_indices = [max(0, t - (self.n_history - 1) + i) for i in range(self.n_history)]
        raw_state_hist = self._append_speed(ep.states[hist_indices], rec.belt_speed)
        norm_state_hist = self.normalizer.normalize_state(torch.from_numpy(raw_state_hist))
        norm_state = norm_state_hist[-1]

        # Action chunk [H, A] with terminal-hold padding + pad mask
        action_indices = [min(length - 1, t + k) for k in range(self.action_horizon)]
        raw_actions = ep.actions[action_indices]
        norm_actions = self.normalizer.normalize_action(torch.from_numpy(raw_actions))
        action_pad_mask = torch.tensor([t + k >= length for k in range(self.action_horizon)], dtype=torch.bool)

        return PolicyBatch(
            images=images,
            state=norm_state,
            task_id=torch.tensor(rec.task_id, dtype=torch.long),
            actions=norm_actions,
            image_mask=image_mask,
            action_pad_mask=action_pad_mask,
            state_history=norm_state_hist if self.n_history > 1 else None,
        )
