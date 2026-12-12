"""SWEEP-Bench LeRobot (v2.1 parquet & v3.0 AV1 video) dataset adapter for LiteVA."""

from __future__ import annotations

import io
import json
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
V3_EXTERIOR_KEY = "observation.images.exterior"
V3_WRIST_KEY = "observation.images.wrist"


@dataclass(frozen=True)
class EpisodeRecord:
    """Metadata for one episode across one or more SWEEP-Bench dataset roots."""

    parquet_path: Path
    episode_index: int
    length: int
    task_prompt: str
    task_id: int
    belt_speed: float | None
    format_version: str = "v2.1"
    row_offset: int = 0
    fps: int = 20
    ext_video_path: Path | None = None
    ext_from_frame: int = 0
    wrist_video_path: Path | None = None
    wrist_from_frame: int = 0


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


def _scalar_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return float(val[0]) if val else None
    if isinstance(val, np.ndarray):
        return float(val.reshape(-1)[0]) if val.size else None
    return float(val)


def _scan_v3_root(
    root: Path,
    info: dict[str, Any],
    *,
    max_remaining: int | None,
    speed_conditioned: bool,
) -> list[dict[str, Any]]:
    """Scan one LeRobot v3.0 dataset root (e.g. `thanhkt/sweep80_av1`)."""
    features = info.get("features") or {}
    for req_key in (V3_EXTERIOR_KEY, V3_WRIST_KEY, "observation.state", "action"):
        if req_key not in features:
            raise ValueError(f"LeRobot v3.0 dataset at {root} missing required feature {req_key!r}")

    fps = int(round(float(info.get("fps", 20))))
    data_tpl = str(info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"))
    video_tpl = str(info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"))

    ep_meta_files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not ep_meta_files:
        raise FileNotFoundError(f"LeRobot v3.0 episode metadata missing under {root / 'meta' / 'episodes'}")

    # Load all episode rows first so we know each sharded data file's starting global index.
    all_rows: list[dict[str, Any]] = []
    file_min_global: dict[tuple[int, int], int] = {}
    ext_c_col = f"videos/{V3_EXTERIOR_KEY}/chunk_index"
    ext_f_col = f"videos/{V3_EXTERIOR_KEY}/file_index"
    ext_t_col = f"videos/{V3_EXTERIOR_KEY}/from_timestamp"
    wri_c_col = f"videos/{V3_WRIST_KEY}/chunk_index"
    wri_f_col = f"videos/{V3_WRIST_KEY}/file_index"
    wri_t_col = f"videos/{V3_WRIST_KEY}/from_timestamp"

    for mf in ep_meta_files:
        schema_names = set(pq.read_schema(mf).names)
        cols = [
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            ext_c_col,
            ext_f_col,
            ext_t_col,
            wri_c_col,
            wri_f_col,
            wri_t_col,
        ]
        has_speed_stat = "stats/belt_speed/mean" in schema_names
        if has_speed_stat:
            cols.append("stats/belt_speed/mean")
        table = pq.read_table(mf, columns=cols)
        py = table.to_pydict()
        n = table.num_rows
        for i in range(n):
            d_chunk = int(py["data/chunk_index"][i])
            d_file = int(py["data/file_index"][i])
            g_from = int(py["dataset_from_index"][i])
            key = (d_chunk, d_file)
            prev_min = file_min_global.get(key)
            if prev_min is None or g_from < prev_min:
                file_min_global[key] = g_from
            all_rows.append(
                {
                    "episode_index": int(py["episode_index"][i]),
                    "tasks": py["tasks"][i],
                    "length": int(py["length"][i]),
                    "data_chunk": d_chunk,
                    "data_file": d_file,
                    "g_from": g_from,
                    "ext_chunk": int(py[ext_c_col][i]),
                    "ext_file": int(py[ext_f_col][i]),
                    "ext_from_ts": float(py[ext_t_col][i]),
                    "wri_chunk": int(py[wri_c_col][i]),
                    "wri_file": int(py[wri_f_col][i]),
                    "wri_from_ts": float(py[wri_t_col][i]),
                    "belt_speed": _scalar_float(py["stats/belt_speed/mean"][i]) if has_speed_stat else None,
                }
            )

    # Sort deterministically by episode_index
    all_rows.sort(key=lambda r: r["episode_index"])

    # If stats/belt_speed/mean wasn't stored in episode metadata, fall back to reading belt_speed from data parquet.
    fallback_speed_cache: dict[Path, np.ndarray] = {}
    scanned: list[dict[str, Any]] = []
    for row in all_rows:
        tasks = row["tasks"] or []
        if not tasks:
            raise ValueError(f"{root} episode {row['episode_index']} has no task prompt in meta/episodes")
        prompt = str(tasks[0])
        d_key = (row["data_chunk"], row["data_file"])
        pq_path = root / data_tpl.format(chunk_index=row["data_chunk"], file_index=row["data_file"])
        if not pq_path.is_file():
            raise FileNotFoundError(f"LeRobot v3.0 data parquet missing: {pq_path}")
        ext_path = root / video_tpl.format(
            video_key=V3_EXTERIOR_KEY, chunk_index=row["ext_chunk"], file_index=row["ext_file"]
        )
        wri_path = root / video_tpl.format(
            video_key=V3_WRIST_KEY, chunk_index=row["wri_chunk"], file_index=row["wri_file"]
        )
        if not ext_path.is_file():
            raise FileNotFoundError(f"LeRobot v3.0 exterior video missing: {ext_path}")
        if not wri_path.is_file():
            raise FileNotFoundError(f"LeRobot v3.0 wrist video missing: {wri_path}")

        row_offset = row["g_from"] - file_min_global[d_key]
        belt_speed = row["belt_speed"]
        if belt_speed is None and speed_conditioned:
            if pq_path not in fallback_speed_cache:
                if "belt_speed" in set(pq.read_schema(pq_path).names):
                    col = pq.read_table(pq_path, columns=["belt_speed"]).column("belt_speed").to_numpy()
                    fallback_speed_cache[pq_path] = np.asarray(col, dtype=np.float32).reshape(-1)
                else:
                    fallback_speed_cache[pq_path] = np.array([], dtype=np.float32)
            arr = fallback_speed_cache[pq_path]
            if arr.size > row_offset:
                belt_speed = float(arr[row_offset])
        if speed_conditioned and belt_speed is None:
            raise ValueError(
                f"{root} episode {row['episode_index']} has no belt_speed "
                "(required for speed-conditioned training)"
            )

        scanned.append(
            {
                "parquet_path": pq_path,
                "episode_index": row["episode_index"],
                "length": row["length"],
                "task_prompt": prompt,
                "belt_speed": belt_speed,
                "format_version": "v3.0",
                "row_offset": row_offset,
                "fps": fps,
                "ext_video_path": ext_path,
                "ext_from_frame": int(round(row["ext_from_ts"] * fps)),
                "wrist_video_path": wri_path,
                "wrist_from_frame": int(round(row["wri_from_ts"] * fps)),
            }
        )
        if max_remaining is not None and len(scanned) >= max_remaining:
            break
    return scanned


def scan_sweep_roots(
    roots: Sequence[str | Path],
    *,
    task_registry: TaskRegistry | None = None,
    max_episodes: int | None = None,
    speed_conditioned: bool = False,
) -> tuple[list[EpisodeRecord], TaskRegistry]:
    """Scan one or more SWEEP-Bench dataset roots (LeRobot v2.1 parquet or v3.0 AV1 video)."""

    if not roots:
        raise ValueError("at least one SWEEP-Bench dataset root is required")

    raw_episodes: list[dict[str, Any]] = []
    prompts_seen: set[str] = set()

    for root_item in roots:
        root = Path(root_item)
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"SWEEP-Bench dataset info.json not found: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        version = str(info.get("codebase_version", "v2.1"))

        if version.startswith("v3"):
            remaining = None if max_episodes is None else max(0, max_episodes - len(raw_episodes))
            if remaining == 0:
                break
            v3_rows = _scan_v3_root(
                root,
                info,
                max_remaining=remaining,
                speed_conditioned=speed_conditioned,
            )
            for row in v3_rows:
                prompts_seen.add(row["task_prompt"])
                raw_episodes.append(row)
        else:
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
                raw_episodes.append(
                    {
                        "parquet_path": parquet_path,
                        "episode_index": ep_idx,
                        "length": length,
                        "task_prompt": prompt,
                        "belt_speed": belt_speed,
                        "format_version": "v2.1",
                        "row_offset": 0,
                        "fps": int(round(float(info.get("fps", 20)))),
                        "ext_video_path": None,
                        "ext_from_frame": 0,
                        "wrist_video_path": None,
                        "wrist_from_frame": 0,
                    }
                )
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
            parquet_path=r["parquet_path"],
            episode_index=r["episode_index"],
            length=r["length"],
            task_prompt=r["task_prompt"],
            task_id=task_registry.task_to_id[r["task_prompt"]],
            belt_speed=r["belt_speed"],
            format_version=r["format_version"],
            row_offset=r["row_offset"],
            fps=r["fps"],
            ext_video_path=r["ext_video_path"],
            ext_from_frame=r["ext_from_frame"],
            wrist_video_path=r["wrist_video_path"],
            wrist_from_frame=r["wrist_from_frame"],
        )
        for r in raw_episodes
    ]
    return records, task_registry


def _read_v3_states_actions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read `observation.state` and `action` from a LeRobot v3.0 sharded parquet file as `[N, 8]` float32."""
    table = pq.read_table(path, columns=["observation.state", "action"])
    state_arr = table.column("observation.state").combine_chunks()
    action_arr = table.column("action").combine_chunks()
    # Fast zero-copy path for FixedSizeListArray; falls back cleanly for variable-size list arrays.
    if hasattr(state_arr, "values") and getattr(state_arr.type, "list_size", None) is not None:
        states = np.asarray(state_arr.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
            len(state_arr), state_arr.type.list_size
        )
    else:
        states = np.asarray(state_arr.to_pylist(), dtype=np.float32)
    if hasattr(action_arr, "values") and getattr(action_arr.type, "list_size", None) is not None:
        actions = np.asarray(action_arr.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
            len(action_arr), action_arr.type.list_size
        )
    else:
        actions = np.asarray(action_arr.to_pylist(), dtype=np.float32)
    return states, actions


def compute_dataset_norm_stats(
    episodes: Sequence[EpisodeRecord],
    *,
    speed_norm: dict[str, float] | None = None,
) -> dict[str, object]:
    """Compute exact state/action normalization statistics across all scanned episodes."""

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []

    v3_by_file: dict[Path, list[EpisodeRecord]] = defaultdict(list)
    for ep in episodes:
        if ep.format_version.startswith("v3"):
            v3_by_file[ep.parquet_path].append(ep)
        else:
            table = pq.read_table(ep.parquet_path, columns=["joint_position", "gripper_position", "actions"])
            joints = np.asarray(table.column("joint_position").to_pylist(), dtype=np.float32)
            gripper = np.asarray(table.column("gripper_position").to_pylist(), dtype=np.float32)
            actions = np.asarray(table.column("actions").to_pylist(), dtype=np.float32)
            all_states.append(np.concatenate([joints, gripper], axis=1))
            all_actions.append(actions)

    for path, eps in v3_by_file.items():
        states_all, actions_all = _read_v3_states_actions(path)
        for ep in eps:
            sl = slice(ep.row_offset, ep.row_offset + ep.length)
            all_states.append(states_all[sl])
            all_actions.append(actions_all[sl])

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


class _VideoFrameCache:
    """Lazy, worker-safe random-access video frame decoder (torchcodec primary, PyAV fallback)."""

    def __init__(self, max_open: int = 8) -> None:
        self.max_open = max(1, int(max_open))
        self._backend: str | None = None
        self._decoders: OrderedDict[Path, Any] = OrderedDict()

    def _detect_backend(self) -> str:
        if self._backend is not None:
            return self._backend
        try:
            import torchcodec.decoders  # noqa: F401

            self._backend = "torchcodec"
            return self._backend
        except Exception:
            pass
        try:
            import av  # noqa: F401

            self._backend = "pyav"
            return self._backend
        except Exception as exc:
            raise ImportError(
                "Reading LeRobot v3.0 video datasets (e.g. thanhkt/sweep80_av1) requires either "
                "`torchcodec` (recommended, fastest) or `av` (PyAV). Install with `pip install av` "
                "or `pip install torchcodec`."
            ) from exc

    def _get_decoder(self, path: Path) -> Any:
        dec = self._decoders.get(path)
        if dec is not None:
            self._decoders.move_to_end(path)
            return dec
        backend = self._detect_backend()
        if backend == "torchcodec":
            from torchcodec.decoders import VideoDecoder

            dec = VideoDecoder(str(path), num_ffmpeg_threads=1)
        else:
            import av

            container = av.open(str(path))
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            dec = (container, stream)
        self._decoders[path] = dec
        if len(self._decoders) > self.max_open:
            _, evicted = self._decoders.popitem(last=False)
            if isinstance(evicted, tuple):
                evicted[0].close()
        return dec

    def get_frames(self, path: Path, frame_indices: Sequence[int], fps: int) -> list[np.ndarray]:
        """Decode RGB uint8 `[H, W, 3]` frames at exact 0-based `frame_indices` in `path`."""
        backend = self._detect_backend()
        dec = self._get_decoder(path)

        if backend == "torchcodec":
            num_frames = int(dec.metadata.num_frames)
            clamped = [min(max(int(i), 0), num_frames - 1) for i in frame_indices]
            batch = dec.get_frames_at(indices=clamped).data  # [N, 3, H, W] uint8
            hwc = batch.permute(0, 2, 3, 1).contiguous().numpy()
            return [hwc[k] for k in range(hwc.shape[0])]

        # PyAV fallback: seek once to the earliest requested frame and collect all requested indices.
        container, stream = dec
        time_base = float(stream.time_base)
        avg_fps = float(stream.average_rate) if stream.average_rate is not None else float(fps)
        total_frames = int(stream.frames) if stream.frames else None

        clamped = [
            min(max(int(i), 0), total_frames - 1) if total_frames else max(int(i), 0)
            for i in frame_indices
        ]
        min_idx = min(clamped)
        max_idx = max(clamped)
        needed = set(clamped)

        target_pts = int(round((min_idx / avg_fps) / time_base)) if time_base > 0 else 0
        container.seek(max(0, target_pts), stream=stream, backward=True, any_frame=False)

        decoded: dict[int, np.ndarray] = {}
        last_rgb: np.ndarray | None = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            f_idx = int(round(frame.pts * time_base * avg_fps))
            if f_idx in needed or f_idx <= max_idx:
                rgb = frame.to_ndarray(format="rgb24")
                last_rgb = rgb
                if f_idx in needed:
                    decoded[f_idx] = rgb
            if f_idx >= max_idx and len(decoded) == len(needed):
                break

        result: list[np.ndarray] = []
        for idx in clamped:
            if idx in decoded:
                result.append(decoded[idx])
            elif last_rgb is not None:
                result.append(last_rgb)
            else:
                raise RuntimeError(f"Failed to decode frame {idx} from {path}")
        return result

    def __getstate__(self) -> dict[str, Any]:
        # Drop open C/FFmpeg handles when pickled for DataLoader worker spawn/fork.
        return {"max_open": self.max_open}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.max_open = state["max_open"]
        self._backend = None
        self._decoders = OrderedDict()


class SweepBenchDataset(Dataset[PolicyBatch]):
    """Read SWEEP-Bench episodes (v2.1 parquet or v3.0 AV1 video) into LiteVA's `PolicyBatch`."""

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
        video_cache_size: int = 8,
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
        self._v3_parquet_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
        self._video_cache = _VideoFrameCache(max_open=video_cache_size)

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

    def _get_v3_states_actions(self, rec: EpisodeRecord) -> tuple[np.ndarray, np.ndarray]:
        cached = self._v3_parquet_cache.get(rec.parquet_path)
        if cached is None:
            cached = _read_v3_states_actions(rec.parquet_path)
            self._v3_parquet_cache[rec.parquet_path] = cached
        sl = slice(rec.row_offset, rec.row_offset + rec.length)
        return cached[0][sl], cached[1][sl]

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
        crop_frac = random_crop_fraction() if self.random_crop else None

        def _proc_rgb(rgb: np.ndarray) -> np.ndarray:
            return preprocess_rgb_fast(
                rgb,
                self.image_size,
                random_crop=self.random_crop,
                crop_fraction=crop_frac,
                crop_margin=self.crop_margin,
            )

        if rec.format_version.startswith("v3"):
            assert rec.ext_video_path is not None and rec.wrist_video_path is not None
            states, actions = self._get_v3_states_actions(rec)
            length = states.shape[0]
            if self.n_vision_history == 1:
                ext_rgb = self._video_cache.get_frames(rec.ext_video_path, [rec.ext_from_frame + t], rec.fps)[0]
                wrist_rgb = self._video_cache.get_frames(rec.wrist_video_path, [rec.wrist_from_frame + t], rec.fps)[0]
                images = torch.from_numpy(np.stack([_proc_rgb(ext_rgb), _proc_rgb(wrist_rgb)], axis=0))
                image_mask = torch.ones((2,), dtype=torch.bool)
            else:
                ext_indices = [rec.ext_from_frame + max(0, t + offset) for offset in self.exterior_history]
                ext_indices.append(rec.ext_from_frame + t)
                ext_rgbs = self._video_cache.get_frames(rec.ext_video_path, ext_indices, rec.fps)
                wrist_rgb = self._video_cache.get_frames(rec.wrist_video_path, [rec.wrist_from_frame + t], rec.fps)[0]
                wrist_cur = _proc_rgb(wrist_rgb)
                zeros_wrist = np.zeros_like(wrist_cur)
                frames = []
                mask_rows = []
                for ext_rgb in ext_rgbs[:-1]:
                    frames.append(np.stack([_proc_rgb(ext_rgb), zeros_wrist], axis=0))
                    mask_rows.append([True, False])
                frames.append(np.stack([_proc_rgb(ext_rgbs[-1]), wrist_cur], axis=0))
                mask_rows.append([True, True])
                images = torch.from_numpy(np.stack(frames, axis=0))
                image_mask = torch.tensor(mask_rows, dtype=torch.bool)
        else:
            ep = self._get_episode(ep_i)
            states, actions = ep.states, ep.actions
            length = states.shape[0]

            if self.n_vision_history == 1:
                ext_img = _proc_rgb(_decode_rgb_bytes(ep.ext_bytes[t]))
                wrist_img = _proc_rgb(_decode_rgb_bytes(ep.wrist_bytes[t]))
                images = torch.from_numpy(np.stack([ext_img, wrist_img], axis=0))
                image_mask = torch.ones((2,), dtype=torch.bool)
            else:
                # Match SWEEP-Bench's OpenPiDroidPolicy: historical steps carry exterior frames only;
                # wrist view is valid only at the current timestep (masked out for historical frames).
                wrist_cur = _proc_rgb(_decode_rgb_bytes(ep.wrist_bytes[t]))
                zeros_wrist = np.zeros_like(wrist_cur)
                frames = []
                mask_rows = []
                for offset in self.exterior_history:
                    hist_t = max(0, t + offset)
                    frames.append(np.stack([_proc_rgb(_decode_rgb_bytes(ep.ext_bytes[hist_t])), zeros_wrist], axis=0))
                    mask_rows.append([True, False])
                frames.append(np.stack([_proc_rgb(_decode_rgb_bytes(ep.ext_bytes[t])), wrist_cur], axis=0))
                mask_rows.append([True, True])
                images = torch.from_numpy(np.stack(frames, axis=0))
                image_mask = torch.tensor(mask_rows, dtype=torch.bool)

        # Causal proprioceptive state history [n_history, S]
        hist_indices = [max(0, t - (self.n_history - 1) + i) for i in range(self.n_history)]
        raw_state_hist = self._append_speed(states[hist_indices], rec.belt_speed)
        norm_state_hist = self.normalizer.normalize_state(torch.from_numpy(raw_state_hist))
        norm_state = norm_state_hist[-1]

        # Action chunk [H, A] with terminal-hold padding + pad mask
        action_indices = [min(length - 1, t + k) for k in range(self.action_horizon)]
        raw_actions = actions[action_indices]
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
