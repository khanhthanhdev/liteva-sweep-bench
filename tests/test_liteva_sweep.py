"""Unit and integration tests for liteva-sweep-bench."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from va_model.config import PolicyConfig
from va_model.data.lerobot import collate_policy_batches
from va_model.models.policy import VisionActionPolicy
from va_model.training.checkpoint import save_checkpoint

from liteva_sweep.dataset import (
    EXPECTED_SCHEMA,
    SweepBenchDataset,
    compute_dataset_norm_stats,
    scan_sweep_roots,
)
from liteva_sweep.normalizer import DEFAULT_SPEED_NORM, SweepNormalizer, compute_norm_stats
from liteva_sweep.serve import LiteVACheckpointPolicy


def _png_bytes(color: tuple[int, int, int], size: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_fake_sweep_dataset(root: Path, *, num_episodes: int = 2, length: int = 10, belt_speed: float = 0.25) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    info = {
        "codebase_version": "v2.1",
        "robot_type": "panda",
        "total_episodes": num_episodes,
        "total_frames": num_episodes * length,
        "chunks_size": 1000,
        "fps": 20,
        "bench_schema": {"name": EXPECTED_SCHEMA},
        "bench_collection": {"task_id": "ConveyorHexSocket-v0"},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    episodes_lines = []
    prov_lines = []
    rng = np.random.default_rng(0)

    for ep in range(num_episodes):
        prompt = "seat the hex bit into the hex socket on the conveyor belt"
        episodes_lines.append(json.dumps({"episode_index": ep, "tasks": [prompt], "length": length}))
        prov_lines.append(json.dumps({"episode_index": ep, "belt_speed": belt_speed}))

        ext_imgs = [{"bytes": _png_bytes((ep * 40 + t * 5, 100, 150))} for t in range(length)]
        wrist_imgs = [{"bytes": _png_bytes((50, ep * 40 + t * 5, 200))} for t in range(length)]
        joints = rng.normal(size=(length, 7)).astype(np.float32)
        gripper = rng.uniform(0.0, 1.0, size=(length, 1)).astype(np.float32)
        actions = np.concatenate([joints + 0.01, gripper], axis=1).astype(np.float32)

        table = pa.table(
            {
                "exterior_image_1_left": ext_imgs,
                "wrist_image_left": wrist_imgs,
                "joint_position": [row.tolist() for row in joints],
                "gripper_position": [row.tolist() for row in gripper],
                "actions": [row.tolist() for row in actions],
                "frame_index": list(range(length)),
            }
        )
        pq.write_table(table, root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")

    (root / "meta" / "episodes.jsonl").write_text("\n".join(episodes_lines) + "\n", encoding="utf-8")
    (root / "meta" / "bench_episode_provenance.jsonl").write_text("\n".join(prov_lines) + "\n", encoding="utf-8")
    return root


def _tiny_policy_config(*, n_vision_history: int = 1, state_dim: int = 8) -> PolicyConfig:
    return PolicyConfig.from_mapping(
        {
            "d_model": 64,
            "num_tasks": 1,
            "task_tokens": 1,
            "state_dim": state_dim,
            "state_tokens": 2,
            "n_history": 5,
            "n_vision_history": n_vision_history,
            "state_history_routing": "prior_only",
            "action_dim": 8,
            "action_horizon": 16,
            "vision": {
                "backbone": "convnext_v2_atto",
                "num_views": 2,
                "tokens_per_view": 4,
                "pretrained": False,
                "weights_path": None,
            },
            "mot": {
                "num_layers": 2,
                "num_heads": 4,
                "dim_feedforward": 128,
                "state_mode": "action_shared",
                "time_conditioning": "adaln_zero",
            },
            "flow": {"num_inference_steps": 2, "loss": "l1"},
            "source_prior": {"mode": "mean", "hidden_dim": 64, "align_loss_weight": 0.1},
        }
    )


def test_normalizer_roundtrip_and_speed():
    rng = np.random.default_rng(7)
    states = rng.normal(size=(100, 8)).astype(np.float32)
    actions = rng.normal(size=(100, 8)).astype(np.float32)

    art = compute_norm_stats(states, actions)
    norm = SweepNormalizer(art, mode="bounds_99")
    act_t = torch.from_numpy(actions[:5])
    recovered = norm.unnormalize_action(norm.normalize_action(act_t))
    assert torch.allclose(recovered, act_t, atol=1e-4)

    art_spd = compute_norm_stats(states, actions, speed_norm=DEFAULT_SPEED_NORM)
    norm_spd = SweepNormalizer(art_spd, mode="bounds_99")
    s9 = torch.cat([torch.from_numpy(states[:3]), torch.tensor([[0.10], [0.25], [0.40]])], dim=-1)
    out = norm_spd.normalize_state(s9)
    assert out.shape == (3, 9)
    assert torch.allclose(out[:, 8], torch.tensor([-1.0, 0.0, 1.0]), atol=1e-5)


@pytest.mark.parametrize("n_vision_history,speed_cond", [(1, False), (4, False), (1, True)])
def test_dataset_policy_forward_and_serve(tmp_path: Path, n_vision_history: int, speed_cond: bool):
    ds_root = _make_fake_sweep_dataset(tmp_path / "ds", num_episodes=2, length=10, belt_speed=0.30)
    episodes, registry = scan_sweep_roots([ds_root], speed_conditioned=speed_cond)
    speed_norm = DEFAULT_SPEED_NORM if speed_cond else None
    stats = compute_dataset_norm_stats(episodes, speed_norm=speed_norm)
    normalizer = SweepNormalizer(stats, mode="bounds_99")

    ext_hist = (-3, -2, -1) if n_vision_history == 4 else None
    dataset = SweepBenchDataset(
        episodes,
        normalizer,
        action_horizon=16,
        n_history=5,
        n_vision_history=n_vision_history,
        exterior_history=ext_hist,
        image_size=64,
    )
    assert len(dataset) == 20

    batch = collate_policy_batches([dataset[0], dataset[5]])
    cfg = _tiny_policy_config(n_vision_history=n_vision_history, state_dim=9 if speed_cond else 8)
    policy = VisionActionPolicy(cfg)

    loss_out = policy(batch)
    assert torch.isfinite(loss_out.loss)
    loss_out.loss.backward()

    # Save checkpoint and verify LiteVACheckpointPolicy server inference
    ckpt_path = tmp_path / "step_00000001.pt"
    metadata = {
        "bench_schema": EXPECTED_SCHEMA,
        "image_size": [64, 64],
        "normalization": {"mode": "bounds_99", "artifact": stats},
        "task_registry": {"task_to_id": registry.task_to_id},
        "exterior_history": list(dataset.exterior_history),
        "state_history_len": cfg.n_history,
        "speed_norm": speed_norm,
        "random_crop": False,
        "crop_margin": 0.06,
    }
    save_checkpoint(
        ckpt_path,
        model=policy,
        optimizer=torch.optim.AdamW(policy.parameters(), lr=1e-4),
        scheduler=torch.optim.lr_scheduler.LambdaLR(torch.optim.AdamW(policy.parameters()), lambda _: 1.0),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        global_step=1,
        model_config=cfg.to_dict(),
        metadata=metadata,
    )

    served = LiteVACheckpointPolicy(ckpt_path, device="cpu", precision="none", seed=42)
    meta = served.metadata_dict()
    assert meta["model"] == "liteva"
    assert meta["bench_schema"] == EXPECTED_SCHEMA
    assert meta["speed_conditioned"] is speed_cond
    assert meta["exterior_history"] == ([-3, -2, -1] if n_vision_history == 4 else [])

    ext_frame = np.zeros((224, 224, 3), dtype=np.uint8)
    obs = {
        "observation/exterior_image_1_left": np.stack([ext_frame] * n_vision_history) if n_vision_history > 1 else ext_frame,
        "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.zeros((7,), dtype=np.float32),
        "observation/gripper_position": np.array([0.5], dtype=np.float32),
        "observation/state_history": np.zeros((5, 8), dtype=np.float32),
        "prompt": "seat the hex bit into the hex socket on the conveyor belt",
    }
    if speed_cond:
        obs["belt_speed"] = 0.30
    resp = served.infer(obs)
    assert resp["actions"].shape == (16, 8)
    assert resp["actions"].dtype == np.float32
    assert np.isfinite(resp["actions"]).all()
    assert np.all((resp["actions"][:, 7] >= 0.0) & (resp["actions"][:, 7] <= 1.0))


def test_patch_sweep_bench_idempotent(tmp_path: Path):
    # Import patcher script and verify idempotent patching on a fake SWEEP-Bench tree
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import patch_sweep_bench

    sb = tmp_path / "SWEEP-Bench"
    (sb / "sweep_bench" / "policies").mkdir(parents=True)
    (sb / "scripts").mkdir(parents=True)

    (sb / "sweep_bench" / "evaluation.py").write_text(
        '_MODEL_BACKED_POLICIES = (\n    "cosmospolicy",\n)\n'
        'def build_policy():\n'
        '    if name == "cosmospolicy":\n'
        '        from sweep_bench.policies.cosmospolicy import CosmosPolicyDroidPolicy\n\n'
        '        return CosmosPolicyDroidPolicy(host=host, port=port, prompt=prompt)\n',
        encoding="utf-8",
    )
    (sb / "scripts" / "eval.py").write_text(
        '_VLA_POLICIES = (\n    "cosmospolicy",\n)\n'
        '_SPEED_TOKEN_POLICIES = ("openpi", "dynamicvla", "fastwam", "vlajepa")\n',
        encoding="utf-8",
    )

    patch_sweep_bench.patch_sweep_bench(sb)
    patch_sweep_bench.patch_sweep_bench(sb)  # idempotent second call

    assert (sb / "sweep_bench" / "policies" / "liteva.py").is_file()
    eval_py = (sb / "sweep_bench" / "evaluation.py").read_text(encoding="utf-8")
    assert eval_py.count('"liteva",') == 1
    assert eval_py.count('if name == "liteva":') == 1
    cli_py = (sb / "scripts" / "eval.py").read_text(encoding="utf-8")
    assert cli_py.count('"liteva",') == 1
    assert '"liteva"' in cli_py.split("_SPEED_TOKEN_POLICIES", 1)[1]


def _write_test_mp4(path: Path, frames_rgb: list[np.ndarray], fps: int = 20) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for rgb in frames_rgb:
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _make_fake_sweep_v3_dataset(
    root: Path,
    *,
    num_episodes: int = 2,
    length: int = 10,
    belt_speeds: tuple[float, ...] = (0.15, 0.35),
    fps: int = 20,
) -> Path:
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    info = {
        "codebase_version": "v3.0",
        "robot_type": "panda",
        "total_episodes": num_episodes,
        "total_frames": num_episodes * length,
        "chunks_size": 1000,
        "fps": fps,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.images.exterior": {"dtype": "video", "shape": [64, 64, 3]},
            "observation.images.wrist": {"dtype": "video", "shape": [64, 64, 3]},
            "observation.state": {"dtype": "float32", "shape": [8]},
            "action": {"dtype": "float32", "shape": [8]},
            "belt_speed": {"dtype": "float32", "shape": [1]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    rng = np.random.default_rng(123)
    ext_frames: list[np.ndarray] = []
    wrist_frames: list[np.ndarray] = []
    all_states: list[list[float]] = []
    all_actions: list[list[float]] = []
    all_speeds: list[float] = []
    ep_meta_rows: dict[str, list[object]] = {
        "episode_index": [],
        "tasks": [],
        "length": [],
        "data/chunk_index": [],
        "data/file_index": [],
        "dataset_from_index": [],
        "dataset_to_index": [],
        "videos/observation.images.exterior/chunk_index": [],
        "videos/observation.images.exterior/file_index": [],
        "videos/observation.images.exterior/from_timestamp": [],
        "videos/observation.images.exterior/to_timestamp": [],
        "videos/observation.images.wrist/chunk_index": [],
        "videos/observation.images.wrist/file_index": [],
        "videos/observation.images.wrist/from_timestamp": [],
        "videos/observation.images.wrist/to_timestamp": [],
        "stats/belt_speed/mean": [],
    }

    for ep in range(num_episodes):
        sp = belt_speeds[ep % len(belt_speeds)]
        g_from = ep * length
        g_to = g_from + length
        t_from = g_from / fps
        t_to = g_to / fps
        ep_meta_rows["episode_index"].append(ep)
        ep_meta_rows["tasks"].append(["pick up the yellow box from the conveyor belt"])
        ep_meta_rows["length"].append(length)
        ep_meta_rows["data/chunk_index"].append(0)
        ep_meta_rows["data/file_index"].append(0)
        ep_meta_rows["dataset_from_index"].append(g_from)
        ep_meta_rows["dataset_to_index"].append(g_to)
        ep_meta_rows["videos/observation.images.exterior/chunk_index"].append(0)
        ep_meta_rows["videos/observation.images.exterior/file_index"].append(0)
        ep_meta_rows["videos/observation.images.exterior/from_timestamp"].append(t_from)
        ep_meta_rows["videos/observation.images.exterior/to_timestamp"].append(t_to)
        ep_meta_rows["videos/observation.images.wrist/chunk_index"].append(0)
        ep_meta_rows["videos/observation.images.wrist/file_index"].append(0)
        ep_meta_rows["videos/observation.images.wrist/from_timestamp"].append(t_from)
        ep_meta_rows["videos/observation.images.wrist/to_timestamp"].append(t_to)
        ep_meta_rows["stats/belt_speed/mean"].append([sp])

        joints = rng.normal(size=(length, 7)).astype(np.float32)
        gripper = rng.uniform(0.0, 1.0, size=(length, 1)).astype(np.float32)
        states = np.concatenate([joints, gripper], axis=1)
        actions = np.concatenate([joints + 0.02, gripper], axis=1)
        for t in range(length):
            all_states.append(states[t].tolist())
            all_actions.append(actions[t].tolist())
            all_speeds.append(sp)
            ext_frames.append(np.full((64, 64, 3), (ep * 60 + t * 10) % 255, dtype=np.uint8))
            wrist_frames.append(np.full((64, 64, 3), (30 + ep * 50 + t * 8) % 255, dtype=np.uint8))

    pq.write_table(
        pa.table({"observation.state": all_states, "action": all_actions, "belt_speed": all_speeds}),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(pa.table(ep_meta_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    _write_test_mp4(root / "videos" / "observation.images.exterior" / "chunk-000" / "file-000.mp4", ext_frames, fps)
    _write_test_mp4(root / "videos" / "observation.images.wrist" / "chunk-000" / "file-000.mp4", wrist_frames, fps)
    return root


@pytest.mark.parametrize("n_vision_history,speed_cond", [(1, False), (4, False), (1, True)])
def test_v3_video_dataset_and_policy_forward(tmp_path: Path, n_vision_history: int, speed_cond: bool):
    ds_root = _make_fake_sweep_v3_dataset(tmp_path / "sweep80_v3", num_episodes=2, length=10)
    episodes, registry = scan_sweep_roots([ds_root], speed_conditioned=speed_cond)
    assert len(episodes) == 2
    assert all(ep.format_version == "v3.0" for ep in episodes)
    assert episodes[0].belt_speed == pytest.approx(0.15)
    assert episodes[1].belt_speed == pytest.approx(0.35)
    assert episodes[1].row_offset == 10
    assert episodes[1].ext_from_frame == 10

    speed_norm = DEFAULT_SPEED_NORM if speed_cond else None
    stats = compute_dataset_norm_stats(episodes, speed_norm=speed_norm)
    normalizer = SweepNormalizer(stats, mode="bounds_99")

    ext_hist = (-3, -2, -1) if n_vision_history == 4 else None
    dataset = SweepBenchDataset(
        episodes,
        normalizer,
        action_horizon=16,
        n_history=5,
        n_vision_history=n_vision_history,
        exterior_history=ext_hist,
        image_size=64,
    )
    assert len(dataset) == 20

    # Test frames from both episode 0 and episode 1 (non-zero row_offset and video from_frame)
    batch = collate_policy_batches([dataset[0], dataset[14]])
    cfg = _tiny_policy_config(n_vision_history=n_vision_history, state_dim=9 if speed_cond else 8)
    policy = VisionActionPolicy(cfg)
    loss_out = policy(batch)
    assert torch.isfinite(loss_out.loss)
    loss_out.loss.backward()
