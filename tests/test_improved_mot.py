"""Unit and integration tests for ImprovedPrefixMoT and Base vs Improved comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from va_model.config import PolicyConfig
from va_model.data.lerobot import collate_policy_batches
from va_model.training.checkpoint import save_checkpoint, update_latest_checkpoint

from liteva_sweep.dataset import EXPECTED_SCHEMA, SweepBenchDataset, compute_dataset_norm_stats, scan_sweep_roots
from liteva_sweep.models import ImprovedMoTExtras, ImprovedPrefixMoT, ImprovedVisionActionPolicy, build_policy
from liteva_sweep.normalizer import DEFAULT_SPEED_NORM, SweepNormalizer
from liteva_sweep.serve import LiteVACheckpointPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_liteva_sweep import _make_fake_sweep_dataset, _tiny_policy_config  # noqa: E402


def test_parameter_parity_at_full_liteva_width():
    """Improved Prefix-MoT should stay within ~1% of base LiteVA parameter count."""
    cfg = PolicyConfig.from_yaml(
        Path(__file__).resolve().parent.parent / "configs" / "liteva_sweep_hist4.yaml"
    )
    # Build without loading external weights for fast CPU unit test
    raw = cfg.to_dict()
    raw["vision"]["pretrained"] = False
    raw["vision"]["weights_path"] = None
    cfg_no_pretrain = PolicyConfig.from_mapping(raw)

    base = build_policy(cfg_no_pretrain, mot_variant="base")
    improved = build_policy(cfg_no_pretrain, mot_variant="improved", exterior_history=(-3, -2, -1))

    base_n = base.parameter_counts()["total"]
    imp_n = improved.parameter_counts()["total"]
    rel_diff = abs(imp_n - base_n) / base_n
    assert rel_diff < 0.01, f"Parameter mismatch too large: base={base_n}, improved={imp_n} ({rel_diff:.3%})"


@pytest.mark.parametrize("n_vision_history,speed_cond", [(1, False), (4, False), (1, True)])
def test_improved_mot_train_save_and_serve(tmp_path: Path, n_vision_history: int, speed_cond: bool):
    ds_root = _make_fake_sweep_dataset(tmp_path / "ds", num_episodes=2, length=10, belt_speed=0.25)
    episodes, registry = scan_sweep_roots([ds_root], speed_conditioned=speed_cond)
    speed_norm = DEFAULT_SPEED_NORM if speed_cond else None
    stats = compute_dataset_norm_stats(episodes, speed_norm=speed_norm)
    normalizer = SweepNormalizer(stats, mode="bounds_99")

    ext_hist = (-3, -2, -1) if n_vision_history == 4 else ()
    dataset = SweepBenchDataset(
        episodes,
        normalizer,
        action_horizon=16,
        n_history=5,
        n_vision_history=n_vision_history,
        exterior_history=ext_hist or None,
        image_size=64,
    )
    batch = collate_policy_batches([dataset[0], dataset[5]])
    cfg = _tiny_policy_config(n_vision_history=n_vision_history, state_dim=9 if speed_cond else 8)
    extras = ImprovedMoTExtras()
    policy = build_policy(cfg, mot_variant="improved", mot_extras=extras, exterior_history=ext_hist)
    assert isinstance(policy, ImprovedVisionActionPolicy)
    assert isinstance(policy.fusion, ImprovedPrefixMoT)

    loss_out = policy(batch)
    assert torch.isfinite(loss_out.loss)
    loss_out.loss.backward()

    # Verify gradients reach state_adaln_proj and SwiGLU / QK-Norm parameters
    assert policy.fusion.state_adaln_proj is not None
    assert policy.fusion.state_adaln_proj[-1].weight.grad is not None

    ckpt_path = tmp_path / "step_00000001.pt"
    metadata = {
        "bench_schema": EXPECTED_SCHEMA,
        "mot_variant": "improved",
        "mot_extras": extras.to_dict(),
        "image_size": [64, 64],
        "normalization": {"mode": "bounds_99", "artifact": stats},
        "task_registry": {"task_to_id": registry.task_to_id},
        "exterior_history": list(ext_hist),
        "state_history_len": cfg.n_history,
        "speed_norm": speed_norm,
        "random_crop": False,
        "crop_margin": 0.06,
    }
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    save_checkpoint(
        ckpt_path,
        model=policy,
        optimizer=opt,
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        global_step=1,
        model_config=cfg.to_dict(),
        metadata=metadata,
    )

    served = LiteVACheckpointPolicy(ckpt_path, device="cpu", precision="none", seed=42)
    assert served.mot_variant == "improved"
    assert isinstance(served.policy, ImprovedVisionActionPolicy)

    ext_frame = np.zeros((224, 224, 3), dtype=np.uint8)
    obs = {
        "observation/exterior_image_1_left": (
            np.stack([ext_frame] * n_vision_history) if n_vision_history > 1 else ext_frame
        ),
        "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.zeros((7,), dtype=np.float32),
        "observation/gripper_position": np.array([0.5], dtype=np.float32),
        "observation/state_history": np.zeros((5, 8), dtype=np.float32),
        "prompt": "seat the hex bit into the hex socket on the conveyor belt",
    }
    if speed_cond:
        obs["belt_speed"] = 0.25
    resp = served.infer(obs)
    assert resp["actions"].shape == (16, 8)
    assert np.isfinite(resp["actions"]).all()
    assert np.all((resp["actions"][:, 7] >= 0.0) & (resp["actions"][:, 7] <= 1.0))


def test_time_rope_sensitive_to_physical_offsets():
    """Different physical history offsets should change cached context keys via Time-Aligned Partial RoPE."""
    torch.manual_seed(0)
    cfg = _tiny_policy_config(n_vision_history=4, state_dim=8)
    p1 = ImprovedVisionActionPolicy(cfg, exterior_history=(-3, -2, -1))
    p2 = ImprovedVisionActionPolicy(cfg, exterior_history=(-6, -4, -2))
    p2.load_state_dict(p1.state_dict())
    p1.eval()
    p2.eval()

    imgs = torch.randn(1, 4, 2, 3, 64, 64)
    tid = torch.tensor([0], dtype=torch.long)
    with torch.no_grad():
        c1 = p1.encode_context(imgs, tid)
        c2 = p2.encode_context(imgs, tid)
    assert not torch.allclose(c1.layers[0].keys, c2.layers[0].keys)


def test_ablation_flags_all_valid():
    cfg = _tiny_policy_config(n_vision_history=1, state_dim=8)
    extras = ImprovedMoTExtras(
        use_rmsnorm=False,
        use_qk_norm=False,
        use_swiglu=False,
        use_time_rope=False,
        fuse_state_in_adaln=False,
    )
    policy = build_policy(cfg, mot_variant="improved", mot_extras=extras)
    assert policy.fusion.state_adaln_proj is None


def test_compare_eval_script(tmp_path: Path):
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import compare_eval

    base_dir = tmp_path / "base"
    imp_dir = tmp_path / "improved"
    base_dir.mkdir()
    imp_dir.mkdir()

    (base_dir / "ConveyorHexSocket-v0__0.25.json").write_text(json.dumps({"success_rate": 0.40}), encoding="utf-8")
    (imp_dir / "ConveyorHexSocket-v0__0.25.json").write_text(json.dumps({"success_rate": 0.65}), encoding="utf-8")
    (base_dir / "StaticHexSocket-v0__static.json").write_text(json.dumps({"success_rate": 0.80}), encoding="utf-8")
    (imp_dir / "StaticHexSocket-v0__static.json").write_text(json.dumps({"success_rate": 0.90}), encoding="utf-8")

    table = compare_eval.compare_eval_dirs(base_dir, imp_dir)
    assert "40.0%" in table
    assert "65.0%" in table
    assert "+25.0 pp" in table
    assert "+17.5 pp" in table


def test_multitask_unseen_prompt_fallback_and_dir_resolution(tmp_path: Path):
    """Multi-task serve should resolve run dirs via latest.json and map unseen object prompts cleanly."""
    cfg = _tiny_policy_config(n_vision_history=1, state_dim=8)
    raw = cfg.to_dict()
    raw["num_tasks"] = 2
    cfg2 = PolicyConfig.from_mapping(raw)
    policy = build_policy(cfg2, mot_variant="improved")

    task_to_id = {
        "pick up the red mug from the conveyor belt": 0,
        "press the blue button on the conveyor belt": 1,
    }
    stats = {
        "state_dim": 8,
        "action_dim": 8,
        "num_frames": 10,
        "norm_stats": {
            "state": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
            "action": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
        },
    }
    run_dir = tmp_path / "run_multitask"
    ckpt = run_dir / "step_00000005.pt"
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    save_checkpoint(
        ckpt,
        model=policy,
        optimizer=opt,
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        global_step=5,
        model_config=cfg2.to_dict(),
        metadata={
            "bench_schema": EXPECTED_SCHEMA,
            "mot_variant": "improved",
            "mot_extras": ImprovedMoTExtras().to_dict(),
            "image_size": [64, 64],
            "normalization": {"mode": "bounds_99", "artifact": stats},
            "task_registry": {"task_to_id": task_to_id},
            "exterior_history": [],
            "state_history_len": cfg2.n_history,
            "speed_norm": None,
        },
    )
    update_latest_checkpoint(run_dir, ckpt)

    # Load by passing run_dir (resolved via latest.json)
    served = LiteVACheckpointPolicy(run_dir, device="cpu", precision="none")
    assert served.global_step == 5
    assert served._resolve_task_id("press the blue button on the conveyor belt") == 1
    # Unseen object name in the pick-up template maps to task 0 instead of crashing
    assert served._resolve_task_id("pick up the green stapler from the conveyor belt") == 0
    assert served._resolve_task_id("press the red button on the conveyor belt") == 1
