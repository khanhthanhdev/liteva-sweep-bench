"""Single-GPU training entry point for LiteVA on SWEEP-Bench."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from va_model.config import PolicyConfig
from va_model.data.lerobot import collate_policy_batches
from va_model.data.task_registry import TaskRegistry
from va_model.data.transforms import parse_image_size
from va_model.training.checkpoint import resolve_checkpoint
from va_model.training.trainer import PolicyTrainer

from .dataset import EXPECTED_SCHEMA, SweepBenchDataset, compute_dataset_norm_stats, scan_sweep_roots
from .models import ImprovedMoTExtras, build_policy
from .normalizer import DEFAULT_SPEED_NORM, SweepNormalizer


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_offsets(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LiteVA on SWEEP-Bench LeRobot parquet datasets.")
    parser.add_argument("--config", type=Path, required=True, help="Path to LiteVA YAML model config.")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="One or more SWEEP-Bench LeRobot dataset root directories.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints and logs.")
    parser.add_argument("--weights-path", type=Path, default=None, help="Override vision.weights_path.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained vision backbone loading.")
    parser.add_argument("--norm-stats", type=Path, default=None, help="Optional precomputed norm_stats.json.")
    parser.add_argument(
        "--norm-mode",
        default="bounds_99",
        choices=("bounds_99", "minmax", "meanstd", "identity"),
        help="State/action normalization mode.",
    )
    parser.add_argument("--task-registry", type=Path, default=None, help="Optional existing task_registry.json.")
    parser.add_argument(
        "--exterior-history",
        type=str,
        default=None,
        help="Comma-separated negative frame offsets for n_vision_history > 1 (e.g. '-3,-2,-1').",
    )
    parser.add_argument(
        "--speed-conditioned",
        action="store_true",
        help="Append normalized belt speed to state (requires state_dim=9 and provenance belt speeds).",
    )
    parser.add_argument("--image-size", type=str, default="224", help="Input image size (default: 224).")
    parser.add_argument("--random-crop", action="store_true", help="Enable shared multi-view random crop.")
    parser.add_argument("--crop-margin", type=float, default=0.06, help="Random crop margin fraction.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Cap total episodes (useful for smoke tests).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Backbone freeze steps before fine-tuning.")
    parser.add_argument("--lr-warmup-steps", type=int, default=1000, help="Linear LR warmup steps.")
    parser.add_argument("--lr-schedule", default="constant", choices=("constant", "cosine"))
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.5)
    parser.add_argument("--precision", default="bf16", choices=("none", "bf16", "fp16"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-every", type=int, default=10000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--compile-vision", action="store_true")
    parser.add_argument("--compile-mot", action="store_true")
    parser.add_argument("--fused-optimizer", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume training from.")
    parser.add_argument(
        "--mot-variant",
        default=None,
        choices=("base", "improved"),
        help="Override Prefix-MoT variant ('base' or 'improved'; defaults to YAML mot_variant or 'base').",
    )
    parser.add_argument("--no-rmsnorm", action="store_true", help="Ablation: disable RMSNorm in improved MoT.")
    parser.add_argument("--no-qk-norm", action="store_true", help="Ablation: disable QK-Norm in improved MoT.")
    parser.add_argument("--no-swiglu", action="store_true", help="Ablation: disable SwiGLU in improved MoT.")
    parser.add_argument("--no-time-rope", action="store_true", help="Ablation: disable Time RoPE in improved MoT.")
    parser.add_argument(
        "--no-state-adaln", action="store_true", help="Ablation: disable state-fused adaLN-Zero in improved MoT."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _set_seed(args.seed)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_payload: dict | None = None
    if args.resume is not None:
        resolved_resume = resolve_checkpoint(args.resume)
        resume_payload = torch.load(resolved_resume, map_location="cpu", weights_only=False)
        resume_meta = resume_payload.get("metadata", {})
        mot_variant = args.mot_variant or str(resume_meta.get("mot_variant", "base"))
        mot_extras = ImprovedMoTExtras.from_mapping(resume_meta.get("mot_extras"))
        config = PolicyConfig.from_mapping(resume_payload["model_config"])
        print(
            f"[liteva-sweep] Resuming from {resolved_resume} (step={resume_payload['global_step']}, "
            f"mot_variant={mot_variant})"
        )
    else:
        raw_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        mot_variant = args.mot_variant or str(raw_yaml.get("mot_variant", "base"))
        mot_extras = ImprovedMoTExtras.from_mapping(raw_yaml.get("mot_extras"))
        if mot_variant == "improved":
            mot_extras = replace(
                mot_extras,
                use_rmsnorm=mot_extras.use_rmsnorm and not args.no_rmsnorm,
                use_qk_norm=mot_extras.use_qk_norm and not args.no_qk_norm,
                use_swiglu=mot_extras.use_swiglu and not args.no_swiglu,
                use_time_rope=mot_extras.use_time_rope and not args.no_time_rope,
                fuse_state_in_adaln=mot_extras.fuse_state_in_adaln and not args.no_state_adaln,
            )

        config = PolicyConfig.from_mapping(raw_yaml)
        vision_cfg = config.vision
        if args.no_pretrained:
            vision_cfg = replace(vision_cfg, pretrained=False, weights_path=None)
        elif args.weights_path is not None:
            vision_cfg = replace(vision_cfg, weights_path=str(args.weights_path))
        config = replace(config, vision=vision_cfg)

    expected_state_dim = 9 if args.speed_conditioned else 8
    if config.state_dim != expected_state_dim:
        raise ValueError(
            f"config.state_dim={config.state_dim} does not match speed_conditioned={args.speed_conditioned} "
            f"(expected {expected_state_dim})"
        )
    if config.action_dim != 8:
        raise ValueError(f"SWEEP-Bench Panda expects action_dim=8, got {config.action_dim}")
    if config.vision.num_views != 2:
        raise ValueError(f"SWEEP-Bench droid_panda_v3 expects vision.num_views=2, got {config.vision.num_views}")

    if args.task_registry is not None:
        existing_registry = TaskRegistry.from_json(args.task_registry)
    elif resume_payload is not None:
        existing_registry = TaskRegistry(resume_payload["metadata"]["task_registry"]["task_to_id"])
    else:
        existing_registry = None

    episodes, task_registry = scan_sweep_roots(
        args.data,
        task_registry=existing_registry,
        max_episodes=args.max_episodes,
        speed_conditioned=args.speed_conditioned,
    )

    num_tasks = len(task_registry.task_to_id)
    if config.num_tasks != num_tasks:
        print(f"[liteva-sweep] Updating model.num_tasks from {config.num_tasks} -> {num_tasks} to match dataset.")
        config = replace(config, num_tasks=num_tasks)

    speed_norm = DEFAULT_SPEED_NORM if args.speed_conditioned else None
    if args.norm_stats is not None:
        norm_artifact = json.loads(args.norm_stats.read_text(encoding="utf-8"))
    elif resume_payload is not None:
        norm_artifact = resume_payload["metadata"]["normalization"]["artifact"]
    else:
        print(f"[liteva-sweep] Computing normalization stats over {len(episodes)} episodes...")
        norm_artifact = compute_dataset_norm_stats(episodes, speed_norm=speed_norm)

    norm_path = output_dir / "norm_stats.json"
    norm_path.write_text(json.dumps(norm_artifact, indent=2), encoding="utf-8")
    registry_path = output_dir / "task_registry.json"
    registry_path.write_text(
        json.dumps({"task_to_id": task_registry.task_to_id}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    normalizer = SweepNormalizer(norm_artifact, mode=args.norm_mode)
    image_size = parse_image_size(args.image_size)
    exterior_offsets = _parse_offsets(args.exterior_history)

    dataset = SweepBenchDataset(
        episodes,
        normalizer,
        action_horizon=config.action_horizon,
        n_history=config.n_history,
        n_vision_history=config.n_vision_history,
        exterior_history=exterior_offsets,
        image_size=image_size,
        random_crop=args.random_crop,
        crop_margin=args.crop_margin,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=len(dataset) >= args.batch_size,
        collate_fn=collate_policy_batches,
        persistent_workers=args.num_workers > 0,
    )

    policy = build_policy(
        config,
        mot_variant=mot_variant,
        mot_extras=mot_extras if mot_variant == "improved" else None,
        exterior_history=dataset.exterior_history,
    )
    counts = policy.parameter_counts()
    print(
        f"[liteva-sweep] {type(policy).__name__} (mot_variant={mot_variant}): "
        f"{counts['total'] / 1e6:.2f}M total params ({counts['trainable'] / 1e6:.2f}M trainable) | "
        f"episodes={len(episodes)}, frames={len(dataset)}, tasks={num_tasks}, "
        f"n_vision_history={config.n_vision_history}, exterior_history={list(dataset.exterior_history)}, "
        f"n_history={config.n_history}, speed_conditioned={args.speed_conditioned}"
    )

    metadata = {
        "bench_schema": EXPECTED_SCHEMA,
        "mot_variant": mot_variant,
        "mot_extras": mot_extras.to_dict() if mot_variant == "improved" else None,
        "image_size": list(image_size),
        "normalization": {
            "mode": args.norm_mode,
            "artifact": norm_artifact,
        },
        "task_registry": {
            "task_to_id": task_registry.task_to_id,
        },
        "exterior_history": list(dataset.exterior_history),
        "state_history_len": config.n_history,
        "speed_norm": speed_norm,
        "random_crop": bool(args.random_crop),
        "crop_margin": float(args.crop_margin),
    }

    (output_dir / "resolved_model_config.json").write_text(
        json.dumps(config.to_dict(), indent=2), encoding="utf-8"
    )
    (output_dir / "resolved_train_args.json").write_text(
        json.dumps(
            {k: str(v) if isinstance(v, Path) else [str(p) for p in v] if isinstance(v, list) else v for k, v in vars(args).items()},
            indent=2,
        ),
        encoding="utf-8",
    )

    trainer = PolicyTrainer(
        policy=policy,
        loader=loader,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        warmup_steps=args.warmup_steps,
        lr_warmup_steps=args.lr_warmup_steps,
        max_steps=args.max_steps,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        precision=args.precision,
        device=args.device,
        output_dir=output_dir,
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
        metadata=metadata,
        lr_schedule=args.lr_schedule,
        tensorboard=args.tensorboard,
        compile_mot=args.compile_mot,
        compile_vision=args.compile_vision,
        fused_optimizer=args.fused_optimizer,
    )

    if args.resume is not None:
        trainer.resume(args.resume)

    trainer.fit()
    print(f"[liteva-sweep] Training complete. Latest checkpoint saved in {output_dir}")


if __name__ == "__main__":
    main()
