"""SWEEP-Bench-compatible WebSocket policy server for LiteVA checkpoints."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import functools
import logging
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, TypedDict

import msgpack
import numpy as np
import torch
import websockets.asyncio.server as _server
import websockets.frames
from pydantic import BaseModel, BeforeValidator, ConfigDict
from va_model.config import PolicyConfig
from va_model.data.task_registry import TaskRegistry
from va_model.data.transforms import normalize_image_size, preprocess_rgb_fast
from va_model.training.checkpoint import CHECKPOINT_VERSION, resolve_checkpoint
from va_model.types import PolicyBatch

from .dataset import EXPECTED_SCHEMA
from .models import ImprovedMoTExtras, build_policy
from .normalizer import SweepNormalizer

BELT_SPEED_FIELD = "belt_speed"
IMAGE_SIZE_WIRE = 224


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: Any) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


def _ndarray(value: object) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError(f"expected an ndarray, got {type(value).__name__}")
    return value


Array = Annotated[np.ndarray, BeforeValidator(_ndarray)]


class InferRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="ignore", populate_by_name=True)
    exterior: Array
    wrist: Array
    joint_position: Array
    gripper_position: Array
    prompt: str
    state_history: Array | None = None
    belt_speed: float | None = None

    @classmethod
    def from_wire(
        cls,
        obs: dict[str, Any],
        *,
        num_exterior: int,
        state_history_len: int,
        conditioned: bool = False,
    ) -> InferRequest:
        speed = obs.get(BELT_SPEED_FIELD)
        if (speed is not None) != conditioned:
            raise ValueError(
                f"this checkpoint was trained {'with' if conditioned else 'without'} belt speed, "
                f"so requests must {'include' if conditioned else 'omit'} {BELT_SPEED_FIELD!r}"
            )
        if speed is not None and (isinstance(speed, bool) or not isinstance(speed, (float, int, np.floating))):
            raise ValueError(f"{BELT_SPEED_FIELD}: expected float in m/s, got {speed!r}")

        raw_hist = obs.get("observation/state_history")
        req = cls(
            exterior=obs.get("observation/exterior_image_1_left"),
            wrist=obs.get("observation/wrist_image_left"),
            joint_position=obs.get("observation/joint_position"),
            gripper_position=obs.get("observation/gripper_position"),
            prompt=obs.get("prompt", ""),
            state_history=raw_hist,
            belt_speed=None if speed is None else float(speed),
        )
        frame = (IMAGE_SIZE_WIRE, IMAGE_SIZE_WIRE, 3)
        exterior_shape = (num_exterior, *frame) if num_exterior > 1 else frame
        for name, value, shape, dtype in (
            ("exterior_image_1_left", req.exterior, exterior_shape, np.uint8),
            ("wrist_image_left", req.wrist, frame, np.uint8),
            ("joint_position", req.joint_position, (7,), np.float32),
            ("gripper_position", req.gripper_position, (1,), np.float32),
        ):
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(
                    f"{name}: expected {np.dtype(dtype).name}{shape}, got {value.dtype.name}{value.shape}"
                )
        if req.state_history is not None:
            expected_hist = (state_history_len, 8)
            if req.state_history.shape != expected_hist or req.state_history.dtype != np.float32:
                raise ValueError(
                    f"state_history: expected float32{expected_hist}, "
                    f"got {req.state_history.dtype.name}{req.state_history.shape}"
                )
        return req


class InferResponse(TypedDict):
    actions: np.ndarray


class ConnectMetadata(TypedDict):
    model: str
    exterior_history: list[int]
    state_history_len: int
    bench_schema: str
    action_horizon: int
    action_space: str
    speed_conditioned: bool


class LiteVACheckpointPolicy:
    """Self-contained LiteVA inference wrapper for SWEEP-Bench WebSocket serving."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        precision: str = "bf16",
        seed: int = 42,
        num_steps: int | None = None,
    ) -> None:
        self.path = resolve_checkpoint(checkpoint).resolve()
        self.device = torch.device(device)
        if precision not in {"none", "bf16", "fp16"}:
            raise ValueError(f"unsupported precision: {precision!r}")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 requires CUDA")

        payload = torch.load(self.path, map_location="cpu", weights_only=False)
        if payload.get("format_version") != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint format: {payload.get('format_version')!r}")

        self.config = PolicyConfig.from_mapping(payload["model_config"])
        self.metadata: dict[str, Any] = payload["metadata"]
        self.global_step = int(payload["global_step"])
        self.image_size = normalize_image_size(self.metadata["image_size"])
        self.exterior_history: list[int] = [int(o) for o in self.metadata.get("exterior_history", [])]
        self.state_history_len: int = int(self.metadata.get("state_history_len", self.config.n_history))
        self.random_crop_eval: bool = bool(self.metadata.get("random_crop", False))
        self.crop_margin: float = float(self.metadata.get("crop_margin", 0.06))
        self.bench_schema: str = str(self.metadata.get("bench_schema", EXPECTED_SCHEMA))

        norm_meta = self.metadata["normalization"]
        self.normalizer = SweepNormalizer(norm_meta["artifact"], mode=norm_meta["mode"])
        self.speed_conditioned = self.normalizer.speed_norm is not None

        self.tasks = TaskRegistry(self.metadata["task_registry"]["task_to_id"])
        if len(self.tasks.task_to_id) != self.config.num_tasks:
            raise ValueError("checkpoint task registry size does not match model.num_tasks")

        self.mot_variant: str = str(self.metadata.get("mot_variant", "base"))
        raw_extras = self.metadata.get("mot_extras")
        self.mot_extras = ImprovedMoTExtras.from_mapping(raw_extras) if self.mot_variant == "improved" else None
        inference_config = replace(
            self.config,
            vision=replace(self.config.vision, pretrained=False, weights_path=None),
        )
        self.policy = build_policy(
            inference_config,
            mot_variant=self.mot_variant,
            mot_extras=self.mot_extras,
            exterior_history=self.exterior_history,
        )
        self.policy.load_state_dict(payload["model"], strict=True)
        self.policy.to(self.device).eval().requires_grad_(False)

        self.precision = precision
        self.dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        self.num_steps = num_steps or self.config.flow.num_inference_steps
        self.seed = int(seed)
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self._warned_prompts: set[str] = set()

    def _resolve_task_id(self, prompt: str) -> int:
        if prompt in self.tasks.task_to_id:
            return self.tasks.task_to_id[prompt]
        if self.config.num_tasks == 1:
            return 0
        # Multi-task SWEEP-Bench tasks with randomized objects (e.g., GSO/YCB) can emit an
        # unseen object name in the same prompt template. Match the closest known prompt
        # instead of aborting evaluation.
        known = list(self.tasks.task_to_id)
        best = max(known, key=lambda cand: difflib.SequenceMatcher(None, prompt.lower(), cand.lower()).ratio())
        if prompt not in self._warned_prompts:
            self._warned_prompts.add(prompt)
            logging.warning(
                "Unseen eval prompt %r mapped to nearest training prompt %r (task_id=%d)",
                prompt,
                best,
                self.tasks.task_to_id[best],
            )
        return self.tasks.task_to_id[best]

    def _preprocess_frame(self, rgb: np.ndarray) -> np.ndarray:
        return preprocess_rgb_fast(
            np.ascontiguousarray(rgb),
            self.image_size,
            center_crop=self.random_crop_eval,
            crop_margin=self.crop_margin,
        )

    @torch.inference_mode()
    def infer(self, obs: dict[str, Any]) -> InferResponse:
        req = InferRequest.from_wire(
            obs,
            num_exterior=len(self.exterior_history) + 1,
            state_history_len=self.state_history_len,
            conditioned=self.speed_conditioned,
        )

        wrist_img = self._preprocess_frame(req.wrist)
        if self.config.n_vision_history == 1:
            ext_img = self._preprocess_frame(req.exterior)
            images = torch.from_numpy(np.stack([ext_img, wrist_img], axis=0)).unsqueeze(0).to(self.device)
            image_mask = torch.ones((1, 2), dtype=torch.bool, device=self.device)
        else:
            zeros_wrist = np.zeros_like(wrist_img)
            frames = []
            mask_rows = []
            for idx in range(self.config.n_vision_history - 1):
                frames.append(np.stack([self._preprocess_frame(req.exterior[idx]), zeros_wrist], axis=0))
                mask_rows.append([True, False])
            frames.append(np.stack([self._preprocess_frame(req.exterior[-1]), wrist_img], axis=0))
            mask_rows.append([True, True])
            images = torch.from_numpy(np.stack(frames, axis=0)).unsqueeze(0).to(self.device)
            image_mask = torch.tensor([mask_rows], dtype=torch.bool, device=self.device)

        cur_state_8 = np.concatenate([req.joint_position, req.gripper_position]).astype(np.float32)
        if self.config.n_history > 1:
            if req.state_history is not None:
                hist_8 = np.array(req.state_history, dtype=np.float32, copy=True)
                hist_8[-1] = cur_state_8
            else:
                hist_8 = np.repeat(cur_state_8[None, :], self.config.n_history, axis=0)
        else:
            hist_8 = cur_state_8[None, :]

        if self.speed_conditioned:
            assert req.belt_speed is not None
            speed_col = np.full((hist_8.shape[0], 1), req.belt_speed, dtype=np.float32)
            raw_hist = np.concatenate([hist_8, speed_col], axis=1)
        else:
            raw_hist = hist_8

        norm_hist = self.normalizer.normalize_state(torch.from_numpy(raw_hist)).to(self.device)
        norm_state = norm_hist[-1:].contiguous()
        state_history = norm_hist.unsqueeze(0) if self.config.n_history > 1 else None

        task_id = torch.tensor([self._resolve_task_id(req.prompt)], dtype=torch.long, device=self.device)
        batch = PolicyBatch(
            images=images,
            state=norm_state,
            task_id=task_id,
            image_mask=image_mask,
            state_history=state_history,
        )

        noise = torch.randn(
            (1, self.config.action_horizon, self.config.action_dim),
            generator=self.generator,
            device=self.device,
        )
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype is not None):
            pred = self.policy.sample_actions(batch, noise=noise, num_steps=self.num_steps)
        pred = pred[:, self.config.action_prefix :]
        actions = self.normalizer.unnormalize_action(pred.float())[0].cpu().numpy().astype(np.float32)
        if not np.isfinite(actions).all():
            raise ValueError("LiteVA policy returned non-finite actions")
        actions[:, 7] = np.clip(actions[:, 7], 0.0, 1.0)
        return {"actions": actions}

    def metadata_dict(self) -> ConnectMetadata:
        return {
            "model": "liteva",
            "exterior_history": list(self.exterior_history),
            "state_history_len": int(self.state_history_len),
            "bench_schema": self.bench_schema,
            "action_horizon": int(self.config.action_horizon - self.config.action_prefix),
            "action_space": "joint_position",
            "speed_conditioned": bool(self.speed_conditioned),
        }


async def _handler(policy: LiteVACheckpointPolicy, websocket: _server.ServerConnection) -> None:
    logging.info("Connection from %s opened", websocket.remote_address)
    packer = Packer()
    await websocket.send(packer.pack(policy.metadata_dict()))
    while True:
        try:
            obs = unpackb(await websocket.recv())
            await websocket.send(packer.pack(policy.infer(obs)))
        except websockets.ConnectionClosed:
            logging.info("Connection from %s closed", websocket.remote_address)
            break
        except Exception:
            await websocket.send(traceback.format_exc())
            await websocket.close(
                code=websockets.frames.CloseCode.INTERNAL_ERROR,
                reason="Internal server error. Traceback included in previous frame.",
            )
            raise


async def _serve(policy: LiteVACheckpointPolicy, host: str, port: int) -> None:
    async with _server.serve(
        functools.partial(_handler, policy),
        host,
        port,
        compression=None,
        max_size=None,
    ) as server:
        logging.info(
            "LiteVA server listening on ws://%s:%d | mot_variant=%s | step=%d | schema=%s | "
            "exterior_history=%s | state_history=%d | speed_conditioned=%s",
            host,
            port,
            policy.mot_variant,
            policy.global_step,
            policy.bench_schema,
            policy.exterior_history,
            policy.state_history_len,
            policy.speed_conditioned,
        )
        await server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a LiteVA checkpoint over SWEEP-Bench's WebSocket protocol.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint file or run directory.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default loopback-only 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", default="bf16", choices=("none", "bf16", "fp16"))
    parser.add_argument("--num-steps", type=int, default=None, help="Override Euler integration steps.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    policy = LiteVACheckpointPolicy(
        args.checkpoint,
        device=args.device,
        precision=args.precision,
        seed=args.seed,
        num_steps=args.num_steps,
    )
    asyncio.run(_serve(policy, args.host, args.port))


if __name__ == "__main__":
    main()
