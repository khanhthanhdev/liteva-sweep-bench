"""Policy builder supporting both base LiteVA Prefix-MoT and ImprovedPrefixMoT."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from va_model.config import PolicyConfig
from va_model.models.fusion.mot import MoTContextCache
from va_model.models.policy import VisionActionPolicy

from .improved_mot import ImprovedMoTExtras, ImprovedPrefixMoT


class ImprovedVisionActionPolicy(VisionActionPolicy):
    """LiteVA VisionActionPolicy backed by ``ImprovedPrefixMoT`` with physical timestep RoPE."""

    def __init__(
        self,
        config: PolicyConfig,
        *,
        mot_extras: ImprovedMoTExtras | None = None,
        exterior_history: Sequence[int] = (),
    ) -> None:
        super().__init__(config)
        self.mot_extras = mot_extras or ImprovedMoTExtras()
        if config.n_vision_history > 1:
            if exterior_history:
                if len(exterior_history) != config.n_vision_history - 1:
                    raise ValueError(
                        f"exterior_history length ({len(exterior_history)}) must equal "
                        f"n_vision_history - 1 ({config.n_vision_history - 1})"
                    )
                self.vision_time_offsets = tuple(int(o) for o in exterior_history) + (0,)
            else:
                self.vision_time_offsets = tuple(range(-(config.n_vision_history - 1), 1))
        else:
            self.vision_time_offsets = (0,)

        # Swap the fusion backbone cleanly while keeping VisionExpert, Conditioners,
        # SourcePrior, and FlowMatchingActionExpert untouched for a fair comparison.
        self.action_expert.backbone = ImprovedPrefixMoT(config.d_model, config.mot, self.mot_extras)

    def encode_context(
        self,
        images: Tensor,
        task_id: Tensor,
        image_mask: Tensor | None = None,
    ) -> MoTContextCache:
        """Encode visual history + task tokens with exact physical timestep coordinates for RoPE."""

        if images.ndim == 5:
            images = images.unsqueeze(1)
        batch_size, history, views, channels, height, width = images.shape
        if history != self.config.n_vision_history:
            raise ValueError(f"expected {self.config.n_vision_history} image frames, got {history}")
        if image_mask is None:
            image_mask = torch.ones((batch_size, history, views), dtype=torch.bool, device=images.device)
        elif history == 1 and image_mask.shape == (batch_size, views):
            image_mask = image_mask[:, None]
        elif image_mask.shape != (batch_size, history, views):
            raise ValueError(f"image_mask must have shape {(batch_size, history, views)}")

        features = self.vision_expert(
            images.reshape(batch_size * history, views, channels, height, width),
            image_mask.reshape(batch_size * history, views),
        )
        tokens_per_frame = features.tokens.shape[1]
        visual_tokens = features.tokens.reshape(batch_size, history, tokens_per_frame, self.config.d_model)
        if self.vision_history_position is not None:
            visual_tokens = visual_tokens + self.vision_history_position[:, :history]
        visual_tokens = visual_tokens.reshape(batch_size, history * tokens_per_frame, self.config.d_model)
        visual_padding = features.padding_mask.reshape(batch_size, history * tokens_per_frame)

        if task_id.shape != (batch_size,):
            raise ValueError("task_id and image batch sizes must match")
        if self.config.context_use_task_id:
            assert self.task_conditioner is not None
            task_tokens = self.task_conditioner(task_id.to(device=images.device))
        else:
            task_tokens = visual_tokens.new_empty((batch_size, 0, self.config.d_model))

        tokens = torch.cat((visual_tokens, task_tokens), dim=1)
        task_padding = torch.zeros(
            (batch_size, task_tokens.shape[1]), dtype=torch.bool, device=images.device
        )
        padding_mask = torch.cat((visual_padding, task_padding), dim=1)

        # Physical timestep for every token: historical frames at their negative offsets,
        # current frame and task token at t = 0.
        frame_positions = torch.tensor(self.vision_time_offsets, device=images.device, dtype=torch.float32)
        visual_positions = frame_positions.repeat_interleave(tokens_per_frame)
        task_positions = torch.zeros(task_tokens.shape[1], device=images.device, dtype=torch.float32)
        positions = torch.cat((visual_positions, task_positions), dim=0)

        assert isinstance(self.fusion, ImprovedPrefixMoT)
        return self.fusion.encode_context(tokens, padding_mask, positions=positions)


def build_policy(
    config: PolicyConfig,
    *,
    mot_variant: str = "base",
    mot_extras: ImprovedMoTExtras | None = None,
    exterior_history: Sequence[int] = (),
) -> VisionActionPolicy:
    """Construct either base LiteVA (``mot_variant='base'``) or improved Prefix-MoT (``'improved'``)."""

    if mot_variant == "base":
        return VisionActionPolicy(config)
    if mot_variant == "improved":
        return ImprovedVisionActionPolicy(
            config,
            mot_extras=mot_extras,
            exterior_history=exterior_history,
        )
    raise ValueError(f"unsupported mot_variant: {mot_variant!r} (expected 'base' or 'improved')")
