"""Improved Prefix-MoT fusion backbone for dynamic manipulation (SWEEP-Bench).

Upgrades over vanilla LiteVA ``PrefixMoT`` at matched parameter count (~+0.4%):
1. RMSNorm (FP32 variance reduction) instead of LayerNorm.
2. Per-head QK-Norm before SDPA to prevent attention logit spikes under BF16.
3. Parameter-matched SwiGLU FFN (packed gate/up projection) instead of GELU MLP.
4. Time-Aligned Partial RoPE: keeps half of each attention head unrotated for pure
   visual/spatial matching while rotating the other half by physical timestep
   (negative offsets for visual history, 0 for current obs/state, 1..H for actions).
5. State-Fused adaLN-Zero: projects pooled state context into the action time
   modulation vector with zero initialization so every action layer receives
   direct kinematic conditioning alongside flow time ``t``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from va_model.config import MoTConfig
from va_model.models.fusion.mot import (
    MoTContextCache,
    MoTLayerCache,
    MoTStateCache,
    _validate_padding_mask,
    _validate_tokens,
)


@dataclass(frozen=True)
class ImprovedMoTExtras:
    """Feature flags for ImprovedPrefixMoT so every upgrade can be ablated cleanly."""

    use_rmsnorm: bool = True
    use_qk_norm: bool = True
    use_swiglu: bool = True
    use_time_rope: bool = True
    rope_base: float = 100.0
    fuse_state_in_adaln: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "ImprovedMoTExtras":
        if not payload:
            return cls()
        return cls(
            use_rmsnorm=bool(payload.get("use_rmsnorm", True)),
            use_qk_norm=bool(payload.get("use_qk_norm", True)),
            use_swiglu=bool(payload.get("use_swiglu", True)),
            use_time_rope=bool(payload.get("use_time_rope", True)),
            rope_base=float(payload.get("rope_base", 100.0)),
            fuse_state_in_adaln=bool(payload.get("fuse_state_in_adaln", True)),
        )


@dataclass(frozen=True)
class ImprovedMoTStateCache(MoTStateCache):
    """State K/V cache plus optional pooled state summary for adaLN-Zero conditioning."""

    summary: Tensor | None = None


class _RMSNorm(nn.Module):
    """Root-mean-square normalization with FP32 variance reduction."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _make_norm(dim: int, use_rmsnorm: bool) -> nn.Module:
    return _RMSNorm(dim) if use_rmsnorm else nn.LayerNorm(dim)


class _SwiGLU(nn.Module):
    """Parameter-matched SwiGLU FFN with packed gate/up projection."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        # 3 * d * hidden == 2 * d * dim_feedforward => hidden = (2/3) * dim_feedforward
        raw_hidden = max(32, int(round(dim_feedforward * 2.0 / 3.0)))
        hidden = ((raw_hidden + 31) // 32) * 32
        self.gate_up = nn.Linear(d_model, 2 * hidden)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(self.dropout(F.silu(gate) * up))


def _rope_cos_sin(
    positions: Tensor,
    head_dim: int,
    rope_base: float,
    device: torch.device,
) -> tuple[Tensor, Tensor] | None:
    """Precompute `(cos, sin)` `[1, 1, L, rot_dim // 2]` once per MoT stage."""

    rot_dim = (head_dim // 2) & ~1
    if rot_dim < 2:
        return None
    inv_freq = 1.0 / (
        rope_base ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / float(rot_dim))
    )
    angles = positions.to(device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]


def _apply_partial_rope(x: Tensor, rope_cs: tuple[Tensor, Tensor] | None) -> Tensor:
    """Apply precomputed 1D rotary embeddings to the second half of `head_dim` on `[B, H, L, Dh]`."""

    if rope_cs is None:
        return x
    cos, sin = rope_cs
    half = cos.shape[-1]
    rot_dim = 2 * half
    keep_dim = x.shape[-1] - rot_dim
    x_pass, x_rot = x[..., :keep_dim], x[..., keep_dim:]
    x_rot_f = x_rot.float()
    x1, x2 = x_rot_f[..., :half], x_rot_f[..., half:]
    rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)
    return torch.cat((x_pass, rotated), dim=-1)


class _ImprovedExpertKV(nn.Module):
    """Per-expert normalized K/V with optional QK-Norm and Time-Aligned Partial RoPE."""

    def __init__(
        self,
        d_model: int,
        config: MoTConfig,
        extras: ImprovedMoTExtras,
        *,
        project_query: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = config.num_heads
        self.head_dim = d_model // config.num_heads
        self.extras = extras
        self.attention_norm = _make_norm(d_model, extras.use_rmsnorm)
        if project_query:
            self.qkv = nn.Linear(d_model, 3 * d_model)
        else:
            self.kv = nn.Linear(d_model, 2 * d_model)
        self.q_norm = _RMSNorm(self.head_dim) if (project_query and extras.use_qk_norm) else None
        self.k_norm = _RMSNorm(self.head_dim) if extras.use_qk_norm else None

    def _split_heads(self, tokens: Tensor) -> Tensor:
        batch_size, length, _ = tokens.shape
        return tokens.reshape(batch_size, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _post_k(self, key: Tensor, rope_cs: tuple[Tensor, Tensor] | None) -> Tensor:
        if self.k_norm is not None:
            key = self.k_norm(key)
        if self.extras.use_time_rope and rope_cs is not None:
            key = _apply_partial_rope(key, rope_cs)
        return key

    def project_kv(
        self,
        tokens: Tensor,
        *,
        normalized: bool = False,
        rope_cs: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        normalized_tokens = tokens if normalized else self.attention_norm(tokens)
        key, value = self.kv(normalized_tokens).chunk(2, dim=-1)
        return self._post_k(self._split_heads(key), rope_cs), self._split_heads(value)


class _ImprovedExpertLayer(_ImprovedExpertKV):
    """Upgraded MoT expert layer with RMSNorm, QK-Norm, SwiGLU, Partial Time RoPE, and adaLN-Zero."""

    def __init__(
        self,
        d_model: int,
        config: MoTConfig,
        extras: ImprovedMoTExtras,
        *,
        modulate_action: bool = False,
    ) -> None:
        super().__init__(d_model, config, extras, project_query=True)
        self.output = nn.Linear(d_model, d_model)
        self.ffn_norm = _make_norm(d_model, extras.use_rmsnorm)
        if extras.use_swiglu:
            self.ffn: nn.Module = _SwiGLU(d_model, config.dim_feedforward, config.dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, config.dim_feedforward),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.dim_feedforward, d_model),
            )
        self.dropout = nn.Dropout(config.dropout)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model)) if modulate_action else None
        if self.modulation is not None:
            nn.init.zeros_(self.modulation[-1].weight)
            nn.init.zeros_(self.modulation[-1].bias)

    def project_qkv(
        self,
        tokens: Tensor,
        *,
        normalized: bool = False,
        rope_cs: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        normalized_tokens = tokens if normalized else self.attention_norm(tokens)
        query, key, value = self.qkv(normalized_tokens).chunk(3, dim=-1)
        q = self._split_heads(query)
        k = self._split_heads(key)
        v = self._split_heads(value)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if self.extras.use_time_rope and rope_cs is not None:
            q = _apply_partial_rope(q, rope_cs)
            k = _apply_partial_rope(k, rope_cs)
        return q, k, v

    def project_kv(
        self,
        tokens: Tensor,
        *,
        normalized: bool = False,
        rope_cs: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        normalized_tokens = tokens if normalized else self.attention_norm(tokens)
        key, value = F.linear(
            normalized_tokens, self.qkv.weight[self.d_model :], self.qkv.bias[self.d_model :]
        ).chunk(2, dim=-1)
        return self._post_k(self._split_heads(key), rope_cs), self._split_heads(value)

    def forward(
        self,
        tokens: Tensor,
        attention_mask: Tensor,
        query_padding_mask: Tensor,
        prefix_keys: tuple[Tensor, ...] = (),
        prefix_values: tuple[Tensor, ...] = (),
        time_condition: Tensor | None = None,
        rope_cs: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        attention_input = self.attention_norm(tokens)
        modulation = None
        if time_condition is not None:
            assert self.modulation is not None
            modulation = self.modulation(time_condition).unsqueeze(1).chunk(6, dim=-1)
            scale_attn, shift_attn = modulation[:2]
            attention_input = (1 + scale_attn) * attention_input + shift_attn
        queries, own_keys, own_values = self.project_qkv(attention_input, normalized=True, rope_cs=rope_cs)
        keys, values = own_keys, own_values
        if prefix_keys:
            keys = torch.cat((*prefix_keys, own_keys), dim=2)
            values = torch.cat((*prefix_values, own_values), dim=2)
        updated = self.update(tokens, queries, keys, values, attention_mask, query_padding_mask, modulation)
        return updated, own_keys, own_values

    def update(
        self,
        tokens: Tensor,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        attention_mask: Tensor,
        query_padding_mask: Tensor,
        modulation: tuple[Tensor, ...] | None = None,
    ) -> Tensor:
        attended = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=attention_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(tokens.shape)
        attention_residual = self.dropout(self.output(attended))
        if modulation is None:
            tokens = tokens + attention_residual
            tokens = tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))
        else:
            _, _, gate_attn, shift_ffn, scale_ffn, gate_ffn = modulation
            tokens = tokens + gate_attn * attention_residual
            ffn_input = (1 + scale_ffn) * self.ffn_norm(tokens) + shift_ffn
            tokens = tokens + gate_ffn * self.dropout(self.ffn(ffn_input))
        return tokens.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)


class ImprovedPrefixMoT(nn.Module):
    """Drop-in upgraded Prefix-MoT backbone compatible with LiteVA's FlowMatchingActionExpert."""

    def __init__(
        self,
        d_model: int,
        config: MoTConfig,
        extras: ImprovedMoTExtras | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.head_dim = self.d_model // config.num_heads
        self.state_mode = config.state_mode
        self.time_conditioning = config.time_conditioning
        self.extras = extras or ImprovedMoTExtras()

        if self.time_conditioning not in {"additive", "adaln_zero"}:
            raise ValueError("unsupported mot.time_conditioning")
        if self.time_conditioning == "adaln_zero" and self.state_mode == "action":
            raise ValueError("adaln_zero requires bridge or action_shared state mode")

        if self.state_mode == "bridge":
            self.context_layers = nn.ModuleList(
                [_ImprovedExpertLayer(d_model, config, self.extras) for _ in range(config.num_layers)]
            )
        else:
            self.context_layers = nn.ModuleList(
                [_ImprovedExpertLayer(d_model, config, self.extras) for _ in range(config.num_layers - 1)]
                + [_ImprovedExpertKV(d_model, config, self.extras)]
            )
        self.action_layers = nn.ModuleList(
            [
                _ImprovedExpertLayer(
                    d_model,
                    config,
                    self.extras,
                    modulate_action=self.time_conditioning == "adaln_zero",
                )
                for _ in range(config.num_layers)
            ]
        )
        self.action_output_norm = _make_norm(d_model, self.extras.use_rmsnorm)

        if self.extras.fuse_state_in_adaln and self.time_conditioning == "adaln_zero":
            self.state_adaln_proj = nn.Sequential(
                _make_norm(d_model, self.extras.use_rmsnorm),
                nn.Linear(d_model, d_model),
            )
            nn.init.zeros_(self.state_adaln_proj[-1].weight)
            nn.init.zeros_(self.state_adaln_proj[-1].bias)
        else:
            self.state_adaln_proj = None

    def encode_context(
        self,
        tokens: Tensor,
        padding_mask: Tensor | None = None,
        positions: Tensor | None = None,
    ) -> MoTContextCache:
        """Encode `[B, Lc, D]` prefix tokens and cache each layer's projected K/V."""

        _validate_tokens(tokens, self.d_model, "context tokens")
        padding_mask = _validate_padding_mask(padding_mask, tokens, "context padding_mask")
        if padding_mask.all(dim=1).any():
            raise ValueError("each sample must contain at least one valid context token")
        if positions is None and self.extras.use_time_rope:
            positions = torch.zeros(tokens.shape[1], device=tokens.device, dtype=torch.float32)
        rope_cs = (
            _rope_cos_sin(positions, self.head_dim, self.extras.rope_base, tokens.device)
            if (self.extras.use_time_rope and positions is not None)
            else None
        )

        hidden = tokens.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        caches = []
        attention_mask = ~padding_mask[:, None, None, :]
        for index, layer in enumerate(self.context_layers):
            if isinstance(layer, _ImprovedExpertLayer) and index < len(self.context_layers) - 1:
                hidden, keys, values = layer(hidden, attention_mask, padding_mask, rope_cs=rope_cs)
            else:
                keys, values = layer.project_kv(hidden, rope_cs=rope_cs)
            caches.append(MoTLayerCache(keys=keys, values=values))
        return MoTContextCache(layers=tuple(caches), padding_mask=padding_mask)

    def encode_state(
        self,
        tokens: Tensor,
        context: MoTContextCache,
        positions: Tensor | None = None,
    ) -> ImprovedMoTStateCache:
        """Encode state with context-to-state attention, caching K/V and pooled state summary."""

        if self.state_mode not in {"bridge", "action_shared"}:
            raise ValueError("encode_state requires mot.state_mode='bridge' or 'action_shared'")
        _validate_tokens(tokens, self.d_model, "state tokens")
        state_layers = self.context_layers if self.state_mode == "bridge" else self.action_layers
        if len(context.layers) != len(state_layers):
            raise ValueError("context cache has an incompatible number of layers")
        if positions is None and self.extras.use_time_rope:
            positions = torch.zeros(tokens.shape[1], device=tokens.device, dtype=torch.float32)
        rope_cs = (
            _rope_cos_sin(positions, self.head_dim, self.extras.rope_base, tokens.device)
            if (self.extras.use_time_rope and positions is not None)
            else None
        )

        state_padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        key_padding = torch.cat((context.padding_mask, state_padding), dim=1)
        attention_mask = ~key_padding[:, None, None, :]
        hidden = tokens
        caches = []
        for index, (layer, cached) in enumerate(zip(state_layers, context.layers, strict=True)):
            if not isinstance(layer, _ImprovedExpertLayer):
                raise ValueError("state encoding requires full transformer layers")
            if index < len(state_layers) - 1:
                hidden, state_keys, state_values = layer(
                    hidden,
                    attention_mask,
                    state_padding,
                    (cached.keys,),
                    (cached.values,),
                    rope_cs=rope_cs,
                )
            else:
                state_keys, state_values = layer.project_kv(hidden, rope_cs=rope_cs)
            caches.append(MoTLayerCache(keys=state_keys, values=state_values))
        summary = hidden.mean(dim=1) if self.state_adaln_proj is not None else None
        return ImprovedMoTStateCache(layers=tuple(caches), padding_mask=state_padding, summary=summary)

    def decode_action(
        self,
        tokens: Tensor,
        context: MoTContextCache,
        padding_mask: Tensor | None = None,
        state: MoTStateCache | None = None,
        time_condition: Tensor | None = None,
        positions: Tensor | None = None,
    ) -> Tensor:
        """Decode noisy actions conditioned on cached context, cached state, and fused time+state adaLN-Zero."""

        _validate_tokens(tokens, self.d_model, "action tokens")
        if self.time_conditioning == "adaln_zero":
            if time_condition is None or time_condition.shape != (tokens.shape[0], self.d_model):
                raise ValueError(f"time_condition must have shape {(tokens.shape[0], self.d_model)}")
            if time_condition.device != tokens.device:
                raise ValueError("time_condition and action tokens must be on the same device")
            if not time_condition.is_floating_point() or not torch.isfinite(time_condition).all():
                raise ValueError("time_condition must contain finite floating-point values")
        elif time_condition is not None:
            raise ValueError("time_condition is only supported with adaln_zero")

        padding_mask = _validate_padding_mask(padding_mask, tokens, "action padding_mask")
        if tokens.shape[0] != context.padding_mask.shape[0]:
            raise ValueError("action and context batch sizes must match")
        if len(context.layers) != len(self.action_layers):
            raise ValueError("context cache has an incompatible number of layers")

        effective_time_cond = time_condition
        if state is not None:
            if self.state_mode not in {"bridge", "action_shared"}:
                raise ValueError("state cache requires bridge or action_shared state mode")
            if len(state.layers) != len(self.action_layers):
                raise ValueError("state cache has an incompatible number of layers")
            if state.padding_mask.shape[0] != tokens.shape[0]:
                raise ValueError("state cache and action tokens must have matching batch sizes")
            if state.padding_mask.device != tokens.device:
                raise ValueError("state cache and action tokens must be on the same device")
            if (
                self.state_adaln_proj is not None
                and effective_time_cond is not None
                and isinstance(state, ImprovedMoTStateCache)
                and state.summary is not None
            ):
                effective_time_cond = effective_time_cond + self.state_adaln_proj(state.summary)

        if positions is None and self.extras.use_time_rope:
            # Future action chunk steps sit at physical offsets +1, +2, ..., +H relative to current obs (t=0).
            positions = torch.arange(1, tokens.shape[1] + 1, device=tokens.device, dtype=torch.float32)
        rope_cs = (
            _rope_cos_sin(positions, self.head_dim, self.extras.rope_base, tokens.device)
            if (self.extras.use_time_rope and positions is not None)
            else None
        )

        hidden = tokens.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        if state is None:
            joint_padding_mask = torch.cat((context.padding_mask, padding_mask), dim=1)
        else:
            joint_padding_mask = torch.cat((context.padding_mask, state.padding_mask, padding_mask), dim=1)
        attention_mask = ~joint_padding_mask[:, None, None, :]
        for index, (layer, cached) in enumerate(zip(self.action_layers, context.layers, strict=True)):
            keys, values = (cached.keys,), (cached.values,)
            if state is not None:
                state_layer = state.layers[index]
                keys += (state_layer.keys,)
                values += (state_layer.values,)
            hidden, _, _ = layer(
                hidden,
                attention_mask,
                padding_mask,
                keys,
                values,
                effective_time_cond,
                rope_cs=rope_cs,
            )
        return self.action_output_norm(hidden).masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def compile_layers(self) -> None:
        """Compile complete expert layers without changing state-dict parameter names."""

        for layer in (*self.context_layers, *self.action_layers):
            if isinstance(layer, _ImprovedExpertLayer):
                layer.compile(fullgraph=True, dynamic=False)
