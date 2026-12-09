"""Pinned native Wan with an explicit SO action transport extension.

The upstream transformer, masks, projections, and cache writes remain in use.
An immutable attention context carries actions through the existing ``freqs``
argument, including activation-checkpoint recomputation. The PRoPE dispatch
accepts our distinct ActionTransport type; real camera inputs still use PRoPE.
No action matrix is represented as an SE(3) pose or intrinsic matrix.
"""

from dataclasses import dataclass
from functools import wraps
from typing import ClassVar

import torch
from torch import Tensor

from .upstream import enable_minwm

enable_minwm()
from minwm.modeling.wan21.adapter import Wan21Adapter  # noqa: E402
from minwm.modeling.wan21.attention import WanSelfAttention  # noqa: E402
from minwm.modeling.wan21.blocks import CausalWanSelfAttention  # noqa: E402
from minwm.modeling.wan21.causal import CausalWan21Model  # noqa: E402
from minwm.modeling.wan21.model import Wan21Model  # noqa: E402


def rotate_frames(x: Tensor, actions: Tensor) -> Tensor:
    """Apply SO columns: x[B,H,F*P,D], actions[B,F,4,16,16]."""
    b, heads, tokens, dim = x.shape
    frames = actions.shape[1]
    if actions.shape != (b, frames, 4, 16, 16) or dim % 64 or tokens % frames:
        raise ValueError("Invalid native SO action/token shape")
    matrices = actions.repeat(1, 1, dim // 64, 1, 1)
    with torch.autocast(x.device.type, enabled=False):
        grouped = x.float().reshape(b, heads, frames, tokens // frames, dim // 16, 16)
        out = torch.einsum("bfkij,bhfpkj->bhfpki", matrices.float(), grouped)
    return out.reshape_as(x).to(x.dtype)


@dataclass(frozen=True)
class ActionTransport:
    actions: Tensor
    grid_sizes: Tensor
    teacher_forcing: bool = False
    execution_mode: ClassVar[str] = "original"

    def apply(self, x: Tensor, *, inverse=False) -> Tensor:
        if self.execution_mode == "compact" and x.shape[0] == 1:
            frames, height, width = self.grid_sizes[0].tolist()
            halves = 2 if self.teacher_forcing else 1
            if frames != self.actions.shape[1]:
                raise ValueError("Each latent must have exactly one endpoint action")
            valid = frames * height * width
            if x.shape[2] == halves * valid:
                actions = self.actions.transpose(-1, -2) if inverse else self.actions
                # All native 256x256 clips have a full, unpadded token grid.
                # Keep the exact rotation and each teacher-forcing half; avoid
                # empty padding slices and three copies through singleton cats.
                if halves == 1:
                    return rotate_frames(x, actions).contiguous()
                return torch.cat(
                    [rotate_frames(block, actions) for block in x.split(valid, dim=2)],
                    dim=2,
                )
        return self._apply_padded(x, inverse=inverse)

    def _apply_padded(self, x: Tensor, *, inverse=False) -> Tensor:
        halves = 2 if self.teacher_forcing else 1
        if x.shape[2] % halves:
            raise ValueError("Invalid teacher-forcing token layout")
        half_len = x.shape[2] // halves
        rows = []
        for i, (frames, height, width) in enumerate(self.grid_sizes.tolist()):
            if frames != self.actions.shape[1]:
                raise ValueError("Each latent must have exactly one endpoint action")
            valid = frames * height * width
            if valid > half_len:
                raise ValueError("Action grid exceeds the token sequence")
            actions = self.actions[i : i + 1]
            if inverse:
                actions = actions.transpose(-1, -2)
            parts = []
            for half in range(halves):
                block = x[i : i + 1, :, half * half_len : (half + 1) * half_len]
                parts.append(
                    torch.cat(
                        [
                            rotate_frames(block[:, :, :valid], actions),
                            block[:, :, valid:],
                        ],
                        2,
                    )
                )
            rows.append(torch.cat(parts, 2))
        return torch.cat(rows, 0)


@dataclass(frozen=True)
class ActionInput:
    # Keep frozen SO coefficients in FP32 across FSDP mixed-precision input casts.
    values: Tensor


@dataclass(frozen=True)
class ActionAttentionContext:
    spatial_freqs: Tensor
    actions: Tensor

    @property
    def device(self):
        return self.spatial_freqs.device

    def to(self, device):
        return ActionAttentionContext(self.spatial_freqs.to(device), self.actions.to(device))


def _install_transport_dispatch():
    from minwm.modeling.common import prope

    if getattr(prope.prope_qkv, "_native_action_dispatch", False):
        return
    original = prope.prope_qkv

    @wraps(original)
    def dispatch(q, k, v, *, viewmats, Ks=None, **kwargs):
        if not isinstance(viewmats, ActionTransport):
            return original(q, k, v, viewmats=viewmats, Ks=Ks, **kwargs)
        if Ks is not None or kwargs:
            raise ValueError("SO transport does not accept camera intrinsics")
        return (
            viewmats.apply(q),
            viewmats.apply(k),
            viewmats.apply(v),
            lambda output: viewmats.apply(output, inverse=True),
        )

    dispatch._native_action_dispatch = True
    prope.prope_qkv = dispatch


class ActionSelfAttention(WanSelfAttention):
    def forward(self, x, seq_lens, grid_sizes, freqs, viewmats=None, Ks=None):
        if not isinstance(freqs, ActionAttentionContext):
            raise ValueError("Native LTA requires explicit actions")
        transport = ActionTransport(freqs.actions, grid_sizes)
        return super().forward(
            x, seq_lens, grid_sizes, freqs.spatial_freqs, transport, None
        )


class CausalActionSelfAttention(CausalWanSelfAttention):
    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        viewmats=None,
        Ks=None,
        prope_kv_cache=None,
    ):
        if not isinstance(freqs, ActionAttentionContext):
            raise ValueError("Native LTA requires explicit actions")
        if kv_cache is not None and prope_kv_cache is None:
            raise ValueError("AR requires a physical action KV cache")
        transport = ActionTransport(freqs.actions, grid_sizes, teacher_forcing=kv_cache is None)
        return super().forward(
            x,
            seq_lens,
            grid_sizes,
            freqs.spatial_freqs,
            block_mask,
            kv_cache,
            current_start,
            cache_start,
            transport,
            None,
            prope_kv_cache,
        )


class _ActionModelMixin:
    def forward(self, *args, actions=None, **kwargs):
        from minwm.distributed.parallel_dims import get_parallel_state

        if get_parallel_state().sp_enabled:
            raise ValueError("Native LTA currently requires sp_size=1")
        if isinstance(actions, ActionInput):
            actions = actions.values
        if actions is None or actions.ndim != 5 or actions.shape[-3:] != (4, 16, 16):
            raise ValueError("Expected actions[B,F,4,16,16]")
        if kwargs.get("viewmats") is not None or kwargs.get("Ks") is not None:
            raise ValueError("Use actions, not PRoPE camera inputs, in this mode")
        frequencies = self.freqs.to(actions.device)
        self.freqs = ActionAttentionContext(frequencies, actions.float())
        try:
            return super().forward(*args, **kwargs)
        finally:
            self.freqs = frequencies


class ActionWan21Model(_ActionModelMixin, Wan21Model):
    pass


class CausalActionWan21Model(_ActionModelMixin, CausalWan21Model):
    pass


def adapt_native_model(model, *, framewise_timestep=False, temporal_rope=False):
    """Extend an already-loaded native model without changing parameter names."""
    _install_transport_dispatch()
    if not model.use_prope:
        raise ValueError("Construct native camera projections with use_prope=True")
    causal = isinstance(model, CausalWan21Model)
    model.__class__ = CausalActionWan21Model if causal else ActionWan21Model
    for block in model.blocks:
        block.self_attn.__class__ = (
            CausalActionSelfAttention if causal else ActionSelfAttention
        )
    # Keep the original T/H/W table when enabled. Otherwise the temporal columns
    # become identity rotations; cache positions still advance under either policy.
    model.temporal_rope = temporal_rope
    if not temporal_rope:
        columns = model.freqs.shape[1]
        model.freqs[:, : columns - 2 * (columns // 3)] = 1
    if framewise_timestep:
        if causal:
            raise ValueError("Explicit prefix conditioning is a bidirectional SFT mode")
        from .native_conditioned_model import enable_framewise_conditioning

        enable_framewise_conditioning(model)
    from .native_performance import configure_compile

    return configure_compile(model)


class NativeActionModel:
    @classmethod
    def from_pretrained(
        cls,
        path,
        *,
        causal=False,
        framewise_timestep=False,
        temporal_rope=False,
        **kwargs,
    ):
        base = CausalWan21Model if causal else Wan21Model
        model, info = base.from_pretrained(path, output_loading_info=True, **kwargs)
        missing = info.get("missing_keys", [])
        if any(".self_attn.prope_o." not in key for key in missing) or any(
            info.get(key)
            for key in ("unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise RuntimeError(f"Unexpected native pretrained mismatch: {info}")
        return adapt_native_model(model, framewise_timestep=framewise_timestep, temporal_rope=temporal_rope)


class NativeActionAdapter(Wan21Adapter):
    def __init__(
        self,
        empty_prompt,
        *,
        causal=False,
        dtype="bfloat16",
        framewise_timestep=False,
        rebase_mode=None,
        ar_first_block_context=False,
        **kwargs,
    ):
        super().__init__(causal=causal, dtype=dtype, **kwargs)
        # Rotation runs store fixed_kv: cached K/V stay in the coordinates they
        # were written in.
        if rebase_mode not in (None, "fixed_kv"):
            raise ValueError(f"Unknown action cache mode {rebase_mode!r}; AR stages use fixed_kv")
        if ar_first_block_context and not causal:
            raise ValueError("Observed first-block conditioning requires causal AR")
        artifact = torch.load(empty_prompt, map_location="cpu", weights_only=True)
        if artifact.get("prompt") != "" or artifact["embedding"].ndim != 2:
            raise ValueError("Expected the cached, encoded empty T5 prompt")
        self.empty_embedding = artifact["embedding"]
        self.rebase_mode = rebase_mode
        self.ar_first_block_context = ar_first_block_context
        self.framewise_timestep = framewise_timestep

    def conditioning(self, batch, batch_size, device):
        if self.ar_first_block_context:
            prefix = batch.get("initial_latent")
            if prefix is None or prefix.shape[:2] != (batch_size, 4):
                raise ValueError("This AR model requires four observed prefix latents")
        action = batch.get("action")
        if action is None:
            raise ValueError("Missing frozen endpoint actions")
        context = self.empty_embedding.to(device=device, dtype=self.dtype)
        return {
            "context": [context] * batch_size,
            "action": action.to(device=device, dtype=torch.float32),
        }

    def null_conditioning(self, batch, batch_size, device):
        return self.conditioning(batch, batch_size, device)

    def denoise(
        self,
        model,
        *,
        noisy,
        timestep,
        context,
        action,
        clean=None,
        aug_t=None,
        viewmats=None,
        Ks=None,
    ):
        b, frames, _, height, width = noisy.shape
        seq_len = (
            frames * (height // model.patch_size[1]) * (width // model.patch_size[2])
        )
        # Causal models and framewise (SFT, DMD score) models take one timestep
        # per latent frame; the fixed prefix receives zero.
        if not (self.causal or self.framewise_timestep):
            raise ValueError("Bidirectional denoising requires framewise timesteps")
        t = timestep.float()
        p_dtype = next(model.parameters()).dtype
        args = dict(
            x=list(noisy.to(p_dtype).permute(0, 2, 1, 3, 4)),
            t=t,
            context=[c.to(p_dtype) for c in context],
            seq_len=seq_len,
            actions=ActionInput(action.float()),
        )
        if clean is not None:
            args["clean_x"] = list(clean.to(p_dtype).permute(0, 2, 1, 3, 4))
        if aug_t is not None:
            args["aug_t"] = aug_t
        return model(**args).permute(0, 2, 1, 3, 4)

    def rollout_init_cache(self, model, **kwargs):
        # The generic loop infers PRoPE presence from viewmats. This mode carries
        # explicit actions instead, so override that camera-specific heuristic.
        if kwargs["cond"].get("action") is None:
            raise ValueError("Action KV caching requires endpoint actions")
        kwargs["use_prope_cache"] = True
        return super().rollout_init_cache(model, **kwargs)

    def _local_actions(self, cache, cond, meta, action):
        # Actions already include local-chain composition into the cache's fixed
        # coordinate frame. Never normalize queries to a moving anchor.
        if action is None:
            action = cond["action"][:, meta["f_start"] : meta["f_end"]]
        return action.to(device=cache["kv_cache"][0]["k"].device, dtype=torch.float32)

    def rollout_forward(
        self,
        model,
        *,
        noisy_block,
        timestep,
        cache,
        cond,
        meta,
        viewmats=None,
        Ks=None,
        action=None,
    ):
        local = self._local_actions(cache, cond, meta, action)
        p_dtype = next(model.parameters()).dtype
        output = model(
            x=list(noisy_block.to(p_dtype).permute(0, 2, 1, 3, 4)),
            t=timestep.float(),
            context=[c.to(p_dtype) for c in cond["context"]],
            seq_len=meta["seq_len"],
            kv_cache=cache["kv_cache"],
            crossattn_cache=cache["crossattn_cache"],
            current_start=meta["current_start"],
            cache_start=meta.get("cache_start", meta["current_start"]),
            actions=ActionInput(local),
            prope_kv_cache=cache["prope_kv_cache"],
        )
        return output.permute(0, 2, 1, 3, 4)

    def rollout_refresh_cache(
        self,
        model,
        *,
        clean_block,
        cache,
        cond,
        meta,
        viewmats=None,
        Ks=None,
        action=None,
    ):
        # Native self-forcing deliberately detaches history (truncated BPTT).
        with torch.no_grad():
            self.rollout_forward(
                model,
                noisy_block=clean_block.detach(),
                timestep=clean_block.new_zeros(clean_block.shape[:2]),
                cache=cache,
                cond=cond,
                meta=dict(meta, cache_refresh=True),
                action=action,
            )
