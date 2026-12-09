"""Execution-only optimizations; parameter names and native recipes stay intact."""

import os
import importlib
from contextlib import contextmanager

import torch


@contextmanager
def reuse_identical_teacher(adapter, teacher, *, enabled=None):
    """Reuse a consecutive identical frozen-teacher call, only in this scope.

    Native conditional and null prompts are both empty. Keep the original CFG
    arithmetic; only reuse the duplicate denoiser result. Compare all inputs,
    including tensor versions, and never reuse a gradient-bearing forward.
    """
    if enabled is None:
        enabled = os.environ.get("NATIVE_REUSE_EMPTY_TEACHER", "0") == "1"
    if not enabled:
        yield
        return
    from torch.utils._pytree import tree_flatten

    original = adapter.denoise
    cached = None

    def denoise(model, **kwargs):
        nonlocal cached
        eligible = (
            model is teacher and not model.training and not torch.is_grad_enabled()
        )
        if not eligible:
            return original(model, **kwargs)
        leaves, spec = tree_flatten(kwargs)
        if cached is not None:
            old_leaves, old_spec, versions, output = cached
            cached = None
            same = spec == old_spec and all(t._version == v for t, v in versions)
            if same:
                for old, new in zip(old_leaves, leaves):
                    if isinstance(old, torch.Tensor):
                        same = (
                            isinstance(new, torch.Tensor)
                            and old.dtype == new.dtype
                            and old.device == new.device
                            and (old is new or torch.equal(old, new))
                        )
                    else:
                        same = old == new
                    if not same:
                        break
            if same:
                adapter._native_teacher_cache_hits = (
                    getattr(adapter, "_native_teacher_cache_hits", 0) + 1
                )
                return output
        output = original(model, **kwargs)
        versions = [(t, t._version) for t in leaves if isinstance(t, torch.Tensor)]
        cached = leaves, spec, versions, output
        return output

    adapter.denoise = denoise
    try:
        yield
    finally:
        adapter.denoise = original
        cached = None


def configure_fsdp_runtime(model, *, stage):
    """Spend training memory on gathered parameters; keep checkpoint layout intact."""
    mode = os.environ.get("NATIVE_FSDP_MODE", "full_shard")
    if mode not in ("full_shard", "retain_update"):
        raise ValueError(f"Unknown native FSDP mode: {mode}")
    if mode != "full_shard":
        if stage not in ("sft", "ar", "cd", "dmd"):
            raise ValueError(f"Unknown native training stage: {stage}")
        if not hasattr(model, "set_reshard_after_forward"):
            raise ValueError("FSDP retention requires a sharded model")
        model.set_reshard_after_forward(False)
    model._native_fsdp_mode = mode
    print(f"[performance] fsdp_mode={mode}", flush=True)


def set_accumulation_boundary(model, *, last):
    if getattr(model, "_native_fsdp_mode", "full_shard") == "retain_update":
        # FSDP uses its existing FP32 reduce dtype for local accumulated grads.
        # The last backward restores sharded parameters and gradients before
        # clipping, the optimizer update, previews, EMA or checkpoint export.
        model.set_requires_gradient_sync(last)
        model.set_reshard_after_backward(last)
        model.set_is_last_backward(last)


def configure_compile(model, *, mode=None, backend="inductor"):
    from .native_model import ActionTransport

    transport = os.environ.get("NATIVE_ACTION_TRANSPORT", "original")
    if transport not in ("original", "compact"):
        raise ValueError(f"Unknown action transport execution mode: {transport}")
    ActionTransport.execution_mode = transport
    stride = int(os.environ.get("NATIVE_CHECKPOINT_STRIDE", "1"))
    if stride not in (0, 1):
        raise ValueError("Checkpoint stride must be 0 (none) or 1 (all blocks)")
    model._native_checkpoint_stride = stride
    offload = os.environ.get("NATIVE_ACTIVATION_OFFLOAD", "auto")
    if offload not in ("auto", "0"):
        raise ValueError("NATIVE_ACTIVATION_OFFLOAD must be auto or 0")
    if offload == "0":
        install_offload_policy()
    if stride != 1:
        install_checkpoint_policy()
    mode = mode or os.environ.get("NATIVE_COMPILE", "off")
    if mode not in ("off", "kernels"):
        raise ValueError(f"Unknown native compile mode: {mode}")
    if mode == "off":
        return model
    torch._dynamo.config.recompile_limit = 8
    import torch._inductor.config as compiler_config

    # Preserve eager BF16 intermediate rounding and the existing TF32 policy.
    compiler_config.emulate_precision_casts = True
    compiler_config.force_same_precision = True
    for block in model.blocks:
        # Keep mutable AR cache scheduling outside compiled tensor kernels.
        block.ffn.compile(backend=backend, fullgraph=False, dynamic=False)
        for norm in (block.norm1, block.norm2, block.norm3):
            norm.compile(backend=backend, fullgraph=False, dynamic=False)
        for attention in (block.self_attn, block.cross_attn):
            attention.norm_q.compile(backend=backend, fullgraph=False, dynamic=False)
            attention.norm_k.compile(backend=backend, fullgraph=False, dynamic=False)
    print(f"[performance] torch.compile={mode}, blocks={len(model.blocks)}", flush=True)
    return model


def install_checkpoint_policy():
    fsdp = importlib.import_module("minwm.distributed.fsdp")
    if getattr(fsdp._apply_activation_checkpointing, "_native_policy", False):
        return
    original = fsdp._apply_activation_checkpointing

    def apply(model, target_names):
        stride = getattr(model, "_native_checkpoint_stride", 1)
        original(model, target_names if stride else [])

    apply._native_policy = True
    fsdp._apply_activation_checkpointing = apply


def install_offload_policy():
    """Override execution without changing the serialized training contract."""
    fsdp = importlib.import_module("minwm.distributed.fsdp")
    if getattr(fsdp.shard_model, "_native_policy", False):
        return
    original = fsdp.shard_model

    def shard(model, **kwargs):
        if os.environ.get("NATIVE_ACTIVATION_OFFLOAD", "auto") == "0" and kwargs.get(
            "activation_offload", False
        ):
            if getattr(model, "_native_checkpoint_stride", 1) != 0:
                raise ValueError(
                    "Disabling DMD offload requires checkpoint_stride=0: "
                    "mutable rollout caches must not be recomputed"
                )
            kwargs["activation_offload"] = False
        return original(model, **kwargs)

    shard._native_policy = True
    fsdp.shard_model = shard
