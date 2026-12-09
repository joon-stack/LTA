"""Load a finished stage for generation and run its generation loop."""

import importlib

import torch


def load_loop(record):
    from .native_data import sha256_file
    from .native_preview import build_loop

    assert sha256_file(record["checkpoint"]) == record["checkpoint_sha256"]
    cfg = record["saved"]["config"]
    module, cls = cfg["model"]["type"].split(":")
    options = {k:v for k,v in cfg["model"].items() if k not in ("type","_from_pretrained","torch_dtype")}
    model = getattr(importlib.import_module(module),cls).from_pretrained(cfg["model"]["_from_pretrained"],torch_dtype=torch.float32,**options)
    weights = torch.load(record["checkpoint"],map_location="cpu",weights_only=True)
    model.load_state_dict(weights["model"],strict=True)
    del weights
    model.eval().requires_grad_(False).cuda()
    module,cls = cfg["recipe"]["adapter"]["type"].split(":")
    adapter = getattr(importlib.import_module(module),cls)(**{k:v for k,v in cfg["recipe"]["adapter"].items() if k != "type"})
    return build_loop(model,adapter,record.get("stage", "ar"),steps=50)


@torch.no_grad()
def generate_batch(loop, inputs):
    """Stack already-sampled noise, preserving each case's original RNG stream."""
    keys = set(inputs[0])
    if any(set(item) != keys for item in inputs):
        raise ValueError("Preview batch conditions must have the same fields")
    batch = {
        key: (
            sum([item[key] for item in inputs], [])
            if key == "prompts"
            else torch.cat([item[key] for item in inputs], dim=0)
        )
        for key in keys
    }
    result = loop.generate(batch)["latents"]
    return list(result.split(1, dim=0))
