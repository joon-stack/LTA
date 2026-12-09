from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from src.models.lta_model import LTA
from src.utils.checkpoint import find_latest_checkpoint, load_checkpoint


def load_run_config(output_dir: str | Path) -> dict[str, Any]:
    config_path = Path(output_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json: {config_path}")
    cfg = json.loads(config_path.read_text())
    return cfg


def cfg_get(cfg: dict[str, Any], key: str, default: Any) -> Any:
    return cfg[key] if key in cfg and cfg[key] is not None else default


def resolve_checkpoint(output_dir: str | Path, checkpoint: str) -> Path:
    if checkpoint == "latest":
        ckpt_path = find_latest_checkpoint(output_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"No latest checkpoint found under {output_dir}")
        return ckpt_path
    path = Path(checkpoint)
    if path.is_absolute():
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    ckpt_path = Path(output_dir) / "checkpoint" / checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    return ckpt_path


def strip_ddp_prefix(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    return {
        (key.removeprefix("module.") if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


def build_model_from_config(cfg: dict[str, Any], device: torch.device) -> LTA:
    model = LTA(
        camera_dim=cfg_get(cfg, "camera_dim", 256),
        emb_dim=cfg_get(cfg, "emb_dim", 1024),
        n_enc_layers=cfg_get(cfg, "n_enc_layers", 8),
        n_dec_layers=cfg_get(cfg, "n_dec_layers", 8),
        img_size=cfg_get(cfg, "img_size", 256),
        patch_size=cfg_get(cfg, "patch_size", 16),
        action_matrix_dim=cfg_get(cfg, "action_matrix_dim", 16),
        raw_E_init_std=cfg_get(cfg, "raw_E_init_std", 0.01),
        compile=False,
    ).to(device)
    return model


def load_eval_model(output_dir: str | Path, checkpoint: str, device: torch.device) -> tuple[LTA, dict[str, Any], Path]:
    cfg = load_run_config(output_dir)
    model = build_model_from_config(cfg, device)
    ckpt_path = resolve_checkpoint(output_dir, checkpoint)
    ckpt = load_checkpoint(ckpt_path)
    model.load_state_dict(strip_ddp_prefix(ckpt["model_state_dict"]))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, cfg, ckpt_path
