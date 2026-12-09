"""Per-frame noise conditioning with full bidirectional Wan attention.

All pretrained parameters keep their names and shapes. Only AdaLN broadcasting
changes: each frame receives its own noise embedding; no temporal RoPE is added.
"""

import torch

from .native_model import ActionWan21Model
from minwm.modeling.wan21.blocks import WanAttentionBlock
from minwm.modeling.wan21.causal import CausalHead
from minwm.modeling.wan21.layers.rope import sinusoidal_embedding_1d


class FrameConditionedBlock(WanAttentionBlock):
    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        viewmats=None,
        Ks=None,
    ):
        frames = e.shape[1]
        pixels = x.shape[1] // frames
        modulation = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        def framewise(tensor):
            return tensor.unflatten(1, (frames, pixels))

        y = self.self_attn(
            (framewise(self.norm1(x)) * (1 + modulation[1]) + modulation[0]).flatten(
                1, 2
            ),
            seq_lens,
            grid_sizes,
            freqs,
            viewmats=viewmats,
            Ks=Ks,
        )
        x = x + (framewise(y) * modulation[2]).flatten(1, 2)
        x = x + self.cross_attn(self.norm3(x), context, context_lens)
        y = self.ffn(
            (framewise(self.norm2(x)) * (1 + modulation[4]) + modulation[3]).flatten(
                1, 2
            )
        )
        return x + (framewise(y) * modulation[5]).flatten(1, 2)


class FrameConditionedActionModel(ActionWan21Model):
    def _forward(self, x, t, context, seq_len, **kwargs):
        if kwargs or self.model_type != "t2v" or self.patch_size[0] != 1:
            raise ValueError(
                "Prefix SFT supports the native T2V backbone with temporal patch 1"
            )
        # Like Wan's forward: freqs is a plain tensor, not a registered buffer.
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        frames = x[0].shape[1]
        if t.ndim == 1:
            t = t[:, None].expand(-1, frames)
        if t.shape != (len(x), frames):
            raise ValueError("Expected one noise timestep per latent frame")
        patches = [self.patch_embedding(clip.unsqueeze(0)) for clip in x]
        grid_sizes = torch.tensor(
            [clip.shape[2:] for clip in patches], dtype=torch.long
        )
        tokens = [clip.flatten(2).transpose(1, 2) for clip in patches]
        if any(clip.shape[1] != seq_len for clip in tokens):
            raise ValueError("Prefix SFT uses complete, equally sized unpadded clips")
        x = torch.cat(tokens)
        seq_lens = torch.full((len(tokens),), seq_len, dtype=torch.long)
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x)
        )
        e0 = self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(0, t.shape)
        context = self.text_embedding(
            torch.stack(
                [
                    torch.cat(
                        [row, row.new_zeros(self.text_len - row.shape[0], row.shape[1])]
                    )
                    for row in context
                ]
            )
        )
        block_args = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=None,
        )
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, **block_args, use_reentrant=False
                )
            else:
                x = block(x, **block_args)
        x = self.head(x, e.unflatten(0, t.shape).unsqueeze(2))
        return torch.stack(self.unpatchify(x, grid_sizes))


def enable_framewise_conditioning(model):
    model.__class__ = FrameConditionedActionModel
    model.head.__class__ = (
        CausalHead  # This head only broadcasts AdaLN; attention stays bidirectional.
    )
    for block in model.blocks:
        block.__class__ = FrameConditionedBlock
    return model
