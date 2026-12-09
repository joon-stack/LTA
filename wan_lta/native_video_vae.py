"""Batch independent videos while retaining the native causal temporal encoder."""

import torch


def configure_encoder_memory_format(vae, memory_format):
    """Change frozen encoder Conv3d storage without touching decoder or values.

    Call before capturing CUDA graphs; a captured graph owns weight addresses.
    """
    formats = {
        "contiguous": torch.contiguous_format,
        "channels_last_3d": torch.channels_last_3d,
    }
    if memory_format not in formats:
        raise ValueError(f"Unknown native VAE memory format: {memory_format}")
    for module in (vae.model.encoder, vae.model.conv1):
        torch.nn.utils.convert_conv3d_weight_memory_format(
            module, formats[memory_format]
        )


@torch.no_grad()
def encode_video_batch(vae, videos):
    """Encode [B,3,1+4k,H,W]; temporal caches stay separate along the batch axis."""
    if videos.ndim != 5 or videos.shape[1] != 3 or (videos.shape[2] - 1) % 4:
        raise ValueError("Expected independent native videos shaped [B,3,1+4k,H,W]")
    with vae._autocast():
        return vae.model.encode(videos, vae.scale).float()


class NativeVAEGraphs:
    """Replay frozen native encoder work; own a separate input/output per shape."""

    def __init__(self, vae):
        self.vae = vae
        self.entries = {}

    @torch.no_grad()
    def encode(self, videos):
        if videos.device.type != "cuda":
            raise ValueError("Native VAE CUDA graphs require CUDA inputs")
        key = (tuple(videos.shape), tuple(videos.stride()), videos.dtype, videos.device)
        if key not in self.entries:
            static = torch.empty_like(videos)
            static.copy_(videos)
            current = torch.cuda.current_stream(videos.device)
            warmup = torch.cuda.Stream(device=videos.device)
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup):
                for _ in range(2):
                    encode_video_batch(self.vae, static)
            current.wait_stream(warmup)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = encode_video_batch(self.vae, static)
            self.entries[key] = (graph, static, output)
        graph, static, output = self.entries[key]
        static.copy_(videos)
        graph.replay()
        # A following replay must not overwrite the previous caller's latents.
        return output.clone()

    def clear(self):
        self.entries.clear()
