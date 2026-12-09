"""Frozen contiguous clips with a reusable, lazily populated native VAE cache."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .native_actions import (
    action_label_suffix,
    action_shape,
    encode_endpoint_actions,
    reference12_parents,
    validate_action_label_mode,
    validate_action_stride_rgb,
)
from .native_sampling import (
    ACTION_OFFSETS,
    ContiguousVideoSampler,
    build_native_rgb_data,
    NATIVE_IMAGE_SIZE,
    video_image_size,
)
from src.data.types import BadSample, FrameSamplerResult
from .native_video_vae import (
    NativeVAEGraphs,
    configure_encoder_memory_format,
    encode_video_batch,
)

CACHE_VERSION = "native-action-video77-endpoint20-v1"


def cache_version(image_size, *, action_label_mode, action_stride_rgb=4):
    height, width = video_image_size(image_size)
    version = (
        CACHE_VERSION
        if (height, width) == NATIVE_IMAGE_SIZE
        else f"{CACHE_VERSION}-{height}x{width}"
    )
    return version + action_label_suffix(action_label_mode, action_stride_rgb)


def validate_cached_clip(cached, image_size, *, action_label_mode, action_stride_rgb=4):
    height, width = video_image_size(image_size)
    if cached["version"] != cache_version(
        image_size,
        action_label_mode=action_label_mode,
        action_stride_rgb=action_stride_rgb,
    ):
        raise ValueError(
            "Native cache resolution/version differs from the requested video"
        )
    if cached.get("action_stride_rgb", 4) != action_stride_rgb:
        raise ValueError(
            "Native cached Action RGB stride differs from the requested stride"
        )
    if cached["clean_latent"].shape != (20, 16, height // 8, width // 8):
        raise ValueError("Native cached latent shape differs from the requested video")
    if cached["action"].shape != (20, *action_shape(action_label_mode)):
        raise ValueError("Native cached actions must contain 20 matching endpoint labels")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_atomic(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


class EndpointSampler(ContiguousVideoSampler):
    def __call__(self, data_id, n_frames, rng):
        clip = super().__call__(data_id, n_frames, rng)
        return FrameSamplerResult(
            ref_frame_tid=clip.ref_frame_tid,
            ctx_frame_tids=[],
            tgt_frame_tids=[clip.tgt_frame_tids[i] for i in ACTION_OFFSETS],
            window=clip.window,
        )


class NativeClipDataset(Dataset):
    def __init__(
        self,
        source_config,
        cache_root,
        *,
        seed=1,
        image_size=NATIVE_IMAGE_SIZE,
        action_label_mode,
        action_stride_rgb=4,
        rgb_frames=77,
    ):
        self.cache_root = Path(cache_root)
        self.action_label_mode = validate_action_label_mode(action_label_mode)
        self.action_stride_rgb = validate_action_stride_rgb(
            action_stride_rgb, action_label_mode
        )
        self.seed = seed
        self.image_size = video_image_size(image_size)
        self.rgb_frames = rgb_frames
        self.config = dict(source_config, base_seed=seed)
        composer, self.counts = build_native_rgb_data(
            self.config, image_size=self.image_size, rgb_frames=rgb_frames,
        )
        self.names = composer._names
        self.readers = composer._datasets
        self.probabilities = composer._weights
        self.label_readers = []
        for reader in self.readers:
            if self.image_size == (256, 256):
                # Share the exact decoded/cropped pixels with the video VAE.
                continue
            self.label_readers.append(
                type(reader)(
                    scene_index=reader.scene_index,
                    frame_sampler=EndpointSampler(),
                    img_size=256,
                    base_seed=seed,
                    max_io_workers=4,
                    max_retries=1,
                )
            )

    def __len__(self):
        return 2**40

    def clip_rng(self, dataset_index, scene_index, sample_id=None):
        seed = [self.seed, dataset_index, scene_index]
        if sample_id is not None:
            seed.extend([int(sample_id), 61003])
        return np.random.default_rng(np.random.SeedSequence(seed))

    def selection(self, sample_id):
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, int(sample_id), 9182])
        )
        dataset_index = int(rng.choice(len(self.names), p=self.probabilities))
        scene_index = int(
            rng.integers(self.readers[dataset_index].scene_index.n_scenes)
        )
        return dataset_index, scene_index

    def metadata(self, dataset_index, scene_index, *, sample_id=None):
        index = self.readers[dataset_index].scene_index
        frames = ContiguousVideoSampler()(
            0, index.n_frames(scene_index), self.clip_rng(dataset_index, scene_index, sample_id)
        )
        frame_ids = frames.tgt_frame_tids
        return dict(
            dataset=self.names[dataset_index],
            scene=index.scene_name(scene_index),
            scene_index=scene_index,
            rgb_frame_ids=frame_ids,
            action_frame_ids=[frame_ids[i] for i in ACTION_OFFSETS],
        )

    def cache_path(self, dataset_index, scene_index, *, sample_id=None):
        if sample_id is not None:
            metadata = self.metadata(dataset_index, scene_index, sample_id=sample_id)
            identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
            return self.cache_root / "windows_v1" / self.names[dataset_index] / f"{scene_index:06d}" / f"{identity}.pt"
        return (
            self.cache_root
            / self.names[dataset_index]
            / f"{scene_index // 1000:03d}"
            / f"{scene_index:06d}.pt"
        )

    def load_clip(
        self, dataset_index, scene_index, *, include_rgb=False, sample_id=None
    ):
        path = self.cache_path(dataset_index, scene_index, sample_id=sample_id)
        cached = (
            torch.load(path, map_location="cpu", weights_only=True)
            if path.exists()
            else None
        )
        if cached is not None:
            if sample_id is not None and cached.get("metadata") != self.metadata(
                dataset_index, scene_index, sample_id=sample_id
            ):
                raise ValueError("Cached clip frame identity differs from requested window")
            validate_cached_clip(
                cached,
                self.image_size,
                action_label_mode=self.action_label_mode,
                action_stride_rgb=self.action_stride_rgb,
            )
            if not include_rgb:
                return cached
        reader = self.readers[dataset_index]
        rgb = reader.load_scene_sample(
            scene_index, 0, self.clip_rng(dataset_index, scene_index, sample_id)
        )
        if rgb["tgt_images"].shape != (77, *self.image_size, 3):
            raise ValueError(
                "Expected 77 ordered RGB frames at the configured size"
            )
        if self.image_size == (256, 256):
            endpoint_rgb = rgb["tgt_images"][::4]
        else:
            label_reader = self.label_readers[dataset_index]
            endpoints = label_reader.load_scene_sample(
                scene_index, 0, self.clip_rng(dataset_index, scene_index, sample_id)
            )
            if not torch.equal(rgb["tgt_frame_tids"][::4], endpoints["tgt_frame_tids"]):
                raise ValueError("VAE frames and action endpoints disagree")
            endpoint_rgb = endpoints["tgt_images"]
        sample = dict(
            metadata=self.metadata(dataset_index, scene_index, sample_id=sample_id),
            cache_path=str(path),
            rgb=rgb["tgt_images"],
            endpoint_rgb=endpoint_rgb,
        )
        if cached is not None:
            sample.update(cached)
        return sample

    def __getitem__(self, sample_id):
        dataset_index, scene_index = self.selection(sample_id)
        for attempt in range(8):
            try:
                sample = self.load_clip(dataset_index, scene_index, sample_id=int(sample_id))
                return dict(sample, sample_id=int(sample_id))
            except (BadSample, OSError) as error:
                self.cache_root.mkdir(parents=True, exist_ok=True)
                rejection = dict(
                    sample_id=int(sample_id),
                    attempt=attempt,
                    dataset=self.names[dataset_index],
                    scene_index=scene_index,
                    error=str(error),
                )
                with open(
                    self.cache_root / f"rejected_{os.getpid()}.jsonl", "a"
                ) as log:
                    log.write(json.dumps(rejection) + "\n")
                rng = np.random.default_rng(
                    np.random.SeedSequence([self.seed, int(sample_id), attempt, 7823])
                )
                scene_index = int(
                    rng.integers(self.readers[dataset_index].scene_index.n_scenes)
                )
        raise BadSample(
            f"No decodable native clip after eight attempts: sample {sample_id}"
        )

    def write_manifest(self, path, provenance):
        """Freeze every scene's valid window starts before training."""
        scenes = []
        for dataset_index, reader in enumerate(self.readers):
            for scene_index in range(reader.scene_index.n_scenes):
                index = reader.scene_index
                scenes.append(dict(dataset=self.names[dataset_index], scene=index.scene_name(scene_index),
                                   scene_index=scene_index, n_frames=index.n_frames(scene_index),
                                   valid_starts=index.n_frames(scene_index) - self.rgb_frames + 1))
        manifest = dict(
            version=cache_version(
                self.image_size,
                action_label_mode=self.action_label_mode,
                action_stride_rgb=getattr(self, "action_stride_rgb", 4),
            ),
            seed=self.seed,
            counts=self.counts,
            weights=dict(zip(self.names, self.probabilities.tolist())),
            provenance=provenance,
            scenes=scenes,
        )
        manifest["clip_sampling"] = "per_sample"
        manifest["sampling_contract"] = "uniform valid start; SeedSequence(seed,dataset,scene,sample_id,61003); windows_v1 frame-keyed cache; previews fixed"
        if self.action_label_mode.endswith("_ref12"):
            stride = self.action_stride_rgb
            manifest.update(
                action_label_mode=self.action_label_mode,
                action_stride_rgb=stride,
                action_reference_rgb=12,
                action_pairs=[[4*j, 4*parent] for j, parent in reference12_parents(len(ACTION_OFFSETS), stride).items()],
                action_representation="FP32 attention injection R=G.T right products; two outward stride chains rooted at RGB12; backward edges encoded from reversed image pairs",
            )
        else:
            manifest["action_label_mode"] = self.action_label_mode
            manifest["action_pairs"] = (
                "ordered RGB endpoints (4,0),(8,4),...,(76,72); FP32 right products"
            )
            stride = getattr(self, "action_stride_rgb", 4)
            if stride != 4:
                manifest["action_stride_rgb"] = stride
                manifest["action_pairs"] = [
                    [frame, ((frame - 1) // stride) * stride]
                    for frame in ACTION_OFFSETS[1:]
                ]
        if self.image_size != NATIVE_IMAGE_SIZE:
            manifest["image_size"] = list(self.image_size)
            manifest["action_input"] = "same square RGB pixels at offsets 0,4,...,76"
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        path = Path(path)
        if path.exists():
            if path.read_text() != encoded:
                raise ValueError(
                    "Frozen native data manifest changed; use a new cache/run"
                )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(encoded)
            os.replace(temporary, path)
        return hashlib.sha256(encoded.encode()).hexdigest()


class SampleStream(Sampler):
    def __init__(self, rank, world_size, start=0):
        self.rank, self.world_size, self.start = rank, world_size, start

    def __iter__(self):
        return iter(range(self.start + self.rank, 2**40, self.world_size))


def single_sample(batch):
    if len(batch) != 1:
        raise ValueError("Native run uses microbatch one with gradient accumulation")
    return batch[0]


def reset_reader_workers(worker_id):
    """A forked worker must not reuse preview readers' parent thread pools."""
    dataset = torch.utils.data.get_worker_info().dataset
    for reader in [*dataset.readers, *dataset.label_readers]:
        if hasattr(reader, "_executor"):
            del reader._executor


class NativeVideoEncoder:
    def __init__(
        self,
        vae_path,
        source_run,
        source_checkpoint,
        device,
        *,
        image_size=NATIVE_IMAGE_SIZE,
        action_label_mode,
        action_stride_rgb=4,
    ):
        from .geometry import load_geometry
        from .upstream import enable_minwm

        enable_minwm()
        from minwm.modeling.wan21.vae import Wan21VAE

        self.device = device
        self.action_label_mode = validate_action_label_mode(action_label_mode)
        self.action_stride_rgb = validate_action_stride_rgb(
            action_stride_rgb, action_label_mode
        )
        self.image_size = video_image_size(image_size)
        self.encode_batch_size = int(os.environ.get("NATIVE_VAE_BATCH_SIZE", "1"))
        if self.encode_batch_size not in (1, 2, 4, 8):
            raise ValueError("Native VAE batch size must be 1, 2, 4 or 8")
        self.geometry_batch_size = int(
            os.environ.get("NATIVE_GEOMETRY_BATCH_SIZE", "4")
        )
        if self.geometry_batch_size not in (4, 10, 20):
            raise ValueError("Native geometry batch size must be 4, 10 or 20")
        self.vae = Wan21VAE(vae_pth=str(vae_path), dtype=torch.bfloat16, device=device)
        self.vae_memory_format = os.environ.get(
            "NATIVE_VAE_MEMORY_FORMAT", "contiguous"
        )
        configure_encoder_memory_format(self.vae, self.vae_memory_format)
        self.vae_graphs = (
            NativeVAEGraphs(self.vae)
            if os.environ.get("NATIVE_VAE_CUDA_GRAPHS", "0") == "1"
            else None
        )
        self.geometry, source_config, self.source_path = load_geometry(
            source_run, source_checkpoint, device,
        )
        if source_config["img_size"] != 256:
            raise ValueError(
                "Native action labels require the pretrained 256x256 LTA encoder input"
            )

    def activate(self):
        self.vae.model.to(self.device)
        self.geometry.to(self.device)

    def offload(self):
        if self.vae_graphs is not None:
            self.vae_graphs.clear()
        self.vae.model.to("cpu")
        self.geometry.to("cpu")

    @torch.no_grad()
    def prepare(self, sample):
        return self.prepare_many([sample], batch_size=1)[0]

    @torch.no_grad()
    def encode_normalized_videos(self, videos):
        """Encode [B,C,T,H,W] in [-1,1], without storing augmented cache entries."""
        if self.vae_graphs is not None:
            encoded = self.vae_graphs.encode(videos)
        elif len(videos) == 1:
            encoded = self.vae.encode([videos[0]])[0][None]
        else:
            encoded = encode_video_batch(self.vae, videos)
        return encoded.permute(0, 2, 1, 3, 4).cpu().half()

    @torch.no_grad()
    def prepare_many(self, samples, *, batch_size):
        if batch_size not in (1, 2, 4, 8):
            raise ValueError("Native VAE batch size must be 1, 2, 4 or 8")
        cached_samples = [None] * len(samples)
        missing = []
        for index, sample in enumerate(samples):
            if "clean_latent" in sample:
                validate_cached_clip(
                    sample,
                    self.image_size,
                    action_label_mode=self.action_label_mode,
                    action_stride_rgb=getattr(self, "action_stride_rgb", 4),
                )
                cached_samples[index] = sample
            else:
                if sample["rgb"].shape != (77, *self.image_size, 3):
                    raise ValueError(
                        "RGB clip does not match the configured video size"
                    )
                if sample["endpoint_rgb"].shape != (20, 256, 256, 3):
                    raise ValueError("The LTA encoder requires 20 endpoint images at 256x256")
                missing.append(index)
        for start in range(0, len(missing), batch_size):
            indices = missing[start : start + batch_size]
            self.activate()
            videos = (
                torch.stack([samples[index]["rgb"] for index in indices])
                .to(self.device)
                .permute(0, 4, 1, 2, 3)
                .float()
                / 127.5
                - 1
            )
            latents = self.encode_normalized_videos(videos)
            for index, latent in zip(indices, latents):
                sample = samples[index]
                cached = self._cache_encoded_sample(
                    sample, latent, encode_batch_size=len(indices)
                )
                cached_samples[index] = cached
        return [
            dict(
                clean_latent=cached["clean_latent"][None],
                action=cached["action"][None],
                prompts=[""],
                sample_id=sample.get("sample_id", -1),
                action_label_mode=self.action_label_mode,
                **(
                    dict(action_stride_rgb=self.action_stride_rgb)
                    if getattr(self, "action_stride_rgb", 4) != 4
                    else {}
                ),
            )
            for sample, cached in zip(samples, cached_samples)
        ]

    def _cache_encoded_sample(self, sample, latent, *, encode_batch_size):
        endpoints = sample["endpoint_rgb"].to(self.device).float()[None] / 255
        mode = self.action_label_mode
        stride = getattr(self, "action_stride_rgb", 4)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            action = encode_endpoint_actions(
                self.geometry,
                endpoints,
                mode=mode,
                batch_size=getattr(self, "geometry_batch_size", 4),
                action_stride_rgb=stride,
            )[0].cpu()
        height, width = self.image_size
        if latent.shape != (20, 16, height // 8, width // 8) or action.shape != (
            20, *action_shape(mode)
        ):
            raise ValueError(
                "Native encode must produce 20 latents and 20 endpoint actions"
            )
        if not torch.isfinite(latent).all() or not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite native cached input")
        cached = dict(
            version=cache_version(
                self.image_size, action_label_mode=mode, action_stride_rgb=stride
            ),
            clean_latent=latent,
            action=action,
            metadata=sample["metadata"],
            rgb_sha256=hashlib.sha256(sample["rgb"].numpy().tobytes()).hexdigest(),
            endpoint_rgb_sha256=hashlib.sha256(
                sample["endpoint_rgb"].numpy().tobytes()
            ).hexdigest(),
            vae_encode_batch_size=encode_batch_size,
            vae_cuda_graphs=self.vae_graphs is not None,
            vae_memory_format=getattr(self, "vae_memory_format", "contiguous"),
            geometry_batch_size=getattr(self, "geometry_batch_size", 4),
        )
        cached["action_label_mode"] = mode
        if stride != 4:
            cached["action_stride_rgb"] = stride
        validate_cached_clip(
            cached, self.image_size, action_label_mode=mode, action_stride_rgb=stride
        )
        save_atomic(cached, sample["cache_path"])
        return cached

    @torch.no_grad()
    def decode(self, latent):
        self.activate()
        video = self.vae.decode(
            [latent[0].permute(1, 0, 2, 3).to(device=self.device, dtype=self.vae.dtype)]
        )[0]
        return ((video.permute(1, 2, 3, 0).float() + 1) / 2).clamp(0, 1)
