"""Gradient accumulation around native losses and DMD optimizer ordering."""

import math

import torch

from .upstream import enable_minwm
from .native_performance import set_accumulation_boundary, reuse_identical_teacher
from .native_conditioning import CleanContextScheduler

enable_minwm()
from minwm.engine.events import has_event_storage, get_event_storage  # noqa: E402
from minwm.engine.training.recipes.bi_sft import BiSFTRecipe  # noqa: E402
from minwm.engine.training.recipes.ar_tf import ARTFRecipe  # noqa: E402
from minwm.engine.training.recipes.ar_cd import ARCDRecipe  # noqa: E402
from minwm.engine.training.recipes.ar_dmd import ARDMDRecipe  # noqa: E402
from minwm.sampling.rollouts import SelfForcingPipeline  # noqa: E402


class Accumulate:
    def __init__(self, *, accumulation=8, **kwargs):
        super().__init__(**kwargs)
        if accumulation < 1:
            raise ValueError("accumulation must be positive")
        self.accumulation = accumulation
        self.micro_index = 0
        self.optimizer_updates = {}

    def optimizer_step(
        self, loss, optimizer, params, backward_name="backward", batch=None
    ):
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"Nonfinite {backward_name} loss")
        if self.micro_index == 0:
            optimizer.zero_grad(set_to_none=True)
        (loss / self.accumulation).backward()
        if self.micro_index + 1 != self.accumulation:
            return False
        norm = torch.nn.utils.clip_grad_norm_(list(params), self.max_grad_norm)
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        norm = float(norm)
        if not math.isfinite(norm):
            raise FloatingPointError(f"Nonfinite accumulated {backward_name} gradient")
        if self.skip_grad_norm is not None:
            raise ValueError("Gradient skipping is not supported; updates are clipped only")
        optimizer.step()
        # Gradients are no longer needed after the update/clip. Releasing them
        # also prevents the previous critic's gradients occupying generator VRAM.
        optimizer.zero_grad(set_to_none=True)
        self.optimizer_updates[backward_name] = (
            self.optimizer_updates.get(backward_name, 0) + 1
        )
        if has_event_storage():
            get_event_storage().put_scalar(f"grad_norm/{backward_name}", norm)
        return True

    def train_one_step(self, model, batches, optimizers, step, auxiliary_models=None):
        if len(batches) != self.accumulation:
            raise ValueError("Incomplete accumulated optimizer batch")
        metrics = []
        decay = getattr(self, "ema_decay", None)
        try:
            for self.micro_index, batch in enumerate(batches):
                set_accumulation_boundary(
                    model, last=self.micro_index + 1 == self.accumulation
                )
                if decay is not None:
                    # Upstream CD updates EMA after each call. A decay of one is
                    # an exact no-op until the accumulated student update commits.
                    self.ema_decay = (
                        decay if self.micro_index + 1 == self.accumulation else 1.0
                    )
                metrics.append(
                    super().train_one_step(
                        model, batch, optimizers, step, auxiliary_models
                    )
                )
        finally:
            set_accumulation_boundary(model, last=True)
            if decay is not None:
                self.ema_decay = decay
        return {
            key: sum(row[key] for row in metrics) / len(metrics) for key in metrics[0]
        }


class NativeSFTRecipe(Accumulate, BiSFTRecipe):
    pass


class NativeARRecipe(Accumulate, ARTFRecipe):
    pass


class NativeCDRecipe(Accumulate, ARCDRecipe):
    def train_one_step(self, model, batches, optimizers, step, auxiliary_models=None):
        from minwm.engine.training.recipes import ar_cd

        update_ema = ar_cd.update_ema_params

        def accumulated_ema(ema_params, model_params, decay):
            # Intermediate decay=1 calls are no-ops. Skip them before touching
            # gathered student parameters; commit EMA after the final reshard.
            if self.micro_index + 1 == self.accumulation:
                update_ema(ema_params, model_params, decay)

        ar_cd.update_ema_params = accumulated_ema
        try:
            with reuse_identical_teacher(self.adapter, auxiliary_models["teacher"]):
                return super().train_one_step(
                    model, batches, optimizers, step, auxiliary_models
                )
        finally:
            ar_cd.update_ema_params = update_ema


class NativeDMDRecipe(Accumulate, ARDMDRecipe):
    def build_rollout_pipeline(self, model):
        return SelfForcingPipeline(
            generator=model,
            scheduler=self.scheduler,
            adapter=self.adapter,
            denoising_step_list=self._resolve_steps(),
            num_frame_per_block=self.num_frame_per_block,
            context_noise=self.context_noise,
            use_prope_cache=True,
        )

    def _generator_step(self, generator, real_score, *args, **kwargs):
        with reuse_identical_teacher(self.score_adapter, real_score):
            return super()._generator_step(generator, real_score, *args, **kwargs)

    def __init__(self, *, initial_context_latents=0, **kwargs):
        super().__init__(**kwargs)
        if initial_context_latents < 0 or initial_context_latents % self.num_frame_per_block:
            raise ValueError("DMD initial context must contain whole native AR blocks")
        self.initial_context_latents = initial_context_latents
        if initial_context_latents:
            # The native table omits sigma=0, so its nearest lookup at t=0 is
            # slightly noisy. The conditioned teacher needs exact observations.
            schedule = self.scheduler
            self.scheduler = CleanContextScheduler(
                num_train_timesteps=schedule.num_train_timesteps,
                shift=schedule.shift,
                num_inference_steps=len(schedule.timesteps),
                schedule=schedule.schedule,
                sigma_min=schedule.sigma_min,
                extra_one_step=schedule.extra_one_step,
            )

    def train_one_step(self, model, batches, optimizers, step, auxiliary_models=None):
        if len(batches) != self.accumulation or not auxiliary_models:
            raise ValueError(
                "DMD requires a complete accumulated batch and all score models"
            )
        if self.critic_schedule != "every_step":
            raise ValueError(
                "Native Wan uses generator-first, critic-every-step ordering"
            )
        real_score, fake_score = (
            auxiliary_models["real_score"],
            auxiliary_models["fake_score"],
        )
        generator_ema = auxiliary_models.get("generator_ema")
        device = next(model.parameters()).device
        if self.pipeline is None:
            self.pipeline = self.build_rollout_pipeline(model)
        prepared = []
        for batch in batches:
            shape = tuple(batch["clean_latent"].shape)
            if self.initial_context_latents >= shape[1]:
                raise ValueError("DMD initial context must leave generated targets")
            prefix = (
                batch["clean_latent"][:, : self.initial_context_latents]
                .to(device=device, dtype=self.dtype)
                .detach()
                if self.initial_context_latents
                else None
            )
            conditioned_batch = (
                dict(batch, initial_latent=prefix) if prefix is not None else batch
            )
            cond = self.adapter.conditioning(conditioned_batch, shape[0], device)
            uncond = self.adapter.null_conditioning(conditioned_batch, shape[0], device)
            # Camera (PRoPE) batches carry viewmats/Ks and no action, read as in ARDMDRecipe.
            cameras = (
                (batch["viewmats"].to(device=device, dtype=self.dtype),
                 batch["Ks"].to(device=device, dtype=self.dtype))
                if batch.get("viewmats") is not None
                else (None, None)
            )
            prepared.append(
                (shape, cond, uncond, cameras, cond.get("action"), prefix, batch)
            )
        generator_losses = []
        if step % self.dfake_gen_update_ratio == 0:
            for self.micro_index, (
                shape,
                cond,
                uncond,
                cameras,
                action,
                prefix,
                batch,
            ) in enumerate(prepared):
                set_accumulation_boundary(
                    model, last=self.micro_index + 1 == self.accumulation
                )
                generator_losses.append(
                    self._generator_step(
                        model,
                        real_score,
                        fake_score,
                        optimizers["generator"],
                        shape,
                        cond,
                        uncond,
                        *cameras,
                        action,
                        prefix,
                        device,
                        batch,
                    )
                )
            self._last_generator_loss = sum(generator_losses) / len(generator_losses)
            self._update_generator_ema(generator_ema, model, step)
        critic_losses = []
        for self.micro_index, (shape, cond, _, cameras, action, prefix, batch) in enumerate(
            prepared
        ):
            set_accumulation_boundary(
                fake_score, last=self.micro_index + 1 == self.accumulation
            )
            critic_losses.append(
                self._critic_step(
                    fake_score,
                    optimizers["critic"],
                    shape,
                    cond,
                    *cameras,
                    action,
                    prefix,
                    device,
                    batch,
                )
            )
        return dict(
            generator_loss=self._last_generator_loss,
            critic_loss=sum(critic_losses) / len(critic_losses),
            generator_updates=(step // self.dfake_gen_update_ratio) + 1,
            critic_updates=step + 1,
        )
