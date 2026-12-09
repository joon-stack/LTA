"""One-image SFT (--single-image-65): one clean observed latent and 16 generated latents.

The VAE cache still holds 77 RGB; this mode uses its first 17 latents (65 RGB)
and their action labels. No future RGB is a condition.
"""
from .native_model import NativeActionModel, NativeActionAdapter


def crop_batch(batch):
    batch = dict(batch)
    for key in ('clean_latent', 'action'):
        if batch[key].shape[1] not in (17, 20):
            raise ValueError(f'Unexpected {key} time dimension')
        batch[key] = batch[key][:, :17].contiguous()
    return batch


def crop_example(example):
    example = crop_batch(example)
    example['rgb'] = example['rgb'][:65]
    example['context_latents'] = 1
    return example


def configure_model(model, causal):
    if causal:
        raise ValueError("--single-image-65 is an SFT-only option")
    model.single_image_65 = True
    return model


class SingleImageSOModel:
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return configure_model(NativeActionModel.from_pretrained(path, **kwargs), kwargs.get('causal', False))


class SingleImageSOAdapter(NativeActionAdapter):
    single_image_65 = True


def configure(cfg, stage):
    model_type, adapter_type = 'SingleImageSOModel', 'SingleImageSOAdapter'
    for node in [cfg['model'], *cfg.get('auxiliary_models', {}).values()]:
        node['type'] = 'wan_lta.native_single_image:' + model_type
    recipe = cfg['recipe']
    for key in ('adapter', 'score_adapter'):
        if key in recipe:
            recipe[key]['type'] = 'wan_lta.native_single_image:' + adapter_type
    if stage != 'sft':
        raise ValueError('--single-image-65 is an SFT-only option')
