# LTA

Official repository for ["Self-Supervised Camera-Controllable World Models with Latent Transform Attention"](https://arxiv.org/abs/2612.15909).

[![arXiv](https://img.shields.io/badge/arXiv-2612.15909-b31b1b)](https://arxiv.org/abs/2612.15909)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://joon-stack.github.io/LTA/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/quiet-storm/LTA)

Training code for LTA, a latent action model based on novel view synthesis (NVS), and the video world model built on it:

- **Wan world model**: Wan2.1-T2V-1.3B ([minWM](https://github.com/shengshu-ai/minWM)) trained with the frozen NVS encoder's actions, applied as rotations inside attention.
- **NVS**: the encoder's latent action becomes an SO(16) rotation that acts on Q/K/V in multi-view attention. The encoder and decoder build on [xfactor-torch](https://github.com/tomato1mule/xfactor-torch).

## 🔥 News

- [2026/12] Paper on [arXiv](https://arxiv.org/abs/2612.15909) and [project page](https://joon-stack.github.io/LTA/).
- [2026/12] Training code and [checkpoints](https://huggingface.co/quiet-storm/LTA) released.

## ✨ Highlights

- 🧩 **Composable latent actions learned from video.** LTA learns them directly from videos, without camera pose supervision.
- 🔁 **Latent actions inside attention.** LTA encodes each latent action as a transformation inside attention.
- 🎥 **Long-horizon camera control.** LTA enables accurate long-horizon camera control, motion transfer across scenes, and keyboard-driven world models. To our knowledge, LTA is the first latent action world model whose long autoregressive videos keep following the latent actions.

## 🛠️ Installation

```bash
conda create -n lta python=3.12
conda activate lta
pip install -r requirements.txt
```

The Wan stages use a second environment on top of the first:

```bash
python -m venv --system-site-packages _deps/wan-env
_deps/wan-env/bin/pip install -r wan_lta/requirements.txt
hf download Wan-AI/Wan2.1-T2V-1.3B --revision 37ec512624d61f7aa208f7ea8140a131f93afc9a --local-dir weights/Wan2.1-T2V-1.3B
```

`assets/empty_prompt.pt` is the encoded empty text prompt that every Wan stage uses. Wan training also writes preview videos with the system `ffmpeg` and `ffprobe`; the `ffmpeg` build needs the `drawtext` filter.

## 📦 Pretrained models

```bash
hf download quiet-storm/LTA --local-dir checkpoints
```

- `checkpoints/lta_wan_dmd200`: the Wan world model with 13 observed frames (DMD 200), trained on the NVS model's actions.
- `checkpoints/lta_nvs_multi200k`: the NVS model with five context views (200k steps).

## 🎬 Generating a video

`generate.py` runs a finished 13-frame model on your own clip: a folder of frames or a video file with at least 77 frames. The first 13 frames are observed and the next 64 are generated. With `--action-video`, the motion of another clip drives the generated frames.

```bash
_deps/wan-env/bin/python generate.py --run checkpoints/lta_wan_dmd200 \
  --video my_clip.mp4 --action-video other_clip.mp4 --out out/generated.mp4
```

It uses the DMD stage if it finished, otherwise AR. The downloaded run reads the Wan weights from `weights/Wan2.1-T2V-1.3B`, the empty prompt from `assets/empty_prompt.pt` and the NVS encoder from `checkpoints/lta_nvs_multi200k`; `--wan-base`, `--empty-prompt` and `--source-run` replace these paths, as they do for a run trained on another machine.

## 🏋️ Training

### 📂 Data

Training uses RealEstate10K ([torch format](https://huggingface.co/datasets/lhmd/re10k_torch)), CO3Dv2, DL3DV (480P) and MVImgNet, with the train splits of XFactor ([`paper_splits.zip`](https://www.dropbox.com/scl/fi/q6qnmd7b7816suprbv8d7/paper_splits.zip?rlkey=y40aqidrw09tbkpxu0n02rh3v&st=o6u5s90x&dl=0) from [xfactor-nvs](https://github.com/vsitzmann/xfactor-nvs)). The readers in [`src/data/scene_index/`](src/data/scene_index/) expect each dataset's official layout, with DL3DV under `$DATA/dl3dv/training_256`. The CO3Dv2 and MVImgNet split files list frames under the original authors' paths, so rewrite them for your data root:

```bash
python scripts/make_frame_dicts.py --split-root $SPLITS --data-root $DATA
```

Both NVS training commands use these arguments:

```bash
DATA_ARGS="--re10k_torch_path $DATA/re10k_torch \
  --re10k_train_frame_dict $SPLITS/re10k_train_frame_dict.json \
  --co3dv2_path $DATA/co3dv2 \
  --co3dv2_train_frame_dict $SPLITS/co3dv2_train_raw_frame_dict.json \
  --dl3dv_path $DATA/dl3dv \
  --dl3dv_train_frame_dict $SPLITS/dl3dv_train_frame_dict.json \
  --mvimgnet_path $DATA/mvimgnet \
  --mvimgnet_train_frame_dict $SPLITS/mvimgnet_train_raw_frame_dict.json"
```

The Wan stages take no data arguments. They read the dataset paths from the `config.json` of the NVS run given as `--source-run`.

### 🖼️ NVS training

The model trains in two stages: 100k steps with one context view and two targets, then 200k steps with five context views from the first stage's weights. Add `--use_wandb --project <name>` to log to W&B. This needs `WANDB_API_KEY` set, or `WANDB_MODE=offline` to keep the logs local. Settings not listed are the defaults in `train.py` (SO(16) rotations, one per 16-channel block of each head).

```bash
export OMP_NUM_THREADS=8

torchrun --master_port 29500 --nproc_per_node=4 train.py $DATA_ARGS \
  --exp_name lta_single --output_dir runs/lta_single \
  --batch_size 128 --n_trgt_views 2 \
  --compile --tqdm --extra_visualizations 999999999

torchrun --master_port 29500 --nproc_per_node=4 train.py $DATA_ARGS \
  --exp_name lta_multi --output_dir runs/lta_multi \
  --pretrained_weights runs/lta_single/checkpoint/latest.pt \
  --batch_size 128 --n_ctxt_views 5 --total_steps 200000 --base_seed 42 \
  --self_mask_prob 0.02 --upweight --gap_sigma 0.25 \
  --re10k_weight 3 --co3dv2_weight 2 --dl3dv_weight 5 --mvimgnet_weight 2 \
  --re10k_window 40 200 --co3dv2_window 9 40 --dl3dv_window 6 20 --mvimgnet_window 6 20 \
  --compile --tqdm --extra_visualizations 999999999
```

### 🌍 Wan training

Each command runs its stages in order (SFT, AR, CD, DMD). `--source-run` is a finished multi-view NVS run, and its encoder stays frozen. To skip NVS training, use `checkpoints/lta_nvs_multi200k` from [Pretrained models](#-pretrained-models) as `--source-run`. Its `config.json` reads the datasets from `data/` and the split files from `splits/`; change these paths to your data first. Stage logs go to W&B (`WANDB_MODE=offline` keeps them local).

Before the first stage, you can copy the runtime settings into the run folder. They change only speed and memory use:

```bash
mkdir -p $RUN/performance && cp wan_lta/configs/native_256_runtime.json $RUN/performance/runtime.json
```

The commands below train the world model:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
PY=_deps/wan-env/bin/python
COMMON="--source-run runs/lta_multi --source-checkpoint step_200000.pt \
  --wan-base weights/Wan2.1-T2V-1.3B --empty-prompt assets/empty_prompt.pt \
  --image-size 256 256 --temporal-rope --action-stride-rgb 8"

# 1. One observed frame: SFT 10k.
$PY -m wan_lta.native_pipeline runs/wan_lta_ctx1 $COMMON \
  --single-image-65 --context-min-latents 1 --context-max-latents 1 --action-label-mode local_chain \
  --stages sft --sft-steps 10000 --sft-preview-every 500

# 2. Thirteen observed frames: SFT 2k from step 1, then AR 4k.
$PY -m wan_lta.native_pipeline runs/wan_lta_ctx13 $COMMON --action-label-mode local_chain_ref12 \
  --sft-init-sft-export runs/wan_lta_ctx1/sft --sft-context13-mode full \
  --ar-init-sft-export runs/wan_lta_ctx13/sft --ar-context13-mode full \
  --stages sft ar --ar-first-block-context --ar-self-preview-metrics \
  --sft-steps 2000 --sft-preview-every 500 --ar-steps 4000 --ar-preview-every 500

# 3. AR continued to 8k, then CD 2k and DMD 200.
$PY -m wan_lta.native_pipeline runs/wan_lta_ctx13_dmd200 $COMMON --action-label-mode local_chain_ref12 \
  --link-sft runs/wan_lta_ctx13/sft --seed-ar-checkpoint runs/wan_lta_ctx13/ar/ckpts/checkpoint_4000 \
  --ar-init-sft-export runs/wan_lta_ctx13/sft --ar-context13-mode full \
  --stages ar cd dmd --ar-first-block-context --ar-self-preview-metrics \
  --ar-steps 8000 --ar-preview-every 500 --cd-steps 2000 --cd-preview-every 500 --dmd-steps 200 --dmd-preview-every 50
```

## 📝 Citation

```bibtex
@article{jeong2026lta,
  title={Self-Supervised Camera-Controllable World Models with Latent Transform Attention},
  author={Jeong, Youngjoon and Ryu, Hyunwoo and Kim, Jinwoo and Mitchel, Thomas W. and Eijkelboom, Floor and Kim, Gihoon and Miyato, Takeru and Sitzmann, Vincent and Kim, Taesup},
  journal={arXiv preprint arXiv:2612.15909},
  year={2026}
}
```

## 🙏 Acknowledgements

This code is based on [XFactor](http://arxiv.org/abs/2510.13063) ([xfactor-torch](https://github.com/tomato1mule/xfactor-torch)) and [minWM](https://github.com/shengshu-ai/minWM), and the world model is fine-tuned from [Wan2.1](https://github.com/Wan-Video/Wan2.1). We thank their authors for releasing their code and models.

## 📄 License

The code is released under the MIT license ([LICENSE](LICENSE)). `third_party/minWM` keeps its Apache-2.0 license.
