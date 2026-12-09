"""Write the local-path CO3Dv2 and MVImgNet frame dictionaries that training reads.

The XFactor paper splits list frames under the authors' paths. Training reads
`*_raw_frame_dict.json`, which keeps the same scenes but points at this machine:

- MVImgNet: the authors' prefix is replaced by `<data-root>/mvimgnet/`.
- CO3Dv2: each sequence lists the sorted `.jpg` files of
  `<data-root>/co3dv2/<category>/<sequence>/images/` (the raw CO3D layout).

The RE10K and DL3DV split files are read as they are. Usage:
    python scripts/make_frame_dicts.py --split-root DIR --data-root DIR [--out DIR]
"""

import argparse
import json
import os
from pathlib import Path

MVIMGNET_PREFIX = "/data/scene-rep/datasets/mv_img_net/mv_img_net_1/data/"


def mvimgnet(frame_dict: dict, data_root: Path) -> dict:
    local = f"{data_root}/mvimgnet/"
    return {scene: [p.replace(MVIMGNET_PREFIX, local) for p in frames] for scene, frames in frame_dict.items()}


def co3dv2(frame_dict: dict, data_root: Path) -> dict:
    root = data_root / "co3dv2"
    category_of = {}
    for category in sorted(os.listdir(root)):
        if (root / category).is_dir():
            for sequence in os.listdir(root / category):
                category_of.setdefault(sequence, category)
    out = {}
    for sequence in frame_dict:
        images = root / category_of[sequence] / sequence / "images"
        out[sequence] = sorted(str(images / name) for name in os.listdir(images) if name.endswith(".jpg"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-root", type=Path, required=True, help="folder with the paper *_frame_dict.json files")
    parser.add_argument("--data-root", type=Path, required=True, help="folder holding co3dv2/ and mvimgnet/")
    parser.add_argument("--out", type=Path, default=None, help="default: --split-root")
    args = parser.parse_args()
    out = args.out or args.split_root
    out.mkdir(parents=True, exist_ok=True)
    for dataset, convert in (("mvimgnet", mvimgnet), ("co3dv2", co3dv2)):
        for phase in ("train", "test"):
            source = json.loads((args.split_root / f"{dataset}_{phase}_frame_dict.json").read_text())
            target = out / f"{dataset}_{phase}_raw_frame_dict.json"
            target.write_text(json.dumps(convert(source, args.data_root)))
            print(f"wrote {target} ({len(source)} scenes)")


if __name__ == "__main__":
    main()
