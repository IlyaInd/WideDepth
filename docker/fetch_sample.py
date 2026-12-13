"""Download a small, documented subset of the two WideDepth Hugging Face releases.

The full benchmark is about 72 GB (101 scenes x ~0.7 GB) and the training
release is larger still, so the demo fetches only the files it needs:

* benchmark: the six scenes of the upstream quickstart pool, configuration
  120FOV/65mm, the five ``pano_crop`` files per scene (~8 MB per scene), plus
  the 195FOV/65mm ``fisheye`` RGB + depth and the 120FOV/20mm ``pano_crop``
  CENTER RGB + depth + disparity and RIGHT RGB of the first scene;
* train: the six samples of the upstream quickstart pool, the five modality
  PNGs per sample.

About 140 MB in total (benchmark ~55 MB, train ~87 MB).

Usage: python fetch_sample.py <destination directory>
Creates <destination>/benchmark and <destination>/train.
"""

import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

BENCHMARK_SCENES = (
    "005_059_090",
    "020_065_180",
    "035_073_180",
    "050_077_180",
    "065_082_000",
    "100_093_180",
)
# Dataset revisions the demo was verified against (override with
# WIDEDEPTH_BENCHMARK_REVISION / WIDEDEPTH_TRAIN_REVISION, e.g. "main").
BENCHMARK_REVISION = "9077081d199d1e397a05220dd4dd270dad14c66d"
TRAIN_REVISION = "0fddfc6de2c1fc096ed9249fba969823fff96eaa"
TRAIN_SAMPLES = ("04784", "05695", "05756", "11369", "11775", "11896")
PANO_CROP_FILES = (
    "CENTER/pano_crop.png",
    "CENTER/depth/pano_crop.png",
    "CENTER/disparity/pano_crop.png",
    "DOWN/pano_crop.png",
    "RIGHT/pano_crop.png",
)
TRAIN_FOLDERS = (
    "equirect_up",
    "equirect_down_virt",
    "disp_equirect",
    "left_fisheye",
    "depth_fisheye",
)


def benchmark_patterns():
    patterns = [
        f"{scene}/120FOV/65mm/{name}"
        for scene in BENCHMARK_SCENES
        for name in PANO_CROP_FILES
    ]
    first = BENCHMARK_SCENES[0]
    patterns += [
        f"{first}/195FOV/65mm/CENTER/fisheye.png",
        f"{first}/195FOV/65mm/CENTER/depth/fisheye.png",
    ]
    patterns += [
        f"{first}/120FOV/20mm/{name}"
        for name in PANO_CROP_FILES
        if not name.startswith("DOWN/")
    ]
    return patterns


def train_patterns():
    return [
        f"{folder}/{sample}.png"
        for folder in TRAIN_FOLDERS
        for sample in TRAIN_SAMPLES
    ]


def fetch(destination):
    destination = Path(destination)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    roots = {}
    for name, repo_id, revision, patterns in (
        ("benchmark", "IlyaInd/WideDepth",
         os.environ.get("WIDEDEPTH_BENCHMARK_REVISION", BENCHMARK_REVISION),
         benchmark_patterns()),
        ("train", "IlyaInd/WideDepth-train",
         os.environ.get("WIDEDEPTH_TRAIN_REVISION", TRAIN_REVISION),
         train_patterns()),
    ):
        root = destination / name
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=patterns,
            local_dir=root,
            max_workers=4,
        )
        missing = [pattern for pattern in patterns if not (root / pattern).is_file()]
        if missing:
            raise FileNotFoundError(f"{repo_id}: missing after download: {missing}")
        roots[name] = root
        print(f"[fetch] {repo_id}: {len(patterns)} files in {root}", flush=True)
    return roots


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    fetch(sys.argv[1])
