---
venue: ICRA
year: 2026
repo: IlyaInd__widedepth
url: https://github.com/IlyaInd/widedepth
commit: 309704e
paper: "WideDepth: Millimeter-Accurate Benchmark for Fisheye Depth Estimation"
languages: Python, Jupyter Notebook
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_sample.py, docker/run_demo.py
base_image: python:3.11-slim
gpu_required: "no"
data: downloaded subset of the Hugging Face WideDepth benchmark and WideDepth-train releases (~140 MB, 66 PNGs, revisions pinned)
demo: loads all six public loader tasks on 6 benchmark scenes + 6 train samples, checks array contracts and depth/disparity geometry, scores two non-learned depth-completion baselines, executes the upstream quickstart notebook
run_command: docker build -t osrr/ilyaind__widedepth:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_widedepth osrr/ilyaind__widedepth:demo
result: partial
result_detail: 40/40 checks pass (6 loader tasks, f*B = 40.06 +- 0.30 px*m over 6 scenes, 20/65 mm disparity ratio 0.316 vs 0.308, NN completion AbsRel 0.055 vs median 0.429, quickstart notebook 3 figures), RESULT PASS in 58 s; repo has no evaluation code or networks, so the paper's benchmark tables are not reproduced
fixes: none needed in upstream code; added a pinned-revision subset downloader (full benchmark ~72 GB); notebook run headlessly via nbclient with its WIDEDEPTH_*_ROOT overrides
image_size: 719 MB
build_minutes: 1
work_minutes: 45
date: "2026-12-13"
---

## Summary

WideDepth is a fisheye depth-estimation benchmark (indoor scenes with millimetre-accurate dense depth and disparity for several FOVs, projections and stereo baselines) plus an outdoor training set. The public code repository contains only NumPy/OpenCV dataset loaders for the two Hugging Face releases and a quickstart notebook: no depth networks, no training, no evaluation script or metrics. The Docker demo downloads a documented ~140 MB subset, exercises every loader task, checks that the released ground truth is geometrically consistent, scores two trivial non-learned depth-completion baselines with standard metrics, and runs the upstream notebook headlessly. Everything the repository ships works; the result is `partial` because the paper's benchmark evaluation of depth networks is not in the repository and was not reproduced.

## Repository

- `widedepth/benchmark.py`: `WideDepthBenchmarkDataset` (tasks `mono`, `depth_completion`, `stereo_vertical`, `stereo_horizontal`; FOV 120/140/165/195; baseline 20/65/120/200/300 mm; `fisheye`, `pano`, `pano_crop`, plus `pinhole`, `pinhole_crop` at 120 deg).
- `widedepth/train.py`: `WideDepthTrainDataset` (tasks `stereo`, `sparse_depth`).
- `notebooks/widedepth_quickstart.ipynb`: downloads 10 PNGs and shows all six tasks.
- `requirements.txt`: numpy, opencv-python-headless, matplotlib, huggingface-hub. No license file yet (README: all rights reserved until one is chosen); the training dataset is CC BY-NC 4.0.
- Datasets: `IlyaInd/WideDepth` has 101 scenes of ~0.7 GB each (~72 GB in total), so only a subset was used; `IlyaInd/WideDepth-train` has 60,000 files.

## Steps

1. Read README, both loaders and the notebook. Triage: pure Python, no DL framework, no training code, so not `skipped_nn`. The paper benchmarks depth networks, but the repo has no evaluation code or model wrappers, so no pretrained inference was run (no GPU used; `nvidia-smi` at the start showed 29 C, 0 %, 110 MiB used, but no GPU container was started).
2. Probed the Hugging Face API: both datasets public and not gated; benchmark tree has 101 scene folders; one scene is 716,900,592 bytes. Chose the six scenes of the notebook's own pool at 120FOV/65mm `pano_crop` (5 files each), plus scene 005_059_090 at 195FOV fisheye (RGB + depth) and at 120FOV/20mm (CENTER RGB, depth, disparity, RIGHT RGB), and the six train samples of the notebook's pool (5 modalities each). Download ~1 min.
3. Wrote `Dockerfile` (`python:3.11-slim`, upstream requirements + scipy, nbclient, nbformat, ipykernel; non-root user `widedepth`; `HF_HUB_DISABLE_XET=1`), `docker/fetch_sample.py` (subset via `snapshot_download(allow_patterns=...)`, dataset revisions pinned to `9077081d` / `0fddfc6d`), and `docker/run_demo.py`.
4. Exploration found: disparity x depth is nearly constant (~40 px*m, i.e. f ~ 616 px at B = 65 mm) with ~3 % median deviation on `pano_crop`; `stereo_vertical` and `stereo_horizontal` return the very same `CENTER/disparity` map (the loader reads one disparity file per configuration for both directions).
5. First full run: the 20 mm baseline check raised `FileNotFoundError: No complete WideDepth benchmark samples found for task='stereo_horizontal' ... baseline_mm=20` because the stereo task also needs `RIGHT/pano_crop.png`; added it to the download list and silenced the expected `RuntimeWarning` for the five scenes not downloaded at 20 mm.
6. Notebook: first executed with `jupyter nbconvert` via `subprocess` (worked, 3 figures); replaced by in-process `nbclient` to avoid subprocess (Bandit B404/B603). Pinned dataset revisions (Bandit B615). `pyflakes` and `bandit -r docker/` are clean.
7. All containers were run with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` (CPU only), except one one-second `whoami` check of the image user that omitted `--cpus=3`. The final run started from an empty temporary data directory (fresh download).

## Result

Final run (fresh download, `--cpus=3`, CPU only), 40 `ok` lines, excerpt:

```
[fetch] IlyaInd/WideDepth: 36 files in /tmp/widedepth_data_7bt9tc7l/benchmark
[fetch] IlyaInd/WideDepth-train: 30 files in /tmp/widedepth_data_7bt9tc7l/train
[demo] ok   benchmark/mono: 6 scenes (120FOV, 65mm, pano_crop)
[demo] ok   benchmark/mono/depth [m]: float32 (672, 1280), valid 74.71%, range [0.682, 27.551]
[demo] ok   benchmark/depth_completion: sparse input keeps 0.992% of valid depth (ratio 1 %), equals dense GT there, deterministic per seed
[demo] ok   benchmark/stereo_vertical/disparity [px]: float32 (672, 1280), valid 74.71%, range [1.530, 56.460]
[demo] ok   benchmark/mono 195FOV fisheye: 1 scene, 5 incomplete scenes skipped with a RuntimeWarning
[demo] ok   benchmark/mono 195FOV fisheye/depth [m]: float32 (1152, 2048), valid 91.51%, range [0.479, 27.568]
[demo] ok   unsupported request rejected (benchmark fisheye stereo)
[demo] ok   train/stereo/disparity [px]: float32 (2048, 4096), valid 0.28%, range [1.020, 19.730]
[demo] ok   train/stereo crop_equirect + rotate_ccw: (2112, 1216, 3)
[demo] ok   train/sparse_depth/sparse_depth [m]: float32 (1080, 1920), valid 1.00%, range [1.667, 31.330]
[demo] ok   geometry 005_059_090 65mm: disparity*depth = 39.54 px*m, median deviation 3.12%
[demo] ok   geometry: f*B constant across scenes, 40.06 +- 0.30 px*m (implied f = 616 px)
[demo] ok   geometry 005_059_090: disparity scale 20mm/65mm = 0.3156 (expected 0.3077)
[demo] depth completion (1 % sparse input), pixels not given as input:
[demo]   scene        method    AbsRel  RMSE[m]  d<1.25
[demo]   MEAN         median    0.4291   2.5144  0.3429
[demo]   MEAN         nearest   0.0553   0.8857  0.9420
[demo] ok   depth completion: nearest-neighbour fill beats the global-median baseline
[demo] ok   quickstart notebook executed in 6 s, 3 figures, output /tmp/widedepth_nb_esfs0zlm/widedepth_quickstart.executed.ipynb
[demo] 0 failed checks, 58 s
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/IlyaInd__widedepth.git
cd IlyaInd__widedepth
docker build -t osrr/ilyaind__widedepth:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_widedepth osrr/ilyaind__widedepth:demo
# keep the ~140 MB download and the executed notebook (directory writable by UID 1000):
mkdir -p <data> && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data \
  -e WIDEDEPTH_DATA=/data -e WIDEDEPTH_OUTPUT=/data/out --name osrr_widedepth osrr/ilyaind__widedepth:demo
```

`-e NVIDIA_VISIBLE_DEVICES=void` only matters on hosts whose default Docker runtime is `nvidia`. No GPU is needed.

## Limitations / notes

- The repository provides loaders only. The paper's benchmark results (depth networks evaluated on the fisheye/panorama configurations) cannot be reproduced from it: there is no evaluation code, metric definition or model wrapper. The depth-completion metrics above come from two trivial non-learned baselines written for the demo and are not paper numbers.
- Subset only: 6 of 101 benchmark scenes at one configuration (120FOV/65mm `pano_crop`), one scene at 195FOV fisheye and at 20 mm, 6 train samples. The full benchmark is ~72 GB.
- `stereo_vertical` and `stereo_horizontal` return the same disparity map (`CENTER/disparity/<type>.png`); the release stores one disparity per configuration, so this is presumably intended (same baseline in both directions), but the README does not say it.
- The 20/65 mm disparity ratio is 0.316 vs. the ideal 0.308 (2.6 % off) on `pano_crop`, where the projection is not pinhole; disparity is quantized at 0.01 px.
- Dataset revisions are pinned in `docker/fetch_sample.py`; set `WIDEDEPTH_BENCHMARK_REVISION=main` / `WIDEDEPTH_TRAIN_REVISION=main` to follow the latest release.
- The code has no license yet ("all rights reserved" per the README).
