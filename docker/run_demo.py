"""Headless WideDepth demo: loaders, benchmark geometry, baselines, notebook.

Steps
1. Download a small documented subset of both Hugging Face releases
   (docker/fetch_sample.py) into $WIDEDEPTH_DATA (default: a temporary dir).
2. Load every public task of both loaders and check the documented array
   contracts (dtypes, shapes, units, valid masks, rejected configurations).
3. Check benchmark geometry: disparity x depth is nearly constant per
   configuration (d = f * B / Z) and scales with the stereo baseline
   (20 mm vs 65 mm).
4. Score two non-learned depth-completion baselines on the benchmark
   ``depth_completion`` task (1 % simulated sparse input) with AbsRel, RMSE
   and delta<1.25: the global median of the sparse points and a
   nearest-neighbour fill. The fill must beat the median.
5. Execute the upstream quickstart notebook headlessly (nbclient) on the
   same data.

Prints "[demo] RESULT: PASS" and exits 0 when every check passes.
"""

import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import nbformat
import numpy as np
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_sample import BENCHMARK_SCENES, TRAIN_SAMPLES, fetch  # noqa: E402
from widedepth import WideDepthBenchmarkDataset, WideDepthTrainDataset  # noqa: E402

FAILURES = []


def check(condition, message):
    status = "ok  " if condition else "FAIL"
    print(f"[demo] {status} {message}", flush=True)
    if not condition:
        FAILURES.append(message)


def check_rgb(name, image):
    check(
        image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3,
        f"{name}: RGB uint8 HWC {image.shape}",
    )


def check_target(name, values, valid_mask, low, high):
    valid = values[valid_mask]
    ok = (
        values.dtype == np.float32
        and valid_mask.dtype == bool
        and valid_mask.shape == values.shape
        and np.array_equal(valid_mask, values > 0)
        and valid.size > 0
        and low <= float(valid.min())
        and float(valid.max()) <= high
    )
    value_range = f"[{valid.min():.3f}, {valid.max():.3f}]" if valid.size else "[]"
    check(ok, f"{name}: float32 {values.shape}, valid {valid_mask.mean():.2%}, "
              f"range {value_range}")


def expect_value_error(factory, label):
    try:
        factory()
        rejected = False
    except ValueError:
        rejected = True
    check(rejected, f"unsupported request rejected ({label})")


def benchmark_contracts(root):
    datasets = {}
    for task in ("mono", "depth_completion", "stereo_vertical", "stereo_horizontal"):
        dataset = WideDepthBenchmarkDataset(root, task=task, fov=120, baseline_mm=65)
        datasets[task] = dataset
        check(
            len(dataset) == len(BENCHMARK_SCENES) and not dataset.skipped_scenes,
            f"benchmark/{task}: {len(dataset)} scenes (120FOV, 65mm, pano_crop)",
        )
        sample = dataset[0]
        if task in ("stereo_vertical", "stereo_horizontal"):
            check_rgb(f"benchmark/{task}/left_image", sample["left_image"])
            check_rgb(f"benchmark/{task}/right_image", sample["right_image"])
            check_target(f"benchmark/{task}/disparity [px]", sample["disparity"],
                         sample["valid_mask"], 0.0, 1000.0)
        else:
            check_rgb(f"benchmark/{task}/image", sample["image"])
            check_target(f"benchmark/{task}/depth [m]", sample["depth"],
                         sample["valid_mask"], 0.05, 100.0)
        if task == "depth_completion":
            sparse = sample["sparse_depth"]
            kept = (sparse > 0).sum() / sample["valid_mask"].sum()
            agrees = np.array_equal(sparse[sparse > 0], sample["depth"][sparse > 0])
            again = dataset[0]["sparse_depth"]
            check(
                0.005 < kept < 0.015 and agrees and np.array_equal(sparse, again),
                f"benchmark/depth_completion: sparse input keeps {kept:.3%} of valid "
                "depth (ratio 1 %), equals dense GT there, deterministic per seed",
            )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fisheye = WideDepthBenchmarkDataset(root, task="mono", image_type="fisheye",
                                            fov=195, baseline_mm=65)
    sample = fisheye[0]
    check(
        len(fisheye) == 1 and len(fisheye.skipped_scenes) == len(BENCHMARK_SCENES) - 1
        and any(issubclass(w.category, RuntimeWarning) for w in caught),
        f"benchmark/mono 195FOV fisheye: {len(fisheye)} scene, "
        f"{len(fisheye.skipped_scenes)} incomplete scenes skipped with a RuntimeWarning",
    )
    check_rgb("benchmark/mono 195FOV fisheye/image", sample["image"])
    check_target("benchmark/mono 195FOV fisheye/depth [m]", sample["depth"],
                 sample["valid_mask"], 0.05, 100.0)

    expect_value_error(lambda: WideDepthBenchmarkDataset(
        root, task="stereo_horizontal", image_type="fisheye"), "benchmark fisheye stereo")
    expect_value_error(lambda: WideDepthBenchmarkDataset(
        root, task="mono", image_type="pinhole", fov=195), "benchmark pinhole at 195FOV")
    expect_value_error(lambda: WideDepthBenchmarkDataset(
        root, task="mono", baseline_mm=50), "benchmark baseline 50 mm")
    return datasets


def train_contracts(root):
    stereo = WideDepthTrainDataset(root, task="stereo")
    sparse = WideDepthTrainDataset(root, task="sparse_depth")
    for task, dataset in (("stereo", stereo), ("sparse_depth", sparse)):
        check(
            dataset.sample_ids == TRAIN_SAMPLES and not dataset.unmatched_files,
            f"train/{task}: {len(dataset)} synchronized samples",
        )
    sample = stereo[0]
    check_rgb("train/stereo/left_image", sample["left_image"])
    check_rgb("train/stereo/right_image", sample["right_image"])
    check_target("train/stereo/disparity [px]", sample["disparity"],
                 sample["valid_mask"], 0.0, 1000.0)
    cropped = WideDepthTrainDataset(root, task="stereo", crop_equirect=True,
                                    rotate_ccw=True)[0]
    check(cropped["left_image"].shape == (2112, 1216, 3)
          and cropped["disparity"].shape == (2112, 1216),
          f"train/stereo crop_equirect + rotate_ccw: {cropped['left_image'].shape}")
    sample = sparse[0]
    check_rgb("train/sparse_depth/image", sample["image"])
    check_target("train/sparse_depth/sparse_depth [m]", sample["sparse_depth"],
                 sample["valid_mask"], 0.05, 300.0)
    expect_value_error(lambda: WideDepthTrainDataset(
        root, task="sparse_depth", crop_equirect=True), "train crop for sparse_depth")


def disparity_depth_constant(depth, disparity):
    both = (depth > 0) & (disparity > 0)
    product = depth[both] * disparity[both]
    constant = float(np.median(product))
    spread = float(np.median(np.abs(product / constant - 1.0)))
    return constant, spread


def benchmark_geometry(root, datasets):
    mono = datasets["mono"]
    stereo = datasets["stereo_horizontal"]
    constants = []
    for index, scene in enumerate(mono.scene_ids):
        constant, spread = disparity_depth_constant(mono[index]["depth"],
                                                    stereo[index]["disparity"])
        constants.append(constant)
        check(spread < 0.10,
              f"geometry {scene} 65mm: disparity*depth = {constant:.2f} px*m, "
              f"median deviation {spread:.2%}")
    constants = np.array(constants)
    check(float(constants.std() / constants.mean()) < 0.05,
          f"geometry: f*B constant across scenes, {constants.mean():.2f} +- "
          f"{constants.std():.2f} px*m (implied f = {constants.mean() / 0.065:.0f} px)")

    first = BENCHMARK_SCENES[0]
    with warnings.catch_warnings():
        # Only the first scene is downloaded at 20 mm; the others are skipped.
        warnings.simplefilter("ignore", RuntimeWarning)
        narrow_mono = WideDepthBenchmarkDataset(root, task="mono", baseline_mm=20)
        narrow_stereo = WideDepthBenchmarkDataset(root, task="stereo_horizontal",
                                                  baseline_mm=20)
    narrow, _ = disparity_depth_constant(narrow_mono[0]["depth"],
                                         narrow_stereo[0]["disparity"])
    ratio = narrow / constants[0]
    check(abs(ratio / (20.0 / 65.0) - 1.0) < 0.05,
          f"geometry {first}: disparity scale 20mm/65mm = {ratio:.4f} "
          f"(expected {20.0 / 65.0:.4f})")


def depth_metrics(prediction, target, mask):
    pred = prediction[mask].astype(np.float64)
    gt = target[mask].astype(np.float64)
    abs_rel = float(np.mean(np.abs(pred - gt) / gt))
    rmse = float(np.sqrt(np.mean((pred - gt) ** 2)))
    ratio = np.maximum(pred / gt, gt / pred)
    delta1 = float(np.mean(ratio < 1.25))
    return abs_rel, rmse, delta1


def completion_baselines(datasets):
    dataset = datasets["depth_completion"]
    scores = {"median": [], "nearest": []}
    print("[demo] depth completion (1 % sparse input), pixels not given as input:")
    print(f"[demo]   {'scene':12s} {'method':8s} {'AbsRel':>7s} {'RMSE[m]':>8s} "
          f"{'d<1.25':>7s}")
    for index, scene in enumerate(dataset.scene_ids):
        sample = dataset[index]
        sparse, depth, mask = sample["sparse_depth"], sample["depth"], sample["valid_mask"]
        known = sparse > 0
        median = np.full_like(depth, np.median(sparse[known]))
        _, (rows, cols) = ndimage.distance_transform_edt(~known, return_indices=True)
        nearest = sparse[rows, cols]
        evaluate = mask & ~known
        for name, prediction in (("median", median), ("nearest", nearest)):
            metrics = depth_metrics(prediction, depth, evaluate)
            scores[name].append(metrics)
            print(f"[demo]   {scene:12s} {name:8s} {metrics[0]:7.4f} {metrics[1]:8.4f} "
                  f"{metrics[2]:7.4f}")
    mean = {name: np.mean(values, axis=0) for name, values in scores.items()}
    for name, (abs_rel, rmse, delta1) in mean.items():
        print(f"[demo]   {'MEAN':12s} {name:8s} {abs_rel:7.4f} {rmse:8.4f} {delta1:7.4f}")
    check(mean["nearest"][0] < mean["median"][0] and mean["nearest"][2] > mean["median"][2],
          "depth completion: nearest-neighbour fill beats the global-median baseline")


def run_notebook(benchmark_root, train_root):
    if os.environ.get("DEMO_NOTEBOOK", "1") == "0":
        print("[demo] notebook step skipped (DEMO_NOTEBOOK=0)")
        return
    output_dir = Path(os.environ.get("WIDEDEPTH_OUTPUT")
                      or tempfile.mkdtemp(prefix="widedepth_nb_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    # The notebook reads these overrides instead of downloading its own sample.
    os.environ["WIDEDEPTH_BENCHMARK_ROOT"] = str(benchmark_root)
    os.environ["WIDEDEPTH_TRAIN_ROOT"] = str(train_root)
    os.environ["MPLBACKEND"] = "Agg"
    notebook_dir = REPO_ROOT / "notebooks"
    notebook = nbformat.read(notebook_dir / "widedepth_quickstart.ipynb", as_version=4)
    executed = output_dir / "widedepth_quickstart.executed.ipynb"
    start = time.time()
    error = None
    try:
        NotebookClient(notebook, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(notebook_dir)}}).execute()
    except (CellExecutionError, CellTimeoutError, DeadKernelError) as exc:
        error = exc
        print(f"[demo] notebook error: {type(exc).__name__}: {str(exc)[-2000:]}")
    nbformat.write(notebook, executed)
    figures = sum(
        "image/png" in output.get("data", {})
        for cell in notebook.cells
        for output in cell.get("outputs", [])
    )
    check(error is None and figures >= 3,
          f"quickstart notebook executed in {time.time() - start:.0f} s, "
          f"{figures} figures, output {executed}")


def main():
    start = time.time()
    data_dir = Path(os.environ.get("WIDEDEPTH_DATA")
                    or tempfile.mkdtemp(prefix="widedepth_data_"))
    print(f"[demo] data directory: {data_dir}", flush=True)
    roots = fetch(data_dir)
    datasets = benchmark_contracts(roots["benchmark"])
    train_contracts(roots["train"])
    benchmark_geometry(roots["benchmark"], datasets)
    completion_baselines(datasets)
    run_notebook(roots["benchmark"], roots["train"])
    print(f"[demo] {len(FAILURES)} failed checks, {time.time() - start:.0f} s")
    print(f"[demo] RESULT: {'PASS' if not FAILURES else 'FAIL'}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
