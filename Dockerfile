# Headless demo image for WideDepth (ICRA 2026): NumPy/OpenCV loaders for the
# WideDepth fisheye depth benchmark and outdoor training release.
#
# The repository ships only dataset loaders and a quickstart notebook (no
# networks, no training, no evaluation script). The demo downloads a small
# documented subset of both Hugging Face datasets (~140 MB, see
# docker/fetch_sample.py), loads all six public tasks, checks the array
# contracts and the depth/disparity geometry, scores two non-learned
# depth-completion baselines with standard depth metrics, and executes the
# upstream quickstart notebook headlessly. CPU only; no GPU needed.
#
# Build (from the repository root):
#   docker build -t osrr/ilyaind__widedepth:demo .
#
# Run (prints "[demo] RESULT: PASS|FAIL", exit code 0|1):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#     --name osrr_widedepth osrr/ilyaind__widedepth:demo
#
# Keep the download between runs by mounting a cache directory:
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#     -v "$PWD/widedepth_data:/data" -e WIDEDEPTH_DATA=/data \
#     --name osrr_widedepth osrr/ilyaind__widedepth:demo
# (the mounted directory must be writable by UID 1000)
#
# Options (environment variables): WIDEDEPTH_DATA (download directory,
# default: a temporary directory), WIDEDEPTH_OUTPUT (where the executed
# notebook is written, default: a temporary directory), DEMO_NOTEBOOK=0 to
# skip the notebook step.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /opt/widedepth

COPY requirements.txt ./
RUN pip install -r requirements.txt \
        "scipy>=1.11,<2" \
        "nbclient>=0.10,<1" \
        "nbformat>=5.9,<6" \
        "ipykernel>=6,<8"

COPY widedepth ./widedepth
COPY notebooks ./notebooks
COPY docker ./docker

RUN useradd --create-home --uid 1000 widedepth && \
    chown -R widedepth:widedepth /opt/widedepth
USER widedepth
ENV HOME=/home/widedepth \
    HF_HOME=/home/widedepth/.cache/huggingface

CMD ["python", "docker/run_demo.py"]
