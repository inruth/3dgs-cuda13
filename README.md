# 3DGS CUDA 13: MP4 to `.ply` pipeline

Turns an `.mp4` video into a 3D Gaussian Splatting `.ply`, using `ffmpeg`, COLMAP and
[gaussian-splatting](gaussian-splatting/) on CUDA 13.

```text
video.mp4 → frames (optionally sharpest-of-N) → COLMAP features → matching → sparse model
          → undistort → train.py → point_cloud.ply
```

## Repository layout

```text
3dgs-cuda13/
├── run_3dgs.sh          # end-to-end runner
├── presets/             # per-camera settings (phone, gopro-wide, drone, ...)
├── data/                # put .mp4 files here (not tracked by git)
├── jobs/                # one folder per run (not tracked by git)
└── gaussian-splatting/  # Inria 3DGS code, built for CUDA 13
```

## Setup

Needs `ffmpeg`, `colmap` (with CUDA) and `nvidia-smi` on `PATH`.

```bash
python -m venv ~/aiunika/env/3dgs-env
~/aiunika/env/3dgs-env/bin/pip install -r requirements.txt
~/aiunika/env/3dgs-env/bin/pip install --no-build-isolation \
  gaussian-splatting/submodules/diff-gaussian-rasterization \
  gaussian-splatting/submodules/simple-knn \
  gaussian-splatting/submodules/fused-ssim
```

The script looks for the Python environment and the CUDA activation script in these places.
Set the variables to use other locations:

| Variable | Default |
|---|---|
| `PYTHON_BIN` | `$HOME/aiunika/env/3dgs-env/bin/python` |
| `CUDA_ENV_SCRIPT` | `$HOME/aiunika/env/activate-cuda13.sh` (skipped if missing) |

## Quick start

```bash
cp /path/to/video.mp4 data/
./run_3dgs.sh --preset phone
```

The result is in `jobs/<name>/output/point_cloud/iteration_30000/point_cloud.ply`.
Open it in a viewer such as SuperSplat.

Each job folder also has:

- `settings.txt`: every setting the run used, the git commit, and how many frames COLMAP registered;
- `run.log`: the full console output.

An existing job folder is never overwritten unless you pass `--force`. Use `--name` to keep several
runs of the same video.

## Settings

Later sources override earlier ones: **built-in defaults < `--preset` < command-line flags**.
For example, `--preset gopro-wide --fps 5` uses the GoPro preset but with 5 fps.

### Presets

| Preset | Camera model | fps | Sharp-pick | Matcher |
|---|---|---|---|---|
| `phone` | OPENCV | 3 | 3 | auto |
| `gopro-linear` | OPENCV | 3 | 3 | auto |
| `gopro-wide` | OPENCV_FISHEYE | 3 | 3 | auto |
| `drone` | OPENCV | 2 | 2 | exhaustive |

These are starting points. When you find settings that work for a camera, put them in its preset
file (plain `KEY="value"` lines).

### Options

| Flag | Default | What it does |
|---|---|---|
| `--video <path>` | first `.mp4` in `data/` | input video |
| `--preset <name>` | none | load `presets/<name>.conf` |
| `--name <name>` | `<video>_fps<fps>_r<scale>` | job folder name |
| `--force` | off | overwrite an existing job folder |
| `--fps <n>` | 3 | frames kept per second of video |
| `--sharp-pick <n>` | 1 (off) | extract `fps × n` frames, keep the sharpest of each `n` |
| `--camera <model>` | OPENCV | COLMAP camera model; `OPENCV_FISHEYE` for wide-angle lenses |
| `--matcher <m>` | auto | `exhaustive` ≤ 300 frames, else `sequential` |
| `--overlap <n>` | 20 | neighbouring frames matched in sequential mode |
| `--no-gpu` | off | COLMAP on CPU |
| `--scale`, `-r <n>` | 4 (8 GB GPU) / 2 (24 GB) | image downscale during training |
| `--profile <p>` | auto | `4060` or `4090`, from GPU memory |
| `--densify-until <it>` | 12000 / 15000 | stop adding Gaussians after this iteration |
| `--iterations <n>` | 30000 | training length |
| `--colmap-only` | off | stop before training |

### Choosing a matcher

- **exhaustive** compares every frame with every other frame. It finds loop closures
  (coming back to the same place) but the time grows with the square of the frame count.
- **sequential** compares each frame only with its next `--overlap` frames. It is fast for long
  videos, but a walk that returns to its start may not close the loop.

## Limitations

- **360° / equirectangular video is not supported.** COLMAP and 3DGS need pinhole images, so
  panoramas must first be split into perspective views (see the `feat/theta-lidar-dataset` branch).
- One camera per video: all frames share the same intrinsics.
- If COLMAP splits the video into several models, only the largest one is trained.
  `settings.txt` records how many models there were.

## License

`gaussian-splatting/` is Inria/MPII code licensed for **non-commercial research and evaluation only**
(see [gaussian-splatting/LICENSE.md](gaussian-splatting/LICENSE.md)). Commercial use needs a
different implementation, for example [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0).
