# 3DGS CUDA 13 — MP4 to `.ply` Pipeline

Automated pipeline for turning `.MP4` video clips into 3D Gaussian Splatting (`.ply`) point clouds using `ffmpeg`, COLMAP, OpenCV frame downsampling, and `gaussian-splatting` on CUDA 13.

## Repository Layout

```text
3dgs-cuda13/
├── README.md
├── .gitignore
├── run_3dgs.sh          # Main end-to-end runner
├── data/               # Drop source .MP4 files here
├── jobs/               # Generated frames, COLMAP reconstructions, resized images, and .ply outputs
└── gaussian-splatting/ # CUDA 13 Gaussian Splatting codebase

Prerequisites & Environment
run_3dgs.sh expects:
    ffmpeg, colmap, and nvidia-smi available in PATH
    CUDA 13 activation script at /home/inuth/aiunika/env/activate-cuda13.sh
    Python environment with torch (CUDA 13), opencv-python (cv2), and pycolmap at /home/inuth/aiunika/env/3dgs-env/bin/python

Quick Start (Drop Video & Run)
1. Place one or more .MP4 files in data/:
cp /path/to/video.MP4 /home/inuth/aiunika/ws/3dgs-cuda13/data/
2. Run the pipeline (picks the first .MP4 in data/ if --video is omitted):
/home/inuth/aiunika/ws/3dgs-cuda13/run_3dgs.sh
3. Find generated .ply files under jobs/<video_stem>_fps<fps>_r<scale>/output/point_cloud/, then inspect them in a viewer such as SuperSplat.

CLI Options
./run_3dgs.sh [options]
--video <path> — Specific .MP4 file to process (defaults to the first *.mp4 / *.MP4 in data/)
--fps <num> — Frame extraction rate passed to ffmpeg (default: 3)
--scale / -r <num> — Image downscale factor (1, 2, 4, 8); generates images_<scale>/ via OpenCV instead of relying on ImageMagick (magick)
--profile <auto|4060|4090> — Hardware profile (default: auto, detecting GPU VRAM via nvidia-smi)
--densify-until <iter> — Iteration cutoff for densification (default: 12000 on 4060, 15000 on 4090)
--colmap-only — Stop after COLMAP reconstruction, best sub-model selection, and image resizing without starting train.py

```
