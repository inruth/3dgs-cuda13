#!/usr/bin/env bash
# MP4 -> COLMAP -> 3D Gaussian Splatting (.ply)
#
# Settings are applied in this order (later wins):
#   built-in defaults  <  --preset presets/<name>.conf  <  command-line flags
# Every run writes the settings it actually used to <job>/settings.txt.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GS_DIR="${REPO_ROOT}/gaussian-splatting"
DATA_DIR="${REPO_ROOT}/data"
JOBS_DIR="${REPO_ROOT}/jobs"
PRESETS_DIR="${REPO_ROOT}/presets"

# Machine-specific paths: override with environment variables.
CUDA_ENV_SCRIPT="${CUDA_ENV_SCRIPT:-$HOME/aiunika/env/activate-cuda13.sh}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/aiunika/env/3dgs-env/bin/python}"

usage() {
  cat <<'EOF'
Usage: ./run_3dgs.sh [options]

Input
  --video <path>          .mp4 to process (default: first *.mp4 in data/)
  --preset <name>         load presets/<name>.conf (see presets/)
  --name <name>           job folder name (default: <video>_fps<fps>_r<scale>)
  --force                 overwrite an existing job folder

Frames
  --fps <num>             frames per second kept from the video (default 3)
  --sharp-pick <n>        extract fps*n frames, keep the sharpest of each n
                          consecutive ones (default 1 = off; 3 is a good start)

COLMAP
  --camera <model>        COLMAP camera model (default OPENCV;
                          use OPENCV_FISHEYE for GoPro wide/SuperView)
  --matcher <m>           auto | sequential | exhaustive (default auto:
                          exhaustive up to 300 frames, sequential above)
  --overlap <n>           neighbours matched per frame in sequential mode (default 20)
  --no-gpu                run COLMAP feature extraction/matching on CPU

Training
  --scale, -r <n>         image downscale for training: 1, 2, 4, 8
  --profile <p>           auto | 4060 | 4090 (default auto, from GPU VRAM)
  --densify-until <iter>  densification cutoff (default 12000 / 15000 on 4090)
  --iterations <n>        training iterations (default 30000)
  --colmap-only           stop after COLMAP, before training

  -h, --help              show this help
EOF
}

# ---------- defaults ----------
VIDEO=""
PRESET=""
JOB_NAME=""
FORCE="0"
FPS="3"
SHARP_PICK="1"
CAMERA="OPENCV"
MATCHER="auto"
OVERLAP="20"
USE_GPU="1"
SCALE=""
PROFILE="auto"
DENSIFY_UNTIL=""
ITERATIONS="30000"
COLMAP_ONLY="0"

# ---------- pass 1: find the preset, so flags can override it ----------
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--preset" ]]; then
    PRESET="${ARGS[$((i + 1))]:-}"
  fi
done
if [[ -n "$PRESET" ]]; then
  PRESET_FILE="${PRESETS_DIR}/${PRESET}.conf"
  [[ -f "$PRESET_FILE" ]] || { echo "Unknown preset '$PRESET'. Available: $(ls "$PRESETS_DIR" | sed 's/\.conf$//' | tr '\n' ' ')" >&2; exit 1; }
  # shellcheck source=/dev/null
  source "$PRESET_FILE"
fi

# ---------- pass 2: command-line flags ----------
need_value() { [[ $# -ge 2 && -n "$2" ]] || { echo "Option $1 needs a value" >&2; exit 1; }; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --video)         need_value "$@"; VIDEO="$2"; shift 2 ;;
    --preset)        need_value "$@"; shift 2 ;;   # already loaded above
    --name)          need_value "$@"; JOB_NAME="$2"; shift 2 ;;
    --force)         FORCE="1"; shift ;;
    --fps)           need_value "$@"; FPS="$2"; shift 2 ;;
    --sharp-pick)    need_value "$@"; SHARP_PICK="$2"; shift 2 ;;
    --camera)        need_value "$@"; CAMERA="$2"; shift 2 ;;
    --matcher)       need_value "$@"; MATCHER="$2"; shift 2 ;;
    --overlap)       need_value "$@"; OVERLAP="$2"; shift 2 ;;
    --no-gpu)        USE_GPU="0"; shift ;;
    --scale|-r)      need_value "$@"; SCALE="$2"; shift 2 ;;
    --profile)       need_value "$@"; PROFILE="$2"; shift 2 ;;
    --densify-until) need_value "$@"; DENSIFY_UNTIL="$2"; shift 2 ;;
    --iterations)    need_value "$@"; ITERATIONS="$2"; shift 2 ;;
    --colmap-only)   COLMAP_ONLY="1"; shift ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown argument: $1 (see --help)" >&2; exit 1 ;;
  esac
done

case "$MATCHER" in auto|sequential|exhaustive) ;; *) echo "--matcher must be auto, sequential or exhaustive" >&2; exit 1 ;; esac
case "$SCALE" in ""|1|2|4|8) ;; *) echo "--scale must be 1, 2, 4 or 8" >&2; exit 1 ;; esac
[[ "$SHARP_PICK" =~ ^[1-9][0-9]*$ ]] || { echo "--sharp-pick must be a positive integer" >&2; exit 1; }

# ---------- environment checks ----------
for cmd in ffmpeg colmap nvidia-smi; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "Missing required command: $cmd" >&2; exit 1; }
done
if [[ -f "$CUDA_ENV_SCRIPT" ]]; then
  set +u; source "$CUDA_ENV_SCRIPT"; set -u   # activation scripts often read unset variables
fi
[[ -x "$PYTHON_BIN" ]] || { echo "Missing Python binary: $PYTHON_BIN (set PYTHON_BIN=...)" >&2; exit 1; }
[[ -f "${GS_DIR}/train.py" ]] || { echo "Missing gaussian-splatting/train.py in $GS_DIR" >&2; exit 1; }

if [[ -z "$VIDEO" ]]; then
  VIDEO="$(find "$DATA_DIR" -maxdepth 1 -type f -iname "*.mp4" 2>/dev/null | sort | head -n 1 || true)"
fi
[[ -n "$VIDEO" && -f "$VIDEO" ]] || { echo "No MP4 found in $DATA_DIR and --video not provided." >&2; exit 1; }
VIDEO="$(realpath "$VIDEO")"

# ---------- hardware profile ----------
if [[ "$PROFILE" == "auto" ]]; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if [[ -n "$VRAM_MIB" && "$VRAM_MIB" -ge 20000 ]]; then PROFILE="4090"; else PROFILE="4060"; fi
fi
[[ -z "$SCALE" ]] && { [[ "$PROFILE" == "4090" ]] && SCALE="2" || SCALE="4"; }
[[ -z "$DENSIFY_UNTIL" ]] && { [[ "$PROFILE" == "4090" ]] && DENSIFY_UNTIL="15000" || DENSIFY_UNTIL="12000"; }

STEM="$(basename "${VIDEO%.*}")"
JOB_NAME="${JOB_NAME:-${STEM}_fps${FPS}_r${SCALE}}"
JOB_DIR="${JOBS_DIR}/${JOB_NAME}"
OUT_DIR="${JOB_DIR}/output"
DB="${JOB_DIR}/distorted/database.db"

# ---------- never silently delete an earlier run ----------
if [[ -e "$JOB_DIR" ]]; then
  if [[ "$FORCE" == "1" ]]; then
    echo "--force: removing existing $JOB_DIR"
    rm -rf "$JOB_DIR"
  else
    echo "Job folder already exists: $JOB_DIR" >&2
    echo "Use --name <new_name> to keep it, or --force to overwrite it." >&2
    exit 1
  fi
fi
mkdir -p "${JOB_DIR}/input" "${JOB_DIR}/distorted/sparse"
LOG="${JOB_DIR}/run.log"
exec > >(tee -a "$LOG") 2>&1

echo "== Job: $JOB_DIR"
echo "   video=$VIDEO preset=${PRESET:-none} profile=$PROFILE"

# ---------- 1. frames ----------
echo "== [1/5] Extracting frames"
if [[ "$SHARP_PICK" == "1" ]]; then
  ffmpeg -loglevel error -i "$VIDEO" -vf "fps=${FPS}" -q:v 1 "${JOB_DIR}/input/frame_%05d.jpg"
else
  # Extract SHARP_PICK times more frames, then keep the sharpest of each group.
  # "Sharp" = variance of the Laplacian (edges are strong when the frame is in focus).
  CAND_DIR="${JOB_DIR}/candidates"
  mkdir -p "$CAND_DIR"
  EXTRACT_FPS="$(awk -v f="$FPS" -v n="$SHARP_PICK" 'BEGIN{print f*n}')"
  ffmpeg -loglevel error -i "$VIDEO" -vf "fps=${EXTRACT_FPS}" -q:v 1 "${CAND_DIR}/cand_%06d.jpg"
  "$PYTHON_BIN" - "$CAND_DIR" "${JOB_DIR}/input" "$SHARP_PICK" <<'PY'
import os, sys, shutil, cv2
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = sorted(f for f in os.listdir(src) if f.endswith(".jpg"))
def sharpness(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4))   # faster, still ranks blur well
    return cv2.Laplacian(g, cv2.CV_64F).var()
kept = 0
for start in range(0, len(files), n):
    group = files[start:start + n]
    best = max(group, key=lambda f: sharpness(os.path.join(src, f)))
    kept += 1
    shutil.move(os.path.join(src, best), os.path.join(dst, f"frame_{kept:05d}.jpg"))
print(f"Kept the sharpest of every {n}: {kept} of {len(files)} candidate frames")
PY
  rm -rf "$CAND_DIR"
fi
FRAME_COUNT="$(find "${JOB_DIR}/input" -maxdepth 1 -name "*.jpg" | wc -l)"
[[ "$FRAME_COUNT" -gt 0 ]] || { echo "ffmpeg extracted 0 frames." >&2; exit 1; }
echo "   $FRAME_COUNT frames"

if [[ "$MATCHER" == "auto" ]]; then
  if [[ "$FRAME_COUNT" -le 300 ]]; then MATCHER="exhaustive"; else MATCHER="sequential"; fi
  echo "   matcher=auto -> $MATCHER ($FRAME_COUNT frames)"
fi

# ---------- record the settings actually used ----------
{
  echo "date=$(date -Iseconds)"
  echo "command=$0 ${ARGS[*]:-}"
  echo "git_commit=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$REPO_ROOT" diff --quiet 2>/dev/null || echo ' (uncommitted changes)')"
  echo "video=$VIDEO"
  echo "preset=${PRESET:-none}"
  echo "fps=$FPS"
  echo "sharp_pick=$SHARP_PICK"
  echo "frames=$FRAME_COUNT"
  echo "camera=$CAMERA"
  echo "matcher=$MATCHER"
  echo "overlap=$OVERLAP"
  echo "colmap_gpu=$USE_GPU"
  echo "profile=$PROFILE"
  echo "scale=$SCALE"
  echo "densify_until=$DENSIFY_UNTIL"
  echo "iterations=$ITERATIONS"
  echo "colmap_version=$(colmap -h 2>&1 | head -n 1)"
} > "${JOB_DIR}/settings.txt"

# ---------- 2. COLMAP: features, matches, sparse model ----------
echo "== [2/5] COLMAP feature extraction ($CAMERA)"
colmap feature_extractor \
  --database_path "$DB" \
  --image_path "${JOB_DIR}/input" \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model "$CAMERA" \
  --FeatureExtraction.use_gpu "$USE_GPU"

echo "== [3/5] COLMAP matching ($MATCHER)"
if [[ "$MATCHER" == "sequential" ]]; then
  colmap sequential_matcher \
    --database_path "$DB" \
    --SequentialMatching.overlap "$OVERLAP" \
    --FeatureMatching.use_gpu "$USE_GPU"
else
  colmap exhaustive_matcher \
    --database_path "$DB" \
    --FeatureMatching.use_gpu "$USE_GPU"
fi

echo "== [4/5] COLMAP mapper"
colmap mapper \
  --database_path "$DB" \
  --image_path "${JOB_DIR}/input" \
  --output_path "${JOB_DIR}/distorted/sparse" \
  --Mapper.ba_global_function_tolerance=0.000001

# The mapper can split the video into several models (0, 1, 2, ...).
# Keep the one with the most registered images.
read -r BEST_MODEL BEST_REG MODEL_COUNT < <("$PYTHON_BIN" - "${JOB_DIR}/distorted/sparse" <<'PY'
import glob, os, sys, pycolmap
models = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*"))):
    if os.path.isdir(p):
        try:
            r = pycolmap.Reconstruction(p)
            models.append((r.num_reg_images(), len(r.points3D), p))
        except Exception:
            pass
if not models:
    print("none 0 0")
else:
    models.sort(reverse=True)
    for reg, pts, p in models:
        print(f"   model {os.path.basename(p)}: {reg} images, {pts} points", file=sys.stderr)
    print(models[0][2], models[0][0], len(models))
PY
)
[[ -n "${BEST_MODEL:-}" && "$BEST_MODEL" != "none" ]] || { echo "COLMAP produced no model." >&2; exit 1; }
echo "   using $(basename "$BEST_MODEL"): $BEST_REG of $FRAME_COUNT frames registered ($MODEL_COUNT model(s))"
{ echo "colmap_models=$MODEL_COUNT"; echo "registered=$BEST_REG"; } >> "${JOB_DIR}/settings.txt"
if [[ "$BEST_REG" -lt 3 ]]; then
  echo "Aborting: only $BEST_REG images registered (too few for a usable .ply)." >&2
  exit 1
fi

# Undistort into ideal pinhole images (what train.py expects).
colmap image_undistorter \
  --image_path "${JOB_DIR}/input" \
  --input_path "$BEST_MODEL" \
  --output_path "$JOB_DIR" \
  --output_type COLMAP
mkdir -p "${JOB_DIR}/sparse/0"
find "${JOB_DIR}/sparse" -maxdepth 1 -type f -exec mv {} "${JOB_DIR}/sparse/0/" \;

if [[ "$COLMAP_ONLY" == "1" ]]; then
  echo "Stopping after COLMAP (--colmap-only)."
  exit 0
fi

# ---------- 5. train ----------
# train.py reads images/ and downscales by -r while loading, so no resized copy is needed.
echo "== [5/5] Training 3DGS ($ITERATIONS iterations, -r $SCALE)"
EXTRA_ARGS=()
[[ "$PROFILE" == "4060" ]] && EXTRA_ARGS+=(--data_device cpu)

"$PYTHON_BIN" "${GS_DIR}/train.py" \
  -s "$JOB_DIR" \
  -m "$OUT_DIR" \
  -r "$SCALE" \
  --iterations "$ITERATIONS" \
  --save_iterations 7000 "$ITERATIONS" \
  --densify_until_iter "$DENSIFY_UNTIL" \
  --densification_interval 100 \
  --densify_grad_threshold 0.0002 \
  "${EXTRA_ARGS[@]}"

echo "== Done. Settings: ${JOB_DIR}/settings.txt"
echo "Generated PLY files:"
find "$OUT_DIR" -type f -name "point_cloud.ply" -exec ls -lh {} +
