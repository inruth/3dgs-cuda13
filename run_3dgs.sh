#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GS_DIR="${REPO_ROOT}/gaussian-splatting"
DATA_DIR="${REPO_ROOT}/data"
JOBS_DIR="${REPO_ROOT}/jobs"

CUDA_ENV_SCRIPT="/home/inuth/aiunika/env/activate-cuda13.sh"
PYTHON_BIN="/home/inuth/aiunika/env/3dgs-env/bin/python"

VIDEO=""
FPS="3"
SCALE=""
PROFILE="auto"
DENSIFY_UNTIL=""
COLMAP_ONLY="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --video) VIDEO="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --scale|-r) SCALE="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --densify-until) DENSIFY_UNTIL="$2"; shift 2 ;;
    --colmap-only) COLMAP_ONLY="1"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

for cmd in ffmpeg colmap nvidia-smi; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "Missing required command: $cmd" >&2; exit 1; }
done

[[ -f "$CUDA_ENV_SCRIPT" ]] && source "$CUDA_ENV_SCRIPT"
[[ -x "$PYTHON_BIN" ]] || { echo "Missing Python binary: $PYTHON_BIN" >&2; exit 1; }
[[ -f "${GS_DIR}/convert.py" && -f "${GS_DIR}/train.py" ]] || { echo "Missing gaussian-splatting scripts in $GS_DIR" >&2; exit 1; }

if [[ -z "$VIDEO" ]]; then
  VIDEO="$(find "$DATA_DIR" -maxdepth 1 -type f \( -iname "*.mp4" \) | sort | head -n 1 || true)"
fi
[[ -n "$VIDEO" && -f "$VIDEO" ]] || { echo "No MP4 found in $DATA_DIR and --video not provided." >&2; exit 1; }

if [[ "$PROFILE" == "auto" ]]; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if [[ -n "$VRAM_MIB" && "$VRAM_MIB" -ge 20000 ]]; then
    PROFILE="4090"
  else
    PROFILE="4060"
  fi
fi

if [[ -z "$SCALE" ]]; then
  if [[ "$PROFILE" == "4090" ]]; then
    SCALE="2"
  else
    SCALE="4"
  fi
fi

if [[ -z "$DENSIFY_UNTIL" ]]; then
  if [[ "$PROFILE" == "4090" ]]; then
    DENSIFY_UNTIL="15000"
  else
    DENSIFY_UNTIL="12000"
  fi
fi

STEM="$(basename "${VIDEO%.*}")"
JOB_DIR="${JOBS_DIR}/${STEM}_fps${FPS}_r${SCALE}"
OUT_DIR="${JOB_DIR}/output"

echo "Repo:    $REPO_ROOT"
echo "Video:   $VIDEO"
echo "Job dir: $JOB_DIR"
echo "Profile: $PROFILE | fps=$FPS | scale=-r $SCALE | densify_until=$DENSIFY_UNTIL"

rm -rf "$JOB_DIR"
mkdir -p "${JOB_DIR}/input"

ffmpeg -loglevel error -i "$VIDEO" -vf "fps=${FPS}" -q:v 1 "${JOB_DIR}/input/frame_%04d.jpg"
EXTRACTED_COUNT="$(find "${JOB_DIR}/input" -maxdepth 1 -type f -name "*.jpg" | wc -l)"
[[ "$EXTRACTED_COUNT" -gt 0 ]] || { echo "ffmpeg extracted 0 frames." >&2; exit 1; }
echo "Extracted $EXTRACTED_COUNT frames."

(
  cd "$JOB_DIR"
  "$PYTHON_BIN" "${GS_DIR}/convert.py" -s "$JOB_DIR"
)

BEST_MODEL="$("$PYTHON_BIN" -c '
import glob, os, pycolmap
candidates = []
for p in sorted(glob.glob(os.path.join("'"${JOB_DIR}"'", "distorted", "sparse", "*"))):
    if os.path.isdir(p):
        try:
            r = pycolmap.Reconstruction(p)
            candidates.append((r.num_reg_images(), len(r.points3D), p))
        except Exception:
            pass
if candidates:
    candidates.sort(reverse=True)
    print(candidates[0][2])
')"

if [[ -n "$BEST_MODEL" && "$(basename "$BEST_MODEL")" != "0" ]]; then
  echo "Selecting best COLMAP sub-model: $BEST_MODEL"
  rm -rf "${JOB_DIR}/images" "${JOB_DIR}/sparse"
  mv "${JOB_DIR}/distorted/sparse/0" "${JOB_DIR}/distorted/sparse/_sub0"
  mv "$BEST_MODEL" "${JOB_DIR}/distorted/sparse/0"
  colmap image_undistorter \
    --image_path "${JOB_DIR}/input" \
    --input_path "${JOB_DIR}/distorted/sparse/0" \
    --output_path "$JOB_DIR" \
    --output_type COLMAP
  mkdir -p "${JOB_DIR}/sparse/0"
  for item in "${JOB_DIR}/sparse/"*; do
    [[ "$(basename "$item")" == "0" ]] && continue
    mv "$item" "${JOB_DIR}/sparse/0/"
  done
fi

REG_COUNT="$(find "${JOB_DIR}/images" -maxdepth 1 -type f 2>/dev/null | wc -l)"
echo "Undistorted/registered images in images/: $REG_COUNT"
if [[ "$REG_COUNT" -lt 3 ]]; then
  echo "Aborting before training: only $REG_COUNT images registered in COLMAP (likely too sparse for a solid .ply)." >&2
  exit 1
fi

if [[ "$SCALE" != "1" ]]; then
  "$PYTHON_BIN" -c '
import os, sys, cv2
src_dir, dst_dir, scale = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst_dir, exist_ok=True)
n = 0
for fname in sorted(os.listdir(src_dir)):
    fpath = os.path.join(src_dir, fname)
    if not os.path.isfile(fpath):
        continue
    img = cv2.imread(fpath)
    if img is not None:
        h, w = img.shape[:2]
        resized = cv2.resize(img, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(dst_dir, fname), resized)
        n += 1
print(f"Wrote {n} resized frames to {dst_dir}")
' "${JOB_DIR}/images" "${JOB_DIR}/images_${SCALE}" "$SCALE"
fi

if [[ "$COLMAP_ONLY" == "1" ]]; then
  echo "Stopping after COLMAP + resize (--colmap-only set)."
  exit 0
fi

EXTRA_ARGS=()
if [[ "$PROFILE" == "4060" ]]; then
  EXTRA_ARGS+=(--data_device cpu)
fi

"$PYTHON_BIN" "${GS_DIR}/train.py" \
  -s "$JOB_DIR" \
  -m "$OUT_DIR" \
  -r "$SCALE" \
  --densify_until_iter "$DENSIFY_UNTIL" \
  --densification_interval 100 \
  --densify_grad_threshold 0.0002 \
  "${EXTRA_ARGS[@]}"

echo "Generated PLY files:"
find "$OUT_DIR" -type f -name "point_cloud.ply" -exec ls -lh {} +
