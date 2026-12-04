#!/bin/zsh
set -euo pipefail

# Build a ROI Refine pack for mioh Universal from one of the mioh-roi-refine v14d checkpoints on Hugging Face
# (okatti/mioh-roi-refine). Each checkpoint is Sulphur 2 distilled with the mioh LoRAs already merged into its weights:
#
#   v14d        the mosaic-only v14d-guard IC-LoRA; 3-8 steps (8 recommended), CFG 1, STG 1, rescale 0.7
#   v14d-1step  v14d + a one-step DMD student; 1 step, CFG 1, STG 0 (fastest)
#   v14d-2step  v14d + a two-step DMD student; 2 steps, CFG 1, STG 0 (more fine detail than 1step)
#
# The checkpoint is converted on this Mac into a native MXFP8 DiT pack (Metal 4.1 + MLX). The application itself stays
# model-free; select the printed pack folder in Restoration > ROI Enhancer > ROI Refine.

APP=/Applications/mioh-universal.app
WORKSPACE="$HOME/Library/Application Support/mioh/ROIRefine"
MODEL=""
PACK=""
CHECKPOINT=""
LTX_SOURCE=""
DOWNLOADS=""
PYTHON=""
TOOLS=""
DOWNLOAD=1
VERIFY_ONLY=0
KEEP_WORK=0
REPO=okatti/mioh-roi-refine
REVISION=c5bcc8ddec13c228d8e580b2ad8417c47b2b0a0f   # the commit that published support/v14d
LTX_COMMIT=e98f6d927d83c92ef2be6aec76c8440b19306e39
PROMPT_FILE=checkpoint/prompt-embedding-v12b.safetensors
SUPPORT_DIR=support/v14d
ALL_RATES=(23.976:23.976023976023978 24.000:24.0 25.000:25.0 29.970:29.97002997002997 30.000:30.0
  50.000:50.0 59.940:59.94005994005994 60.000:60.0)
WINDOWS=(33 65 89 121)
SQUARE_SIDES=(384 768 1024)   # 512 lives directly in each constants folder
SELECTED_RATES=()

usage() {
  cat <<'EOF'
usage: build-roi-refine-v14d.zsh --model v14d|v14d-1step|v14d-2step [options]

  --model NAME         which checkpoint to convert:
                         v14d        3-8 steps (8 recommended), CFG 1, STG 1; slowest, the most detail
                         v14d-1step  1 step, CFG 1, STG 0; fastest
                         v14d-2step  2 steps, CFG 1, STG 0; more fine detail than v14d-1step
  --fps LIST           frame rates to prepare, comma separated (default: all of
                       23.976,24.000,25.000,29.970,30.000,50.000,59.940,60.000).
                       Each rate takes ~3.3 GiB; a video at another rate cannot use the pack.
  --app PATH           mioh-universal.app (default: /Applications/mioh-universal.app)
  --workspace PATH     download and conversion workspace
                       (default: ~/Library/Application Support/mioh/ROIRefine)
  --pack PATH          pack folder to create (default: WORKSPACE/mioh-roi-refine-MODEL-mxfp8)
  --checkpoint PATH    existing checkpoint/mioh-roi-refine-MODEL.safetensors
  --downloads PATH     existing folder holding checkpoint/ and support/ from the repository
  --ltx-source PATH    existing Lightricks/LTX-2 checkout
  --python PATH        Python with coreai_torch, torch (float8_e4m3fn), safetensors and huggingface_hub
                       (default: the app's)
  --tools PATH         folder holding scripts/apple (default: the app's model-tools)
  --no-download        use only files that already exist
  --keep-work          keep the converted layers and constants after the pack is built
  --verify-only        check an existing pack without modifying it
  -h, --help           show this help

Requires Apple Silicon and macOS 27+. The mioh Hugging Face repository is gated: request access on
https://huggingface.co/okatti/mioh-roi-refine, wait for approval, then log in with `hf auth login` (or set HF_TOKEN).
The conversion downloads the 46 GB checkpoint and needs ~70 GiB free with one frame rate (+~3.3 GiB per extra rate).
The checkpoint and work files can be deleted afterwards. The pack is outside the app and survives application updates.
Outputs are machine generated: the LTX-2 license requires you to say so wherever you share them.
EOF
}

die() { print -u2 -- "ROI Refine setup: $*"; exit 1; }
log() { print -- "ROI Refine setup: $*"; }

while (( $# )); do
  case "$1" in
    --model|--app|--workspace|--pack|--checkpoint|--downloads|--ltx-source|--fps|--python|--tools)
      (( $# >= 2 )) || die "missing value for $1"
      case "$1" in
        --model) MODEL="$2" ;;
        --app) APP="$2" ;;
        --workspace) WORKSPACE="$2" ;;
        --pack) PACK="$2" ;;
        --checkpoint) CHECKPOINT="$2" ;;
        --downloads) DOWNLOADS="$2" ;;
        --ltx-source) LTX_SOURCE="$2" ;;
        --fps) SELECTED_RATES=("${(@s:,:)2}") ;;
        --python) PYTHON="$2" ;;
        --tools) TOOLS="$2" ;;
      esac
      shift 2 ;;
    --no-download) DOWNLOAD=0; shift ;;
    --keep-work) KEEP_WORK=1; shift ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done

case "$MODEL" in
  v14d|v14d-1step|v14d-2step) ;;
  "") die "choose a model with --model v14d, v14d-1step or v14d-2step (see --help)" ;;
  *) die "unknown model: $MODEL (v14d, v14d-1step or v14d-2step)" ;;
esac
CHECKPOINT_FILE="checkpoint/mioh-roi-refine-$MODEL.safetensors"
PACK_NAME="mioh-roi-refine-$MODEL-mxfp8"
WORKSPACE="${WORKSPACE:A}"
PACK="${${PACK:-$WORKSPACE/$PACK_NAME}:A}"
DOWNLOADS="${${DOWNLOADS:-$WORKSPACE/downloads}:A}"
CHECKPOINT="${${CHECKPOINT:-$DOWNLOADS/$CHECKPOINT_FILE}:A}"
LTX_SOURCE="${${LTX_SOURCE:-$WORKSPACE/LTX-2}:A}"
SUPPORT="$DOWNLOADS/$SUPPORT_DIR"
PROMPT="$DOWNLOADS/$PROMPT_FILE"

verify_pack() {
  local directory="$1" window folder side rate layer found=0
  for name in blocks bin/ltx-video bin/ltx-video-native bin/mlx-swift_Cmlx.bundle vae.safetensors roi-refine-pack.json \
    decoder-pruna.safetensors prompt-embedding-v12b.safetensors negative-prompt-embedding-mosaicv4.safetensors \
    mxfp8/catalog.json mxfp8/kernels-direct.metallib; do
    [[ -e "$directory/$name" ]] || die "incomplete pack, missing $name: $directory"
  done
  [[ -x "$directory/bin/ltx-video" && -x "$directory/bin/ltx-video-native" ]] || die "server is not executable: $directory/bin"
  for layer in {00..47}; do
    [[ -s "$directory/mxfp8/layers/$layer/rest.safetensors" && -s "$directory/mxfp8/layers/$layer/linear09/q.bin" ]] \
      || die "incomplete MXFP8 layer $layer: $directory/mxfp8"
  done
  for file in "$directory"/constants/fps-*.safetensors(N); do
    found=1
    rate="${${file:t}#fps-}"
    rate="${rate%.safetensors}"
    for window in "${WINDOWS[@]}"; do
      folder="constants"
      (( window != 33 )) && folder="constants-f$window"
      [[ -s "$directory/$folder/fps-$rate.safetensors" ]] || die "missing $folder/fps-$rate.safetensors"
      for side in "${SQUARE_SIDES[@]}"; do
        [[ -s "$directory/$folder/size-$side/fps-$rate.safetensors" ]] \
          || die "missing $folder/size-$side/fps-$rate.safetensors"
      done
    done
  done
  (( found )) || die "no window constants in $directory/constants"
  "${PY:-/usr/bin/python3}" - "$directory" <<'PY' || die "the pack manifest and its MXFP8 weights do not match: $directory"
import json, sys
from pathlib import Path
pack = Path(sys.argv[1])
manifest = json.loads((pack / "roi-refine-pack.json").read_text())
catalog = json.loads((pack / "mxfp8" / "catalog.json").read_text())
ok = (manifest.get("ditBackend") == "mxfp8" and catalog.get("baked") is True and len(catalog["layers"]) == 48
      and len(catalog["linears"]) == 480 and manifest["loraSHA256"] == catalog["loraSHA256"] == manifest["mxfp8LoraSHA256"])
sys.exit(0 if ok else 1)
PY
  log "pack verified: $directory"
}

if (( VERIFY_ONLY )); then
  verify_pack "$PACK"
  log "select this folder in mioh Universal (ROI Refine): $PACK"
  exit 0
fi

[[ "$(uname -m)" == arm64 ]] || die "ROI Refine needs Apple Silicon"
(( ${$(sw_vers -productVersion)%%.*} >= 27 )) || die "ROI Refine needs macOS 27 or later (Metal 4.1)"
[[ ! -e "$PACK" ]] || die "pack folder already exists; inspect or remove it first: $PACK"

if [[ -z "$TOOLS" ]]; then
  [[ -d "$APP/Contents/Resources/model-tools" ]] || die "mioh Universal not found at $APP"
  TOOLS="$APP/Contents/Resources/model-tools"
fi
TOOLS="${TOOLS:A}"
if [[ -z "$PYTHON" ]]; then
  PYTHON="$APP/Contents/Resources/runtime/bin/python3.12"
  [[ -x "$PYTHON" ]] || die "missing packaged Python: $PYTHON"
  # The packaged runtime is relocatable: point it at its own home and site-packages.
  export PYTHONHOME="$APP/Contents/Resources/runtime"
  export PYTHONPATH="$PYTHONHOME/lib/python3.12/site-packages:$TOOLS/scripts/apple:$TOOLS/scripts"
else
  export PYTHONPATH="$TOOLS/scripts/apple:$TOOLS/scripts"
fi
export PYTHONUNBUFFERED=1
PY="$PYTHON"
for script in export_ltx23_dit_block_coreai.py export_ltx23_roi_refine_constants.py prepare_roi_mxfp8_layer.py \
  assemble_roi_baked_pack.py probe_coreai_mx_metal.py; do
  [[ -f "$TOOLS/scripts/apple/$script" ]] || die "this build lacks the ROI Refine converter $script; update mioh Universal"
done
"$PY" -c 'import coreai_torch, torch, safetensors, huggingface_hub; torch.float8_e4m3fn' >/dev/null 2>&1 \
  || die "this Python lacks the Core AI converter, torch with float8_e4m3fn, safetensors or huggingface_hub: $PY"

RATES=()
if (( ${#SELECTED_RATES} )); then
  for wanted in "${SELECTED_RATES[@]}"; do
    matched=""
    for rate in "${ALL_RATES[@]}"; do
      [[ "${rate%%:*}" == "$wanted" ]] && matched="$rate"
    done
    [[ -n "$matched" ]] || die "unknown frame rate: $wanted (see --help)"
    RATES+=("$matched")
  done
else
  RATES=("${ALL_RATES[@]}")
fi

mkdir -p "$WORKSPACE" "$DOWNLOADS"
BUILD="$WORKSPACE/.build-$PACK_NAME"
needed_gib=$(( 20 + 4 * ${#RATES} ))
[[ -s "$CHECKPOINT" ]] || needed_gib=$(( needed_gib + 46 ))
available_kib="$(df -Pk "$WORKSPACE" | awk 'END {print $4}')"
(( available_kib >= needed_gib * 1024 * 1024 )) || die "at least $needed_gib GiB free is needed in $WORKSPACE"

# fetch PATTERN... : gated downloads need a logged-in token (hf auth login or HF_TOKEN)
fetch() {
  (( DOWNLOAD )) || die "missing files in $DOWNLOADS and --no-download was given"
  "$PY" - "$REPO" "$REVISION" "$DOWNLOADS" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision, destination, *patterns = sys.argv[1:]
snapshot_download(repo_id=repo, revision=revision or None, local_dir=destination, allow_patterns=patterns)
PY
}

support_ready() {
  [[ -s "$SUPPORT/roi-refine-pack-$MODEL.json" && -s "$SUPPORT/decoder-pruna.safetensors" \
    && -s "$SUPPORT/kernels-direct.metallib" && -s "$SUPPORT/negative-prompt-embedding-mosaicv4.safetensors" \
    && -x "$SUPPORT/bin/ltx-video-native" && -s "$PROMPT" && -s "$DOWNLOADS/SHA256SUMS" ]]
}
if ! support_ready; then
  log "downloading the server, decoder and prompt embeddings from $REPO"
  fetch "$SUPPORT_DIR/*" "$PROMPT_FILE" "SHA256SUMS" "LICENSE" "NOTICE" "THIRD_PARTY_LICENSES.txt"
  chmod +x "$SUPPORT/bin/ltx-video" "$SUPPORT/bin/ltx-video-native" 2>/dev/null || true
  support_ready || die "incomplete download: $DOWNLOADS"
fi
if [[ ! -s "$CHECKPOINT" ]]; then
  log "downloading $CHECKPOINT_FILE (46 GB)"
  fetch "$CHECKPOINT_FILE"
fi
[[ -s "$CHECKPOINT" ]] || die "checkpoint missing: $CHECKPOINT"
xattr -dr com.apple.quarantine "$SUPPORT/bin" 2>/dev/null || true

log "checking the downloaded files against SHA256SUMS"
"$PY" - "$DOWNLOADS" "$CHECKPOINT" "$CHECKPOINT_FILE" "$SUPPORT_DIR" "$PROMPT_FILE" <<'PY' \
  || die "a downloaded file does not match the repository's SHA256SUMS; delete it and run again"
import hashlib, sys
from pathlib import Path
downloads, checkpoint, checkpoint_name, support, prompt = sys.argv[1:]
root = Path(downloads)
sums = dict(reversed(line.split("  ", 1)) for line in (root / "SHA256SUMS").read_text().splitlines() if line.strip())
wanted = {name: root / name for name in sums if name.startswith(support + "/") or name == prompt}
wanted[checkpoint_name] = Path(checkpoint)
bad = []
for name, path in sorted(wanted.items()):
    if name not in sums:
        bad.append(f"{name}: not listed")
        continue
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sums[name]:
            bad.append(name)
for line in bad:
    print("mismatch:", line, file=sys.stderr)
sys.exit(1 if bad or not any(name.startswith(support + "/") for name in wanted) else 0)
PY

if [[ ! -d "$LTX_SOURCE/packages/ltx-core/src/ltx_core" ]]; then
  (( DOWNLOAD )) || die "LTX-2 source missing: $LTX_SOURCE"
  [[ ! -e "$LTX_SOURCE" ]] || die "path exists but is not an LTX-2 checkout: $LTX_SOURCE"
  command -v git >/dev/null || die "git (Xcode Command Line Tools) is required"
  git clone https://github.com/Lightricks/LTX-2.git "$LTX_SOURCE"
  git -C "$LTX_SOURCE" checkout --quiet "$LTX_COMMIT"
fi
[[ "$(git -C "$LTX_SOURCE" rev-parse HEAD)" == "$LTX_COMMIT" ]] \
  || die "the LTX-2 checkout is not at the pinned commit $LTX_COMMIT: $LTX_SOURCE"
export PYTHONPATH="$LTX_SOURCE/packages/ltx-core/src:$PYTHONPATH"

# The base model exports the schedule it runs (3-8 steps); a student exports 2-8 and the assembler adds its own rows.
SIGMAS="$("$PY" - "$SUPPORT/roi-refine-pack-$MODEL.json" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
student = manifest.get("studentSigmas") or manifest["stepRange"][0] == 1
print("ltx2:2-8" if student else manifest["schedule"])
PY
)"

mkdir -p "$BUILD/layers" "$BUILD/constants"
for layer in {0..47}; do
  output="$BUILD/layers/$(printf '%02d' $layer)"
  if [[ -s "$output/catalog.json" && -s "$output/rest.safetensors" ]]; then continue; fi
  rm -rf "$output"
  log "convert DiT layer $layer of 47 to MXFP8"
  "$PY" "$TOOLS/scripts/apple/prepare_roi_mxfp8_layer.py" \
    --checkpoint "$CHECKPOINT" --no-lora --layer "$layer" --omit-dense --output "$output.partial" >/dev/null
  mv "$output.partial" "$output"
done

if [[ ! -s "$BUILD/vae.safetensors" ]]; then
  log "extract the video VAE"
  "$PY" - "$CHECKPOINT" "$BUILD/vae.safetensors.partial" <<'PY'
import sys
from safetensors import safe_open
from safetensors.torch import save_file
with safe_open(sys.argv[1], framework="pt") as handle:
    tensors = {key: handle.get_tensor(key) for key in handle.keys() if key.startswith("vae.")}
    metadata = handle.metadata()
save_file(tensors, sys.argv[2], metadata=metadata)
PY
  mv "$BUILD/vae.safetensors.partial" "$BUILD/vae.safetensors"
fi

constants() {   # constants OUTPUT FPS FRAMES SIZE
  local output="$1" fps="$2" frames="$3" size="$4"
  [[ -s "$output" ]] && return
  mkdir -p "${output:h}"
  "$PY" "$TOOLS/scripts/apple/export_ltx23_roi_refine_constants.py" \
    --checkpoint "$CHECKPOINT" --prompt-embedding "$PROMPT" \
    --negative-prompt-embedding "$SUPPORT/negative-prompt-embedding-mosaicv4.safetensors" \
    --sigmas "$SIGMAS" --frames "$frames" --size "$size" --fps "$fps" --output "$output.partial" >/dev/null
  mv "$output.partial" "$output"
}
log "export window constants (${#RATES} frame rates x ${#WINDOWS} windows x 4 sizes, schedule $SIGMAS)"
for rate in "${RATES[@]}"; do
  name="${rate%%:*}" fps="${rate#*:}"
  for window in "${WINDOWS[@]}"; do
    folder="$BUILD/constants/constants"
    (( window != 33 )) && folder="$BUILD/constants/constants-f$window"
    constants "$folder/fps-$name.safetensors" "$fps" "$window" 512
    for side in "${SQUARE_SIDES[@]}"; do
      constants "$folder/size-$side/fps-$name.safetensors" "$fps" "$window" "$side"
    done
  done
done

log "assemble the pack"
mkdir -p "${PACK:h}"
"$PY" "$TOOLS/scripts/apple/assemble_roi_baked_pack.py" --support "$SUPPORT" --model "$MODEL" \
  --checkpoint "$CHECKPOINT" --prompt-embedding "$PROMPT" --layers "$BUILD/layers" \
  --constants "$BUILD/constants" --vae "$BUILD/vae.safetensors" --output "$PACK" >/dev/null
verify_pack "$PACK"
(( KEEP_WORK )) || rm -rf "$BUILD"
log "ready. In mioh Universal choose ROI enhancer ROI Refine, then select: $PACK"
log "The pack is external to the app and survives application updates."
log "$CHECKPOINT can be deleted now."
