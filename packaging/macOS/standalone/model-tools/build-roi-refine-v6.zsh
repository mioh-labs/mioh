#!/bin/zsh
set -euo pipefail

# Build the ROI Refine pack (Sulphur 2 / LTX-2.3 with the mioh v6 structure-guide IC-LoRA,
# MXFP8 DiT + MLX VAE) used by mioh Universal's ROI enhancer. Only the LoRA, the prompt
# embeddings and the server are downloaded from mioh; everything derived from Sulphur 2 is
# converted on this Mac from the official checkpoint. The application itself stays
# model-free; select the printed pack folder in Restoration > ROI Enhancer > ROI Refine.

APP=/Applications/mioh-universal.app
WORKSPACE="$HOME/Library/Application Support/mioh/ROIRefine"
PACK=""
CHECKPOINT=""
LTX_SOURCE=""
SUPPORT=""
PYTHON=""
TOOLS=""
DOWNLOAD=1
VERIFY_ONLY=0
SUPPORT_REPO=okatti/mioh-roi-refine
SUPPORT_REVISION=""
CHECKPOINT_REPO=SulphurAI/Sulphur-2-base
CHECKPOINT_REVISION=65587bbb38c700622f9434a16e732c8b280c115e
CHECKPOINT_FILE=sulphur_distil_bf16.safetensors
LTX_COMMIT=e98f6d927d83c92ef2be6aec76c8440b19306e39
PACK_NAME=mioh-sulphur-v6-step3000-mxfp8
LORA_FILE=lora_weights_step_03000.safetensors
PROMPT_FILE=prompt-embedding-v6-pytorch.safetensors
NEGATIVE_FILE=negative-prompt-embedding-v6-pytorch.safetensors
ALL_RATES=(23.976:23.976023976023978 24.000:24.0 25.000:25.0 29.970:29.97002997002997 30.000:30.0
  50.000:50.0 59.940:59.94005994005994 60.000:60.0)
WINDOWS=(33 65 89 121)
SQUARE_SIDES=(384 768 1024)   # 512 lives directly in each constants folder
SELECTED_RATES=()

usage() {
  cat <<'EOF'
usage: build-roi-refine-v6.zsh [options]

  --app PATH           mioh-universal.app (default: /Applications/mioh-universal.app)
  --workspace PATH     download and conversion workspace
  --pack PATH          pack folder to create; select this folder in mioh
  --checkpoint PATH    existing sulphur_distil_bf16.safetensors
  --ltx-source PATH    existing Lightricks/LTX-2 checkout
  --support PATH       existing folder with the LoRA, embeddings, server and manifest
  --fps LIST           frame rates to prepare, comma separated (default: all of
                       23.976,24.000,25.000,29.970,30.000,50.000,59.940,60.000).
                       Each rate takes ~3.3 GiB; a video at another rate cannot use the pack.
  --python PATH        Python with coreai_torch, torch and safetensors (default: the app's)
  --tools PATH         folder holding scripts/apple (default: the app's model-tools)
  --no-download        use only files that already exist
  --verify-only        check an existing pack without modifying it
  -h, --help           show this help

Requires Apple Silicon and macOS 27+. The mioh Hugging Face repository is gated: request
access on https://huggingface.co/okatti/mioh-roi-refine, wait for approval, then log in with
`hf auth login` (or set HF_TOKEN). The conversion downloads the ~43 GiB checkpoint and needs
~130 GiB free with every frame rate (~100 GiB with one). The checkpoint and work files can be
deleted afterwards. The pack is outside the app and survives application updates. Outputs are
machine generated: the LTX-2 license requires you to say so wherever you share them.
EOF
}

die() { print -u2 -- "ROI Refine setup: $*"; exit 1; }
log() { print -- "ROI Refine setup: $*"; }

while (( $# )); do
  case "$1" in
    --app|--workspace|--pack|--checkpoint|--ltx-source|--support|--fps|--python|--tools)
      (( $# >= 2 )) || die "missing value for $1"
      case "$1" in
        --app) APP="$2" ;;
        --workspace) WORKSPACE="$2" ;;
        --pack) PACK="$2" ;;
        --checkpoint) CHECKPOINT="$2" ;;
        --ltx-source) LTX_SOURCE="$2" ;;
        --support) SUPPORT="$2" ;;
        --fps) SELECTED_RATES=("${(@s:,:)2}") ;;
        --python) PYTHON="$2" ;;
        --tools) TOOLS="$2" ;;
      esac
      shift 2 ;;
    --no-download) DOWNLOAD=0; shift ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done

WORKSPACE="${WORKSPACE:A}"
PACK="${${PACK:-$WORKSPACE/$PACK_NAME}:A}"
CHECKPOINT="${${CHECKPOINT:-$WORKSPACE/checkpoint/$CHECKPOINT_FILE}:A}"
LTX_SOURCE="${${LTX_SOURCE:-$WORKSPACE/LTX-2}:A}"
SUPPORT="${${SUPPORT:-$WORKSPACE/support}:A}"

verify_pack() {
  local directory="$1" group window folder side rate layer found=0
  for name in bin/ltx-video bin/mlx-swift_Cmlx.bundle vae.safetensors roi-refine-pack.json \
    "$LORA_FILE" "$PROMPT_FILE" "$NEGATIVE_FILE" mxfp8/catalog.json mxfp8/kernels-direct.metallib; do
    [[ -e "$directory/$name" ]] || die "incomplete pack, missing $name: $directory"
  done
  [[ -x "$directory/bin/ltx-video" ]] || die "server is not executable: $directory/bin/ltx-video"
  for group in 00 04 08 12 16 20 24 28 32 36 40 44; do
    [[ -d "$directory/blocks/group$group.aimodel" && -s "$directory/blocks/group$group.aimodel.json" ]] \
      || die "incomplete DiT group $group: $directory/blocks"
  done
  for layer in {00..47}; do
    [[ -s "$directory/mxfp8/layers/$layer/rest.safetensors" ]] || die "incomplete MXFP8 layer $layer: $directory/mxfp8"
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
  log "pack verified: $directory"
}

if (( VERIFY_ONLY )); then
  verify_pack "$PACK"
  log "select this folder in mioh Universal (ROI Refine): $PACK"
  exit 0
fi

[[ "$(uname -m)" == arm64 ]] || die "ROI Refine needs Apple Silicon"
(( ${$(sw_vers -productVersion)%%.*} >= 27 )) || die "ROI Refine needs macOS 27 or later (Core AI)"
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
  combine_roi_mxfp8_layers.py assemble_roi_mxfp8_pack.py probe_coreai_mx_metal.py; do
  [[ -f "$TOOLS/scripts/apple/$script" ]] || die "this build lacks the ROI Refine converter $script; update mioh Universal"
done
"$PY" -c 'import coreai_torch, torch, safetensors; torch.float8_e4m3fn' >/dev/null 2>&1 \
  || die "this Python lacks the Core AI converter or a torch with float8_e4m3fn: $PY"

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

mkdir -p "$WORKSPACE"
BUILD="$WORKSPACE/.build-$PACK_NAME"
BASE="$BUILD/base"
PREPARED="$BUILD/mxfp8-layers"

# snapshot REPO REVISION DESTINATION PATTERN... : gated downloads need a logged-in token.
snapshot() {
  (( DOWNLOAD )) || die "missing files in $3 and --no-download was given"
  "$PY" - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision, destination, *patterns = sys.argv[1:]
snapshot_download(repo_id=repo, revision=revision, local_dir=destination, allow_patterns=patterns)
PY
}

needed_gib=$(( 70 + 4 * ${#RATES} ))
[[ -s "$CHECKPOINT" ]] || needed_gib=$(( needed_gib + 43 ))
available_kib="$(df -Pk "$WORKSPACE" | awk 'END {print $4}')"
(( available_kib >= needed_gib * 1024 * 1024 )) || die "at least $needed_gib GiB free is needed in $WORKSPACE"

support_ready() {
  [[ -s "$SUPPORT/$LORA_FILE" && -s "$SUPPORT/$PROMPT_FILE" && -s "$SUPPORT/$NEGATIVE_FILE" \
    && -s "$SUPPORT/roi-refine-pack.json" && -s "$SUPPORT/kernels-direct.metallib" && -e "$SUPPORT/bin/ltx-video" ]]
}
if ! support_ready; then
  [[ -n "$SUPPORT_REVISION" ]] || die "this script has no pinned v6 files on $SUPPORT_REPO; give --support or update mioh Universal"
  log "downloading the LoRA, prompt embeddings and server from $SUPPORT_REPO"
  snapshot "$SUPPORT_REPO" "$SUPPORT_REVISION" "$SUPPORT" "$LORA_FILE" "$PROMPT_FILE" "$NEGATIVE_FILE" \
    "roi-refine-pack.json" "kernels-direct.metallib" "bin/*" "LICENSE" "NOTICE" "THIRD_PARTY_LICENSES.txt"
  support_ready || die "incomplete download: $SUPPORT"
fi
LORA="$SUPPORT/$LORA_FILE"
PROMPT="$SUPPORT/$PROMPT_FILE"
NEGATIVE="$SUPPORT/$NEGATIVE_FILE"
"$PY" - "$LORA" "$PROMPT" "$SUPPORT/roi-refine-pack.json" <<'PY' || die "the support files do not match their manifest: $SUPPORT"
import hashlib, json, sys
lora, prompt, manifest = sys.argv[1:]
data = json.load(open(manifest))
def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
sys.exit(0 if digest(lora) == data["loraSHA256"] and digest(prompt) == data["promptEmbeddingSHA256"] else 1)
PY

if [[ ! -s "$CHECKPOINT" ]]; then
  log "downloading the official Sulphur 2 distilled checkpoint (~43 GiB)"
  snapshot "$CHECKPOINT_REPO" "$CHECKPOINT_REVISION" "$WORKSPACE/checkpoint" "$CHECKPOINT_FILE" "LICENSE.txt"
fi
[[ -s "$CHECKPOINT" ]] || die "checkpoint missing: $CHECKPOINT"

if [[ ! -d "$LTX_SOURCE/packages/ltx-core/src/ltx_core" ]]; then
  (( DOWNLOAD )) || die "LTX-2 source missing: $LTX_SOURCE"
  [[ ! -e "$LTX_SOURCE" ]] || die "path exists but is not an LTX-2 checkout: $LTX_SOURCE"
  command -v git >/dev/null || die "git (Xcode Command Line Tools) is required"
  git clone https://github.com/Lightricks/LTX-2.git "$LTX_SOURCE"
fi
[[ "$(git -C "$LTX_SOURCE" rev-parse HEAD)" == "$LTX_COMMIT" ]] \
  || die "the LTX-2 checkout is not at the pinned commit $LTX_COMMIT: $LTX_SOURCE"
export PYTHONPATH="$LTX_SOURCE/packages/ltx-core/src:$PYTHONPATH"

mkdir -p "$BASE/blocks" "$BASE/constants" "$PREPARED"
if [[ ! -x "$BASE/bin/ltx-video" ]]; then
  ditto "$SUPPORT/bin" "$BASE/bin"
  chmod +x "$BASE/bin/ltx-video"
  xattr -dr com.apple.quarantine "$BASE/bin" 2>/dev/null || true
fi
cp "$SUPPORT/roi-refine-pack.json" "$LORA" "$PROMPT" "$NEGATIVE" "$BASE/"
for file in LICENSE NOTICE THIRD_PARTY_LICENSES.txt; do
  [[ ! -e "$SUPPORT/$file" ]] || cp "$SUPPORT/$file" "$BASE/"
done

for layer in 0 4 8 12 16 20 24 28 32 36 40 44; do
  group="$BASE/blocks/group$(printf '%02d' $layer).aimodel"
  if [[ -d "$group" && -s "$group.json" ]]; then log "reuse: ${group:t}"; continue; fi
  log "convert DiT layers $layer-$((layer + 3)) to Core AI"
  extra=()
  (( layer == 28 )) && extra=(--stg-blocks 28)
  "$PY" "$TOOLS/scripts/apple/export_ltx23_dit_block_coreai.py" \
    --checkpoint "$CHECKPOINT" --lora "$LORA" --lora-strength 1.0 --lora-separate --lora-dtype bfloat16 \
    --layer "$layer" --layer-count 4 --int8-group 0 --max-tokens 10240 --benchmark 0 --skip-reference-check \
    --self-attn-skip-input "${extra[@]}" --overwrite --output "$group"
done

if [[ ! -s "$BASE/vae.safetensors" ]]; then
  log "extract the video VAE"
  "$PY" - "$CHECKPOINT" "$BASE/vae.safetensors.partial" <<'PY'
import sys
from safetensors import safe_open
from safetensors.torch import save_file
with safe_open(sys.argv[1], framework="pt") as handle:
    tensors = {key: handle.get_tensor(key) for key in handle.keys() if key.startswith("vae.")}
    metadata = handle.metadata()
save_file(tensors, sys.argv[2], metadata=metadata)
PY
  mv "$BASE/vae.safetensors.partial" "$BASE/vae.safetensors"
fi

constants() {   # constants OUTPUT FPS FRAMES SIZE
  local output="$1" fps="$2" frames="$3" size="$4"
  [[ -s "$output" ]] && return
  mkdir -p "${output:h}"
  # the temporary name must end in .safetensors only for the reader; the exporter takes any path
  "$PY" "$TOOLS/scripts/apple/export_ltx23_roi_refine_constants.py" \
    --checkpoint "$CHECKPOINT" --prompt-embedding "$PROMPT" --negative-prompt-embedding "$NEGATIVE" \
    --sigmas ltx2:2-8 --frames "$frames" --size "$size" --fps "$fps" --output "$output.partial" >/dev/null
  mv "$output.partial" "$output"
}
log "export window constants (${#RATES} frame rates x ${#WINDOWS} windows x 4 sizes)"
for rate in "${RATES[@]}"; do
  name="${rate%%:*}" fps="${rate#*:}"
  for window in "${WINDOWS[@]}"; do
    folder="$BASE/constants"
    (( window != 33 )) && folder="$BASE/constants-f$window"
    constants "$folder/fps-$name.safetensors" "$fps" "$window" 512
    for side in "${SQUARE_SIDES[@]}"; do
      constants "$folder/size-$side/fps-$name.safetensors" "$fps" "$window" "$side"
    done
  done
done

for layer in {0..47}; do
  output="$PREPARED/$(printf '%02d' $layer)"
  if [[ -s "$output/catalog.json" && -s "$output/kernels.metal" ]]; then continue; fi
  rm -rf "$output"
  log "convert DiT layer $layer to MXFP8"
  "$PY" "$TOOLS/scripts/apple/prepare_roi_mxfp8_layer.py" \
    --checkpoint "$CHECKPOINT" --lora "$LORA" --layer "$layer" --omit-dense --output "$output" >/dev/null
done
COMBINED="$BUILD/mxfp8-combined"
rm -rf "$COMBINED"
"$PY" "$TOOLS/scripts/apple/combine_roi_mxfp8_layers.py" --layers "$PREPARED"/<->(/on) --output "$COMBINED" >/dev/null
cp "$SUPPORT/kernels-direct.metallib" "$COMBINED/"

log "assemble the pack"
mkdir -p "${PACK:h}"
"$PY" "$TOOLS/scripts/apple/assemble_roi_mxfp8_pack.py" \
  --source "$BASE" --prepared "$COMBINED" --runtime "$BASE/bin/ltx-video" --output "$PACK" >/dev/null
chmod +x "$PACK/bin/ltx-video"
verify_pack "$PACK"
rm -rf "$BUILD"
log "ready. In mioh Universal choose ROI enhancer ROI Refine, then select: $PACK"
log "The pack is external to the app and survives application updates."
log "$CHECKPOINT can be deleted now."
