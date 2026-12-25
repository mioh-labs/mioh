#!/bin/zsh
set -euo pipefail

# Build a kiyo-ltx ROI Refine pack for mioh Universal: INT8 (MLX 8-bit affine) projections and the stock LTX decoder
# (no PrunaVAED). kiyo-ltx (kukkiri, treehog/kukkiri on Hugging Face) is an IC-LoRA for the shared LTX-2.5 22B distilled
# transformer, which is downloaded here, merged on this Mac and quantised to INT8; the app itself stays model-free.
#
#   kiyo-ltx-v1.2   recommended: invents hands and fingers much less often
#   kiyo-ltx-v1.1   the earlier version
#
# Select the printed pack folder in Restoration > ROI Enhancer > ROI Refine. The pack restores 512 px windows in two
# steps (CFG 1, STG 0), as kukkiri does.

APP=/Applications/mioh-universal.app
WORKSPACE="$HOME/Library/Application Support/mioh/ROIRefine"
MODEL=kiyo-ltx-v1.2
PACK=""
DOWNLOADS=""
LTX_SOURCE=""
SUPPORT=""
PYTHON=""
TOOLS=""
GROUP=128
DOWNLOAD=1
VERIFY_ONLY=0
KEEP_WORK=0
REPO=treehog/kukkiri
REVISION=f0bb10187aeeb73f3ed0079352d71a12b1cddb03   # the kukkiri commit these files and checksums were taken from
LTX_COMMIT=c3a7efb18256cba2d76cc32f5b47811d7c9ad642   # Lightricks/LTX-2 v1.6.3, whose ltx-core reads the LTX-2.5 head
SUPPORT_REPO=okatti/mioh-roi-refine                   # the ROI Refine server (gated), as build-roi-refine-v14d.zsh uses
SUPPORT_REVISION=c5bcc8ddec13c228d8e580b2ad8417c47b2b0a0f
SUPPORT_DIR=support/v14d
TRANSFORMER_FILE=shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors
TRANSFORMER_SHA256=43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09
PROMPT_FILE=ltx-v1/kiyo-ltx-v1-prompt.safetensors
PROMPT_SHA256=46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511
VAE_FILE=ltx-v1/kiyo-ltx-v1-vae.safetensors
VAE_SHA256=685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d
ALL_RATES=(23.976:23.976023976023978 24.000:24.0 25.000:25.0 29.970:29.97002997002997 30.000:30.0
  50.000:50.0 59.940:59.94005994005994 60.000:60.0)
WINDOWS=(33 65 89 121)
SELECTED_RATES=()

usage() {
  cat <<'EOF'
usage: build-kiyo-ltx-int8.zsh [options]

  --model NAME         kiyo-ltx-v1.2 (default, recommended) or kiyo-ltx-v1.1
  --fps LIST           frame rates to prepare, comma separated (default: all of
                       23.976,24.000,25.000,29.970,30.000,50.000,59.940,60.000).
                       Each rate takes ~0.5 GiB; a video at another rate cannot use the pack.
  --app PATH           mioh-universal.app (default: /Applications/mioh-universal.app)
  --workspace PATH     download and conversion workspace
                       (default: ~/Library/Application Support/mioh/ROIRefine)
  --pack PATH          pack folder to create (default: WORKSPACE/mioh-MODEL-int8)
  --downloads PATH     existing folder holding the Hugging Face files of treehog/kukkiri (shared/, ltx-v1/, ltx-v1.2/)
  --ltx-source PATH    existing Lightricks/LTX-2 checkout
  --support PATH       folder holding bin/ (the ROI Refine server) and kernels-direct.metallib. The server must know
                       the INT8 pack format. Default: the server inside mioh Universal (model-tools/roi-refine-server),
                       else downloaded from okatti/mioh-roi-refine (gated: request access there, then
                       `hf auth login` or set HF_TOKEN)
  --group 64|128       INT8 group size (default 128: 8.5 bits per weight with MLX's scales and biases)
  --python PATH        Python with torch, safetensors and huggingface_hub (default: the app's)
  --tools PATH         folder holding scripts/apple (default: the app's model-tools)
  --no-download        use only files that already exist
  --keep-work          keep the converted constants after the pack is built
  --verify-only        check an existing pack without modifying it
  -h, --help           show this help

Requires Apple Silicon and macOS 27+. Downloads ~15 GiB (the 13.4 GB LTX-2.5 int8 transformer, kiyo's 1.3 GB LoRA, its
1.5 GB VAE and a prompt embedding from huggingface.co/treehog/kukkiri) and needs ~45 GiB free. The
finished pack is ~20 GiB with every frame rate (~16 GiB with one). The downloads can be deleted afterwards. The pack is outside the app and survives updates.
The weights are a derivative of LTX-2.x under the LTX-2.x Community License (copied into the pack): outputs must be
disclosed as machine generated wherever you share them.
EOF
}

die() { print -u2 -- "kiyo-ltx setup: $*"; exit 1; }
log() { print -- "kiyo-ltx setup: $*"; }

while (( $# )); do
  case "$1" in
    --model|--app|--workspace|--pack|--downloads|--ltx-source|--support|--fps|--python|--tools|--group)
      (( $# >= 2 )) || die "missing value for $1"
      case "$1" in
        --model) MODEL="$2" ;;
        --app) APP="$2" ;;
        --workspace) WORKSPACE="$2" ;;
        --pack) PACK="$2" ;;
        --downloads) DOWNLOADS="$2" ;;
        --ltx-source) LTX_SOURCE="$2" ;;
        --support) SUPPORT="$2" ;;
        --fps) SELECTED_RATES=("${(@s:,:)2}") ;;
        --python) PYTHON="$2" ;;
        --tools) TOOLS="$2" ;;
        --group) GROUP="$2" ;;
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
  kiyo-ltx-v1.2) LORA_FILE=ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors
    LORA_SHA256=78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4 ;;
  kiyo-ltx-v1.1) LORA_FILE=ltx-v1.1/kiyo-ltx-v1.1-lora.safetensors
    LORA_SHA256=607b75857810ce3fdcdf74947bb039f0ddcccbd72f9bfee5770e04e979795d57 ;;
  *) die "unknown model: $MODEL (kiyo-ltx-v1.2 or kiyo-ltx-v1.1)" ;;
esac
[[ "$GROUP" == 64 || "$GROUP" == 128 ]] || die "--group is 64 or 128"
LICENSE_DIR="${LORA_FILE:h}"
PACK_NAME="mioh-$MODEL-int8"
WORKSPACE="${WORKSPACE:A}"
PACK="${${PACK:-$WORKSPACE/$PACK_NAME}:A}"
DOWNLOADS="${${DOWNLOADS:-$WORKSPACE/downloads-kiyo-ltx}:A}"
LTX_SOURCE="${${LTX_SOURCE:-$WORKSPACE/LTX-2}:A}"
SUPPORT_DOWNLOADS="$WORKSPACE/downloads"
[[ -z "$SUPPORT" ]] || SUPPORT="${SUPPORT:A}"

verify_pack() {
  local directory="$1" window folder rate layer found=0
  for name in blocks bin/ltx-video bin/ltx-video-native vae.safetensors roi-refine-pack.json \
    mxfp8/catalog.json mxfp8/kernels-direct.metallib LICENSE-LTX-2.x.txt; do
    [[ -e "$directory/$name" ]] || die "incomplete pack, missing $name: $directory"
  done
  [[ ! -e "$directory/decoder-pruna.safetensors" ]] || die "this pack must not hold PrunaVAED weights: $directory"
  [[ -x "$directory/bin/ltx-video" && -x "$directory/bin/ltx-video-native" ]] || die "server is not executable: $directory/bin"
  for layer in {00..47}; do
    [[ -s "$directory/mxfp8/layers/$layer/rest.safetensors" && -s "$directory/mxfp8/layers/$layer/linear09/q.bin" \
      && -s "$directory/mxfp8/layers/$layer/linear09/biases.bin" ]] \
      || die "incomplete INT8 layer $layer: $directory/mxfp8"
  done
  for file in "$directory"/constants/fps-*.safetensors(N); do
    found=1
    rate="${${file:t}#fps-}"
    rate="${rate%.safetensors}"
    for window in "${WINDOWS[@]}"; do
      folder="constants"
      (( window != 33 )) && folder="constants-f$window"
      [[ -s "$directory/$folder/fps-$rate.safetensors" ]] || die "missing $folder/fps-$rate.safetensors"
    done
  done
  (( found )) || die "no window constants in $directory/constants"
  "${PY:-/usr/bin/python3}" - "$directory" <<'PY' || die "the pack manifest and its INT8 weights do not match: $directory"
import json, sys
from pathlib import Path
pack = Path(sys.argv[1])
manifest = json.loads((pack / "roi-refine-pack.json").read_text())
catalog = json.loads((pack / "mxfp8" / "catalog.json").read_text())
ok = (manifest.get("ditBackend") == "mxfp8" and manifest.get("mxfp8Format") == catalog.get("format") == "mioh-int8-affine-v1"
      and manifest.get("decoder") == "ltx" and "decoderWeights" not in manifest
      and catalog.get("baked") is True and len(catalog["layers"]) == 48 and len(catalog["linears"]) == 480
      and manifest["loraSHA256"] == catalog["loraSHA256"] == manifest["mxfp8LoraSHA256"])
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
# The server (bin/ and kernels-direct.metallib): the INT8-capable one shipped inside mioh Universal, unless --support
if [[ -z "$SUPPORT" ]]; then
  if [[ -x "$TOOLS/roi-refine-server/bin/ltx-video-native" ]]; then
    SUPPORT="$TOOLS/roi-refine-server"
  else
    SUPPORT="$SUPPORT_DOWNLOADS/$SUPPORT_DIR"
  fi
fi
for script in assemble_kiyo_ltx_int8_pack.py export_ltx23_dit_block_coreai.py export_ltx23_roi_refine_constants.py \
  run_ltx23_roi_refine_coreai.py; do
  [[ -f "$TOOLS/scripts/apple/$script" ]] || die "this build lacks the kiyo-ltx converter $script; update mioh Universal"
done
"$PY" -c 'import torch, safetensors, huggingface_hub, numpy' >/dev/null 2>&1 \
  || die "this Python lacks torch, safetensors, numpy or huggingface_hub: $PY"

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
needed_gib=$(( 28 + ${#RATES} ))   # the pack and the constants
for file in "$TRANSFORMER_FILE" "$LORA_FILE" "$VAE_FILE"; do
  [[ -s "$DOWNLOADS/$file" ]] || { needed_gib=$(( needed_gib + 16 )); break; }
done
available_kib="$(df -Pk "$WORKSPACE" | awk 'END {print $4}')"
(( available_kib >= needed_gib * 1024 * 1024 )) || die "at least $needed_gib GiB free is needed in $WORKSPACE"

# fetch REPO REVISION DESTINATION PATTERN... : the gated support repository needs a logged-in token
fetch() {
  (( DOWNLOAD )) || die "missing files and --no-download was given"
  "$PY" - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision, destination, *patterns = sys.argv[1:]
snapshot_download(repo_id=repo, revision=revision or None, local_dir=destination, allow_patterns=patterns)
PY
}

# The server: bin/ and kernels-direct.metallib. It has to know the INT8 pack format (mioh-int8-affine-v1).
support_ready() { [[ -x "$SUPPORT/bin/ltx-video-native" && -x "$SUPPORT/bin/ltx-video" && -s "$SUPPORT/kernels-direct.metallib" ]]; }
if ! support_ready; then
  log "downloading the ROI Refine server from $SUPPORT_REPO"
  fetch "$SUPPORT_REPO" "$SUPPORT_REVISION" "$SUPPORT_DOWNLOADS" "$SUPPORT_DIR/bin/*" "$SUPPORT_DIR/kernels-direct.metallib" \
    "$SUPPORT_DIR/LICENSE" "$SUPPORT_DIR/NOTICE" "$SUPPORT_DIR/THIRD_PARTY_LICENSES.txt" "LICENSE" "NOTICE" \
    "THIRD_PARTY_LICENSES.txt"
  chmod +x "$SUPPORT/bin/ltx-video" "$SUPPORT/bin/ltx-video-native" 2>/dev/null || true
  support_ready || die "incomplete server download: $SUPPORT"
fi
xattr -dr com.apple.quarantine "$SUPPORT/bin" 2>/dev/null || true
LC_ALL=C grep -aq "mioh-int8-affine-v1" "$SUPPORT/bin/ltx-video-native" \
  || die "this ROI Refine server does not read INT8 packs: $SUPPORT/bin. Pass a newer server with --support PATH (a folder holding bin/ and kernels-direct.metallib)"

kiyo_ready() {
  [[ -s "$DOWNLOADS/$TRANSFORMER_FILE" && -s "$DOWNLOADS/$LORA_FILE" && -s "$DOWNLOADS/$PROMPT_FILE" \
    && -s "$DOWNLOADS/$VAE_FILE" && -s "$DOWNLOADS/$LICENSE_DIR/LICENSE-LTX-2.x.txt" ]]
}
if ! kiyo_ready; then
  log "downloading LTX-2.5 22B distilled (int8, 13.4 GB), $MODEL (1.3 GB), the VAE (1.5 GB) and the prompt from $REPO"
  fetch "$REPO" "$REVISION" "$DOWNLOADS" "$TRANSFORMER_FILE" "shared/ltx-2.5-22b-distilled/*.md" \
    "shared/ltx-2.5-22b-distilled/LICENSE*" "$LORA_FILE" "$LICENSE_DIR/LICENSE*" "$LICENSE_DIR/NOTICE.md" \
    "$PROMPT_FILE" "$VAE_FILE"
  kiyo_ready || die "incomplete download: $DOWNLOADS"
fi

log "checking the downloaded files against their SHA-256"
"$PY" - "$DOWNLOADS" "$TRANSFORMER_FILE:$TRANSFORMER_SHA256" "$LORA_FILE:$LORA_SHA256" "$PROMPT_FILE:$PROMPT_SHA256" \
  "$VAE_FILE:$VAE_SHA256" <<'PY' || die "a downloaded file does not match its known SHA-256; delete it and run again"
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
bad = []
for item in sys.argv[2:]:
    name, _, wanted = item.partition(":")
    with (root / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != wanted:
            bad.append(name)
for name in bad:
    print("mismatch:", name, file=sys.stderr)
sys.exit(1 if bad else 0)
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

TRANSFORMER="$DOWNLOADS/$TRANSFORMER_FILE"
LORA="$DOWNLOADS/$LORA_FILE"
mkdir -p "$BUILD/constants"

# kiyo's restore prompt is stored as the connector output "video_encoding"; the converters read {embeddings, mask}
PROMPT="$BUILD/prompt-embedding-kiyo-ltx-v1.safetensors"
if [[ ! -s "$PROMPT" ]]; then
  "$PY" - "$DOWNLOADS/$PROMPT_FILE" "$PROMPT.partial" <<'PY'
import sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
with safe_open(sys.argv[1], framework="pt") as handle:
    embeddings = handle.get_tensor("video_encoding").contiguous()
save_file({"embeddings": embeddings, "mask": torch.ones(embeddings.shape[:2], dtype=torch.int64)}, sys.argv[2],
          metadata={"encoder": "kiyo-ltx-v1-prompt.safetensors video_encoding (Gemma 4 via the LTX-2.5 connector)",
                    "prompt": "restore"})
PY
  mv "$PROMPT.partial" "$PROMPT"
fi

# the VAE is LTX-2.5's (tensor for tensor the LTX-2.3 one); the server wants its keys under "vae."
VAE="$BUILD/vae.safetensors"
if [[ ! -s "$VAE" ]]; then
  log "prepare the video VAE"
  "$PY" - "$DOWNLOADS/$VAE_FILE" "$VAE.partial" <<'PY'
import sys
from safetensors import safe_open
from safetensors.torch import save_file
with safe_open(sys.argv[1], framework="pt") as handle:
    tensors = {(key if key.startswith("vae.") else "vae." + key): handle.get_tensor(key) for key in handle.keys()}
    metadata = handle.metadata()
save_file(tensors, sys.argv[2], metadata=metadata)
PY
  mv "$VAE.partial" "$VAE"
fi

constants() {   # constants OUTPUT FPS FRAMES
  local output="$1" fps="$2" frames="$3"
  [[ -s "$output" ]] && return
  mkdir -p "${output:h}"
  "$PY" "$TOOLS/scripts/apple/export_ltx23_roi_refine_constants.py" \
    --checkpoint "$TRANSFORMER" --prompt-embedding "$PROMPT" --sigmas 1.0,0.725,0 \
    --frames "$frames" --size 512 --fps "$fps" --output "$output.partial" >/dev/null
  mv "$output.partial" "$output"
}
log "export window constants (${#RATES} frame rates x ${#WINDOWS} windows, sigmas 1.0 0.725 0)"
for rate in "${RATES[@]}"; do
  name="${rate%%:*}" fps="${rate#*:}"
  for window in "${WINDOWS[@]}"; do
    folder="$BUILD/constants/constants"
    (( window != 33 )) && folder="$BUILD/constants/constants-f$window"
    constants "$folder/fps-$name.safetensors" "$fps" "$window"
  done
done

log "build the INT8 pack (48 layers)"
mkdir -p "${PACK:h}"
"$PY" "$TOOLS/scripts/apple/assemble_kiyo_ltx_int8_pack.py" --transformer "$TRANSFORMER" --lora "$LORA" \
  --prompt-embedding "$PROMPT" --vae "$VAE" --constants "$BUILD/constants" --support "$SUPPORT" \
  --license "$DOWNLOADS/$LICENSE_DIR/LICENSE-LTX-2.x.txt" --name "$MODEL" --group "$GROUP" --output "$PACK"
xattr -dr com.apple.quarantine "$PACK/bin" 2>/dev/null || true
verify_pack "$PACK"
(( KEEP_WORK )) || rm -rf "$BUILD"
log "ready. In mioh Universal choose ROI enhancer ROI Refine, then select: $PACK"
log "The pack is external to the app and survives application updates."
log "$DOWNLOADS can be deleted now."
