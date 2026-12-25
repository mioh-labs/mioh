#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h:h:h}"
PACKAGE_DIR="$ROOT/packaging/macOS/standalone"
REMOTE_APP_SOURCE_DIR="$ROOT/apps/MiohRemote/MiohRemote"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/macos-standalone}"
COREAI_DISTRIBUTION="${COREAI_DISTRIBUTION:-dedicated}"
APP_BASENAME="${APP_BASENAME:-mioh}"
DMG_BASENAME="${DMG_BASENAME:-mioh-0.14.3-unsigned}"
case "$COREAI_DISTRIBUTION" in
  dedicated|portable) ;;
  *)
    print -u2 "Unsupported COREAI_DISTRIBUTION: $COREAI_DISTRIBUTION"
    exit 2
    ;;
esac
APP="$BUILD_DIR/$APP_BASENAME.app"
DMG="$BUILD_DIR/$DMG_BASENAME.dmg"
INCLUDE_USER_MANUAL="${INCLUDE_USER_MANUAL:-0}"
MIOH_MODELESS_DISTRIBUTION="${MIOH_MODELESS_DISTRIBUTION:-0}"
USER_MANUAL_PDF="${USER_MANUAL_PDF:-$ROOT/output/pdf/mioh-user-manual-ja.pdf}"
CONTENTS="$APP/Contents"
RESOURCES="$CONTENTS/Resources"
COREAI_ARCHITECTURE="${COREAI_ARCHITECTURE:-h17s}"
DEDICATED_PREBUILT_MODELS="${DEDICATED_PREBUILT_MODELS:-$ROOT/model_weights/mioh-dedicated-$COREAI_ARCHITECTURE}"
LADA_STANDALONE_PYTHON_ENV="${LADA_STANDALONE_PYTHON_ENV:-${LADA_STANDALONE_VENV:-$ROOT/.venv-coreai}}"
LADA_STANDALONE_PYTHON_ENV="${LADA_STANDALONE_PYTHON_ENV:A}"
# Dedicated builds consume checked native assets and have no Python dependency.
# Portable/universal builds ship the conversion runtime even when model-free:
# model-tools are unusable without the matching interpreter and packages.
if [[ "$COREAI_DISTRIBUTION" == "portable" ]]; then
  MIOH_BUNDLE_PYTHON_RUNTIME="${MIOH_BUNDLE_PYTHON_RUNTIME:-1}"
else
  MIOH_BUNDLE_PYTHON_RUNTIME="${MIOH_BUNDLE_PYTHON_RUNTIME:-0}"
fi
if [[ "$MIOH_BUNDLE_PYTHON_RUNTIME" == 1 \
      || "$MIOH_MODELESS_DISTRIBUTION" != 1 ]]; then
  if [[ ! -x "$LADA_STANDALONE_PYTHON_ENV/bin/python" ]]; then
    print -u2 "Missing build-time Python: $LADA_STANDALONE_PYTHON_ENV/bin/python"
    print -u2 "Set LADA_STANDALONE_PYTHON_ENV to the environment to package."
    exit 1
  fi
fi
PYTHON_SOURCE="${PYTHON_SOURCE:-$HOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none}"
PYTHON_SOURCE="${PYTHON_SOURCE:A}"
SITE_PACKAGES="${SITE_PACKAGES:-$LADA_STANDALONE_PYTHON_ENV/lib/python3.12/site-packages}"
if [[ "$MIOH_BUNDLE_PYTHON_RUNTIME" == 1 ]]; then
  if [[ ! -d "$PYTHON_SOURCE" ]]; then
    print -u2 "Missing interpreter to bundle: $PYTHON_SOURCE"
    print -u2 "Set PYTHON_SOURCE, or install it with: uv python install 3.12"
    exit 1
  fi
  if [[ ! -d "$SITE_PACKAGES" ]]; then
    print -u2 "Missing site-packages for standalone build: $SITE_PACKAGES"
    print -u2 "Set LADA_STANDALONE_PYTHON_ENV to the single Python environment to package."
    exit 1
  fi
fi
COMPILED_MODELS="${COMPILED_MODELS:-$BUILD_DIR/compiled-models}"
COMPILED_COREML_MODELS="${COMPILED_COREML_MODELS:-$BUILD_DIR/compiled-coreml-models}"
FFMPEG_CACHE="${FFMPEG_CACHE:-$BUILD_DIR/ffmpeg-static}"
MIOH_BUILD_UV_CACHE_DIR="${MIOH_BUILD_UV_CACHE_DIR:-$BUILD_DIR/uv-cache}"
PREVIEW_ENCODER_TARGET="arm64-apple-macosx26.0"

rm -rf "$APP" "$BUILD_DIR/Lada.app"
rm -f "$DMG" "$BUILD_DIR/Lada-0.11.0-unsigned.dmg" "$BUILD_DIR/mioh-0.11.0-unsigned.dmg"
mkdir -p "$CONTENTS/MacOS" "$RESOURCES/bin" "$RESOURCES/models"

typeset -a APP_SWIFT_FLAGS
APP_SWIFT_FLAGS=()
if [[ "$COREAI_DISTRIBUTION" == "portable" ]]; then
  APP_SWIFT_FLAGS+=(-D MIOH_PORTABLE_COREAI)
fi
typeset -a SWIFT_SUBPROCESS_FLAGS
SWIFT_SUBPROCESS_FLAGS=()
if [[ "${MIOH_DISABLE_SWIFT_SANDBOX:-0}" == "1" ]]; then
  SWIFT_SUBPROCESS_FLAGS+=(-disable-sandbox)
fi

xcrun swiftc \
  "${SWIFT_SUBPROCESS_FLAGS[@]}" \
  -O \
  -parse-as-library \
  -target arm64-apple-macosx26.0 \
  -framework AppKit \
  -framework SwiftUI \
  -framework AVFoundation \
  -framework AVKit \
  -framework CoreMedia \
  -framework CoreVideo \
  -framework Metal \
  -framework Network \
  -framework QuickLookThumbnailing \
  -framework Security \
  -framework SceneKit \
  -framework UniformTypeIdentifiers \
  -framework WebKit \
  "${APP_SWIFT_FLAGS[@]}" \
  "$REMOTE_APP_SOURCE_DIR/IPadBrowserLibraryStore.swift" \
  "$REMOTE_APP_SOURCE_DIR/IPadWebMediaDiscovery.swift" \
  "$REMOTE_APP_SOURCE_DIR/IPadMediaURLResolver.swift" \
  "$REMOTE_APP_SOURCE_DIR/IPadAuthenticatedMediaProxy.swift" \
  "$REMOTE_APP_SOURCE_DIR/IPadMPEGTSRemuxer.swift" \
  "$REMOTE_APP_SOURCE_DIR/IPadInteractiveMediaBrowser.swift" \
  "$PACKAGE_DIR/MacChildProcessPipe.swift" \
  "$PACKAGE_DIR/MacNativeExportBatch.swift" \
  "$PACKAGE_DIR/InputPanelThumbnailCache.swift" \
  "$PACKAGE_DIR/MiohVideoRangeSelection.swift" \
  "$PACKAGE_DIR/MiohSceneRestoration.swift" \
  "$PACKAGE_DIR/ROIRefinePackPresets.swift" \
  "$PACKAGE_DIR/MiohApp.swift" \
  "$PACKAGE_DIR/MacMediaBrowser.swift" \
  "$PACKAGE_DIR/MacHLSAVFoundationCapture.swift" \
  "$PACKAGE_DIR/MacHLSAudio.swift" \
  "$PACKAGE_DIR/MacHLSRealtimePipeline.swift" \
  "$PACKAGE_DIR/RealtimePlayer.swift" \
  "$PACKAGE_DIR/RemoteControlServer.swift" \
  "$PACKAGE_DIR/RemoteStreamingCoordinator.swift" \
  "$PACKAGE_DIR/RemoteClusterService.swift" \
  "$PACKAGE_DIR/RemoteClusterHTTPTransfer.swift" \
  "$PACKAGE_DIR/MiohClusterController.swift" \
  -o "$CONTENTS/MacOS/mioh"
xcrun swiftc \
  "${SWIFT_SUBPROCESS_FLAGS[@]}" \
  -O \
  -parse-as-library \
  -target "$PREVIEW_ENCODER_TARGET" \
  -framework Accelerate \
  -framework AVFoundation \
  -framework CoreVideo \
  -framework VideoToolbox \
  "$PACKAGE_DIR/PreviewVideoToolboxEncoder.swift" \
  -o "$RESOURCES/bin/mioh-preview-videotoolbox-encoder"
xcrun swiftc \
  "${SWIFT_SUBPROCESS_FLAGS[@]}" \
  -O \
  -parse-as-library \
  -D MIOH_NATIVE_PREVIEW_PIPELINE \
  "${APP_SWIFT_FLAGS[@]}" \
  -target arm64-apple-macosx27.0 \
  -framework Accelerate \
  -framework AVFoundation \
  -framework CoreAI \
  -framework CoreImage \
  -framework CoreML \
  -framework CoreVideo \
  -framework VideoToolbox \
  "$ROOT/packages/MiohRemoteKit/Sources/MiohRemoteKit/MiohHTTPRangeAsset.swift" \
  "$PACKAGE_DIR/MacChildProcessPipe.swift" \
  "$PACKAGE_DIR/PreviewVideoToolboxEncoder.swift" \
  -framework ImageIO \
  "$PACKAGE_DIR/SwiftVRNativeClip.swift" \
  "$PACKAGE_DIR/SwiftVRInlineEnhancer.swift" \
  "$PACKAGE_DIR/ROIRefineSceneEnhancer.swift" \
  "$PACKAGE_DIR/ROIRefineSurroundingsColour.swift" \
  "$PACKAGE_DIR/ROIRefineRestorationColour.swift" \
  "$PACKAGE_DIR/ROIRefineMosaicBlock.swift" \
  "$PACKAGE_DIR/ROIRefineMaskStabilizer.swift" \
  "$PACKAGE_DIR/DistilledROIEnhancer.swift" \
  "$PACKAGE_DIR/ROIEnhancerFrameSmoothing.swift" \
  "$PACKAGE_DIR/MosaicLabelFieldTracker.swift" \
  "$PACKAGE_DIR/CelfNetObjectDecoder.swift" \
  "$PACKAGE_DIR/DetectionMaskJSON.swift" \
  "$PACKAGE_DIR/NativePreviewPipeline.swift" \
  -o "$RESOURCES/bin/mioh-native-coreai-preview"
xcrun swiftc \
  "${SWIFT_SUBPROCESS_FLAGS[@]}" \
  -O \
  -parse-as-library \
  -target arm64-apple-macosx27.0 \
  -framework CoreAI \
  "$PACKAGE_DIR/CoreAIRunner.swift" \
  -o "$RESOURCES/bin/lada-coreai-runner"
VARIABLE_RUNNER_SOURCE="$PACKAGE_DIR/VariableBasicVSRPPChunk6Runner.swift"
xcrun swiftc \
  "${SWIFT_SUBPROCESS_FLAGS[@]}" \
  -O \
  -parse-as-library \
  -target arm64-apple-macosx27.0 \
  -framework CoreAI \
  -framework Metal \
  "$VARIABLE_RUNNER_SOURCE" \
  -o "$RESOURCES/bin/lada-basicvsrpp-variable-runner"
if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  xcrun swiftc \
    "${SWIFT_SUBPROCESS_FLAGS[@]}" \
    -O \
    -parse-as-library \
    -target arm64-apple-macosx27.0 \
    -framework CoreAI \
    -framework CoreML \
    "$PACKAGE_DIR/DedicatedModelVerifier.swift" \
    -o "$RESOURCES/bin/mioh-dedicated-model-verifier"
fi

cp "$PACKAGE_DIR/Info.plist" "$CONTENTS/Info.plist"
if [[ -d "$PACKAGE_DIR/Localizations" ]]; then
  for localization in "$PACKAGE_DIR/Localizations"/*.lproj(N); do
    ditto "$localization" "$RESOURCES/${localization:t}"
  done
fi
if [[ "$MIOH_BUNDLE_PYTHON_RUNTIME" == 1 ]]; then
  ditto "$PYTHON_SOURCE" "$RESOURCES/runtime"
  mkdir -p "$RESOURCES/runtime/lib/python3.12/site-packages"
  rsync -a --exclude '.DS_Store' \
    "$SITE_PACKAGES/" "$RESOURCES/runtime/lib/python3.12/site-packages/"
  rm -f "$RESOURCES/runtime/lib/python3.12/site-packages"/__editable__.lada-*.pth(N)
  rm -f "$RESOURCES/runtime/lib/python3.12/site-packages"/__editable___lada_*_finder.py(N)
  rm -f "$RESOURCES/runtime/lib/python3.12/site-packages/_virtualenv.pth"
  rm -f "$RESOURCES/runtime/lib/python3.12/site-packages/_virtualenv.py"
  rm -rf "$RESOURCES/runtime/lib/python3.12/site-packages"/lada-*.dist-info(N)
  UV_CACHE_DIR="$MIOH_BUILD_UV_CACHE_DIR" uv pip install \
    --python "$RESOURCES/runtime/bin/python3.12" \
    --break-system-packages \
    --no-deps \
    --no-build-isolation \
    --reinstall \
    "$ROOT"
  cp "$ROOT/process_video_parallel.py" \
    "$RESOURCES/runtime/lib/python3.12/site-packages/process_video_parallel.py"
  cp "$PACKAGE_DIR/mioh_preview_worker.py" \
    "$RESOURCES/runtime/lib/python3.12/site-packages/mioh_preview_worker.py"
  rm -f "$RESOURCES/runtime/lib/python3.12/site-packages"/lada-*.dist-info/direct_url.json(N)
  # The installed console wrappers are not used by the application and have
  # build-machine absolute shebangs. Keep the bundled runtime self-contained
  # without publishing those paths in the Universal image.
  rm -f "$RESOURCES/runtime/bin/lada" "$RESOURCES/runtime/bin/lada-cli"
  sysconfig_data="$RESOURCES/runtime/lib/python3.12/_sysconfigdata__darwin_darwin.py"
  if [[ -f "$sysconfig_data" ]]; then
    sed -i '' \
      -e "s|$PYTHON_SOURCE|/opt/mioh/python3.12|g" \
      -e "s|$HOME|/Users/example|g" \
      "$sysconfig_data"
  fi
fi
mkdir -p "$FFMPEG_CACHE"
if [[ ! -x "$FFMPEG_CACHE/ffmpeg" ]]; then
  curl -fL --retry 3 \
    -o "$FFMPEG_CACHE/ffmpeg.zip" \
    https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/release/ffmpeg.zip
  ditto -x -k "$FFMPEG_CACHE/ffmpeg.zip" "$FFMPEG_CACHE/ffmpeg-unpacked"
  mv "$FFMPEG_CACHE/ffmpeg-unpacked/ffmpeg" "$FFMPEG_CACHE/ffmpeg"
fi
if [[ ! -x "$FFMPEG_CACHE/ffprobe" ]]; then
  curl -fL --retry 3 \
    -o "$FFMPEG_CACHE/ffprobe.zip" \
    https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/release/ffprobe.zip
  ditto -x -k "$FFMPEG_CACHE/ffprobe.zip" "$FFMPEG_CACHE/ffprobe-unpacked"
  mv "$FFMPEG_CACHE/ffprobe-unpacked/ffprobe" "$FFMPEG_CACHE/ffprobe"
fi
cp "$FFMPEG_CACHE/ffmpeg" "$RESOURCES/bin/ffmpeg"
cp "$FFMPEG_CACHE/ffprobe" "$RESOURCES/bin/ffprobe"

MODEL_TOOLS_SOURCE="$PACKAGE_DIR/model-tools"
if [[ "$COREAI_DISTRIBUTION" == "portable" && -d "$MODEL_TOOLS_SOURCE" ]]; then
  mkdir -p "$RESOURCES/model-tools/scripts"
  ditto "$MODEL_TOOLS_SOURCE" "$RESOURCES/model-tools"
  # Ship only conversion entry points and their local imports. The development
  # scripts directory also contains experiments and media-specific diagnostics
  # which must never be included in a public application.
  portable_apple_scripts=(
    __init__.py
    basicvsrpp_coreai_kernels.py
    benchmark_basicvsrpp_variable_coreai.py
    export_basicvsrpp_coreai.py
    export_basicvsrpp_variable_chunk6.py
    export_v4_fast_coreai.py
    export_v4_fast_coreml.py
    swiftvr_imports.py
    export_swiftvr_components_coreml.py
    export_swiftvr_dit_group_coreml.py
    probe_swiftvr_dit_block_coreml.py
    probe_swiftvr_reae_coreml.py
    probe_swiftvr_reae_state_coreml.py
    probe_swiftvr_reae_decoder_state_coreml.py
    export_ltx23_dit_block_coreai.py
    export_ltx23_roi_refine_constants.py
    run_ltx23_roi_refine_coreai.py
    prepare_roi_mxfp8_layer.py
    combine_roi_mxfp8_layers.py
    assemble_roi_mxfp8_pack.py
    assemble_roi_baked_pack.py
    assemble_kiyo_ltx_int8_pack.py
    probe_coreai_mx_metal.py
  )
  mkdir -p "$RESOURCES/model-tools/scripts/apple"
  for script in "${portable_apple_scripts[@]}"; do
    cp "$ROOT/scripts/apple/$script" \
      "$RESOURCES/model-tools/scripts/apple/$script"
  done
chmod +x \
    "$RESOURCES/model-tools/download-mioh-models.zsh" \
    "$RESOURCES/model-tools/convert-mioh-models.zsh" \
    "$RESOURCES/model-tools/install-swiftvr-models.zsh" \
    "$RESOURCES/model-tools/install-roi-refine.zsh" \
    "$RESOURCES/model-tools/build-roi-refine-v6.zsh" \
    "$RESOURCES/model-tools/build-roi-refine-v14d.zsh" \
    "$RESOURCES/model-tools/build-kiyo-ltx-int8.zsh"
  # The ROI Refine server that reads INT8 packs (built from mioh-labs/ltx-video-swift-mlx): a folder with bin/ and
  # kernels-direct.metallib. build-kiyo-ltx-int8.zsh uses it unless --support names another. Not set: none is shipped.
  if [[ -n "${MIOH_ROI_SERVER_DIR:-}" ]]; then
    for server_file in bin/ltx-video bin/ltx-video-native bin/mlx-swift_Cmlx.bundle kernels-direct.metallib LICENSE; do
      if [[ ! -e "$MIOH_ROI_SERVER_DIR/$server_file" ]]; then
        print -u2 "MIOH_ROI_SERVER_DIR lacks $server_file: $MIOH_ROI_SERVER_DIR"
        exit 1
      fi
    done
    if ! LC_ALL=C grep -aq "mioh-int8-affine-v1" "$MIOH_ROI_SERVER_DIR/bin/ltx-video-native"; then
      print -u2 "MIOH_ROI_SERVER_DIR holds a server that does not read INT8 packs: $MIOH_ROI_SERVER_DIR"
      exit 1
    fi
    ditto "$MIOH_ROI_SERVER_DIR" "$RESOURCES/model-tools/roi-refine-server"
    chmod +x "$RESOURCES/model-tools/roi-refine-server/bin/ltx-video" \
      "$RESOURCES/model-tools/roi-refine-server/bin/ltx-video-native"
  fi
fi

if [[ "$MIOH_MODELESS_DISTRIBUTION" != 1 ]]; then

if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  RFDETR_SOURCE_ASSETS=(
    rfdetr-v6-576-fp32.aimodel
    rfdetr-v6-large-768-fp32.aimodel
  )
  for asset in "${RFDETR_SOURCE_ASSETS[@]}"; do
    if [[ -d "$ROOT/model_weights/$asset" ]]; then
      ditto "$ROOT/model_weights/$asset" "$RESOURCES/models/$asset"
    fi
  done
fi
COREML_DETECTION_ASSETS=(
  lada_mosaic_detection_model_v2.mlpackage
  lada_mosaic_detection_model_v3.1_fast.mlpackage
  lada_mosaic_detection_model_v3.1_accurate.mlpackage
  lada_mosaic_detection_model_v4_fast.mlpackage
  lada_mosaic_detection_model_v4_accurate.mlpackage
  lada_mosaic_detection_model_vr_v2_accurate.mlpackage
)
if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  COREML_DETECTION_ASSETS+=(
    rfdetr-v6-576-fp32.mlpackage
    rfdetr-v6-large-768-fp32.mlpackage
  )
fi
if [[ -d "$ROOT/model_weights/celfnet-o2-epoch09.mlpackage" ]]; then
  COREML_DETECTION_ASSETS+=(celfnet-o2-epoch09.mlpackage)
fi
mkdir -p "$COMPILED_COREML_MODELS"
for package in "${COREML_DETECTION_ASSETS[@]}"; do
  source_model="$ROOT/model_weights/$package"
  compiled_name="${package:r}.mlmodelc"
  compiled_model="$COMPILED_COREML_MODELS/$compiled_name"
  if [[ ! -d "$compiled_model" || "$source_model" -nt "$compiled_model" ]]; then
    rm -rf "$compiled_model"
    xcrun coremlcompiler compile "$source_model" "$COMPILED_COREML_MODELS"
  fi
  ditto "$compiled_model" "$RESOURCES/models/$compiled_name"
done
if [[ -f "$ROOT/model_weights/celfnet-o2-epoch09.provenance.json" ]]; then
  cp "$ROOT/model_weights/celfnet-o2-epoch09.provenance.json" "$RESOURCES/models/"
fi

# Private experimental weights are included only on explicit local builds.
# Never pick up a Desktop checkpoint or a stale cached model automatically.
if [[ -n "${MIOH_ROI_DISTILL_COREML_MODEL:-}" ]]; then
  if [[ ! -d "$MIOH_ROI_DISTILL_COREML_MODEL" || "${MIOH_ROI_DISTILL_COREML_MODEL:e}" != "mlmodelc" ]]; then
    print -u2 "MIOH_ROI_DISTILL_COREML_MODEL must be an explicitly compiled .mlmodelc directory"
    exit 2
  fi
  ditto "$MIOH_ROI_DISTILL_COREML_MODEL" "$RESOURCES/models/roi-distill-x2.mlmodelc"
fi
# ROI Distill v2 (random SwiftVR-teacher crops), a second selectable model next to the first; same rules.
if [[ -n "${MIOH_ROI_DISTILL_V2_COREML_MODEL:-}" ]]; then
  if [[ ! -d "$MIOH_ROI_DISTILL_V2_COREML_MODEL" || "${MIOH_ROI_DISTILL_V2_COREML_MODEL:e}" != "mlmodelc" ]]; then
    print -u2 "MIOH_ROI_DISTILL_V2_COREML_MODEL must be an explicitly compiled .mlmodelc directory"
    exit 2
  fi
  ditto "$MIOH_ROI_DISTILL_V2_COREML_MODEL" "$RESOURCES/models/roi-distill-v2-x2.mlmodelc"
fi
# ROI Distill v3 (real 4K teacher pairs, 48x12); same rules.
if [[ -n "${MIOH_ROI_DISTILL_V3_COREML_MODEL:-}" ]]; then
  if [[ ! -d "$MIOH_ROI_DISTILL_V3_COREML_MODEL" || "${MIOH_ROI_DISTILL_V3_COREML_MODEL:e}" != "mlmodelc" ]]; then
    print -u2 "MIOH_ROI_DISTILL_V3_COREML_MODEL must be an explicitly compiled .mlmodelc directory"
    exit 2
  fi
  ditto "$MIOH_ROI_DISTILL_V3_COREML_MODEL" "$RESOURCES/models/roi-distill-v3-x2.mlmodelc"
fi

COREAI_DETECTION_STEMS=(
  lada_mosaic_detection_model_v2
  lada_mosaic_detection_model_v3.1_fast
  lada_mosaic_detection_model_v3.1_accurate
  lada_mosaic_detection_model_v4_fast
  lada_mosaic_detection_model_v4_accurate
  lada_mosaic_detection_model_vr_v2_accurate
)
if [[ "$COREAI_DISTRIBUTION" == "portable" ]]; then
  for stem in "${COREAI_DETECTION_STEMS[@]}"; do
    detection_checkpoint="$ROOT/model_weights/$stem.pt"
    detection_asset="$ROOT/model_weights/$stem-fp16.aimodel"
    if [[ ! -d "$detection_asset" || "$detection_checkpoint" -nt "$detection_asset" ]]; then
      PYTHONPATH="$ROOT" "$LADA_STANDALONE_PYTHON_ENV/bin/python" \
        "$ROOT/scripts/apple/export_v4_fast_coreai.py" \
        --model "$detection_checkpoint" \
        --output "$detection_asset" \
        --allow-overwrite
    fi
  done
fi

COREAI_MODEL_ASSETS=(
  basicvsrpp-v1.2-t18-fp16.aimodel
  basicvsrpp-v1.2-t36-fp16.aimodel
  basicvsrpp-v1.2-t90-fp16.aimodel
  lada_mosaic_detection_model_v2-fp16.aimodel
  lada_mosaic_detection_model_v3.1_fast-fp16.aimodel
  lada_mosaic_detection_model_v3.1_accurate-fp16.aimodel
  lada_mosaic_detection_model_v4_fast-fp16.aimodel
  lada_mosaic_detection_model_v4_accurate-fp16.aimodel
  lada_mosaic_detection_model_vr_v2_accurate-fp16.aimodel
)
VARIABLE_COREAI_ASSETS=(
  spatial6 flow6
  backward_1_start6 backward_1_continue6
  forward_1_start6 forward_1_continue6
  backward_2_start6 backward_2_continue6
  forward_2_start6 forward_2_continue6
  reconstruction6
)
variable_continuations_use_native_state() {
  local source_root="$1"
  local name source_asset inspection state_name
  for name in \
    backward_1_continue6 forward_1_continue6 \
    backward_2_continue6 forward_2_continue6; do
    source_asset="$source_root/basicvsrpp-variable-$name.aimodel"
    [[ -d "$source_asset" ]] || return 1
    inspection="$(xcrun coreai-build inspect "$source_asset" --json 2>/dev/null)" \
      || return 1
    for state_name in state_n1 state_n2 flow_previous; do
      [[ "$inspection" == *"$state_name"* ]] || return 1
    done
  done
}
if [[ "$COREAI_DISTRIBUTION" == "portable" ]]; then
  VARIABLE_COREAI_SOURCE_MODELS="${VARIABLE_COREAI_SOURCE_MODELS:-$BUILD_DIR/variable-basicvsrpp-source}"
  VARIABLE_COREAI_CHECKPOINT="${VARIABLE_COREAI_CHECKPOINT:-$ROOT/model_weights/lada_mosaic_restoration_model_generic_v1.2.pth}"
  if [[ ! -f "$VARIABLE_COREAI_CHECKPOINT" ]]; then
    print -u2 "Missing portable variable restoration checkpoint: $VARIABLE_COREAI_CHECKPOINT"
    exit 1
  fi
  needs_variable_export=0
  for name in "${VARIABLE_COREAI_ASSETS[@]}"; do
    source_asset="$VARIABLE_COREAI_SOURCE_MODELS/basicvsrpp-variable-$name.aimodel"
    if [[ ! -d "$source_asset" \
          || "$VARIABLE_COREAI_CHECKPOINT" -nt "$source_asset" \
          || "$ROOT/scripts/apple/basicvsrpp_coreai_kernels.py" -nt "$source_asset" \
          || "$ROOT/scripts/apple/export_basicvsrpp_variable_chunk6.py" -nt "$source_asset" ]]; then
      needs_variable_export=1
      break
    fi
  done
  if (( ! needs_variable_export )) \
    && ! variable_continuations_use_native_state "$VARIABLE_COREAI_SOURCE_MODELS"; then
    needs_variable_export=1
  fi
  if (( needs_variable_export )); then
    mkdir -p "$VARIABLE_COREAI_SOURCE_MODELS"
    PYTHONPATH="$ROOT" "$LADA_STANDALONE_PYTHON_ENV/bin/python" \
      "$ROOT/scripts/apple/export_basicvsrpp_variable_chunk6.py" \
      --checkpoint "$VARIABLE_COREAI_CHECKPOINT" \
      --output-dir "$VARIABLE_COREAI_SOURCE_MODELS" \
      --native-state-continuations \
      --overwrite
  fi
fi
if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  DEDICATED_COREAI_ASSETS=(
    basicvsrpp-v1.2-t18-fp16.$COREAI_ARCHITECTURE.aimodelc
    basicvsrpp-v1.2-t36-fp16.$COREAI_ARCHITECTURE.aimodelc
    basicvsrpp-v1.2-t90-fp16.$COREAI_ARCHITECTURE.aimodelc
    lada_mosaic_detection_model_v2-fp16.$COREAI_ARCHITECTURE.aimodelc
    lada_mosaic_detection_model_v3.1_fast-fp16.$COREAI_ARCHITECTURE.aimodelc
    lada_mosaic_detection_model_v3.1_accurate-fp16.$COREAI_ARCHITECTURE.aimodelc
    lada_mosaic_detection_model_v4_fast-fp16.$COREAI_ARCHITECTURE.aimodelc
    lada_mosaic_detection_model_v4_accurate-fp16.$COREAI_ARCHITECTURE.aimodelc
    lada_mosaic_detection_model_vr_v2_accurate-fp16.$COREAI_ARCHITECTURE.aimodelc
  )
  if [[ ! -d "$DEDICATED_PREBUILT_MODELS" ]]; then
    print -u2 "Missing native Dedicated model set: $DEDICATED_PREBUILT_MODELS"
    exit 1
  fi
  for asset in "${DEDICATED_COREAI_ASSETS[@]}"; do
    source_model="$DEDICATED_PREBUILT_MODELS/$asset"
    if [[ ! -d "$source_model" ]]; then
      print -u2 "Missing native Dedicated model: $source_model"
      exit 1
    fi
    ditto "$source_model" "$RESOURCES/models/$asset"
  done
  # The public variable identifier is the established pre-large-ROI model.
  # Large-ROI weights and their separate runtime path are not packaged.
  standard_variable_asset="basicvsrpp-v1.2-standard-variable-coreai.$COREAI_ARCHITECTURE.aimodelc"
  active_variable_asset="basicvsrpp-v1.2-variable-coreai.$COREAI_ARCHITECTURE.aimodelc"
  source_standard_variable="$DEDICATED_PREBUILT_MODELS/$standard_variable_asset"
  if [[ ! -d "$source_standard_variable" ]]; then
    print -u2 "Missing standard variable restoration model: $source_standard_variable"
    exit 1
  fi
  ditto "$source_standard_variable" "$RESOURCES/models/$active_variable_asset"
else
  for asset in "${COREAI_MODEL_ASSETS[@]}"; do
    source_model="$ROOT/model_weights/$asset"
    if [[ ! -d "$source_model" ]]; then
      print -u2 "Missing portable Core AI model: $source_model"
      exit 1
    fi
    ditto "$source_model" "$RESOURCES/models/$asset"
  done
  variable_source_collection="$RESOURCES/models/basicvsrpp-v1.2-variable-coreai.aimodel"
  mkdir -p "$variable_source_collection"
  for name in "${VARIABLE_COREAI_ASSETS[@]}"; do
    source_asset="$VARIABLE_COREAI_SOURCE_MODELS/basicvsrpp-variable-$name.aimodel"
    ditto "$source_asset" "$variable_source_collection/${source_asset:t}"
  done
fi

if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  source_metadata="$DEDICATED_PREBUILT_MODELS/basicvsrpp-v1.2-standard-variable-coreai.provenance.json"
  if [[ ! -f "$source_metadata" ]]; then
    print -u2 "Missing standard variable restoration metadata: $source_metadata"
    exit 1
  fi
  cp "$source_metadata" \
    "$RESOURCES/models/basicvsrpp-v1.2-variable-coreai.provenance.json"
else
  # Portable exports retain an auditable checkpoint identity. The Dedicated
  # build copies immutable provenance alongside its prebuilt native assets.
  write_variable_coreai_provenance() {
  "$LADA_STANDALONE_PYTHON_ENV/bin/python" - \
    "$1" "$2" "$3" "$4" "$5" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1])
destination = Path(sys.argv[2])
distribution = sys.argv[3]
hq_asset_count = int(sys.argv[4])
expected_sha256 = sys.argv[5]
digest = hashlib.sha256()
with checkpoint.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
checkpoint_sha256 = digest.hexdigest()
if expected_sha256 and checkpoint_sha256 != expected_sha256:
    raise SystemExit(
        f"checkpoint SHA-256 mismatch: {checkpoint_sha256}; "
        f"expected {expected_sha256}"
    )
payload = {
    "format_version": 1,
    "checkpoint_filename": checkpoint.name,
    "checkpoint_sha256": checkpoint_sha256,
    "checkpoint_size": checkpoint.stat().st_size,
    "distribution": distribution,
    "chunk_size": 6,
    "chunk_asset_count": 11,
    "hq_asset_count": hq_asset_count,
}
destination.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY
  }
  write_variable_coreai_provenance \
    "$VARIABLE_COREAI_CHECKPOINT" \
    "$RESOURCES/models/basicvsrpp-v1.2-variable-coreai.provenance.json" \
    "$COREAI_DISTRIBUTION" \
    0 \
    ""
fi
else
  print "Modeless distribution: skipping bundled model assets and Core ML/Core AI exports"
fi

# Cluster identity is derived from portable source assets, never from the
# machine-specific compiled .aimodelc/.mlmodelc layout. Dedicated Macs and
# portable iPad/Mac Workers can therefore compare the same model identity.
# The variable restorer is one logical model made from exactly eleven source
# assets; its digest is the tree digest of that virtual collection.
CANONICAL_MODEL_MANIFEST="$RESOURCES/models/mioh-cluster-model-identities-v1.json"
if [[ "$MIOH_MODELESS_DISTRIBUTION" == 1 ]]; then
  print "Modeless distribution: skipping cluster model identity manifest"
elif [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  source_manifest="$DEDICATED_PREBUILT_MODELS/mioh-cluster-model-identities-v1.json"
  if [[ ! -f "$source_manifest" ]]; then
    print -u2 "Missing native Dedicated identity manifest: $source_manifest"
    exit 1
  fi
  cp "$source_manifest" "$CANONICAL_MODEL_MANIFEST"
  # The runtime model was renamed to the public variable identifier above.
  # Keep the cluster identity tied to those standard weights and remove the
  # retired implementation-only alias.
  plutil -convert xml1 "$CANONICAL_MODEL_MANIFEST"
  /usr/libexec/PlistBuddy \
    -c 'Delete :models:basicvsrpp-v1.2-coreai-variable' \
    "$CANONICAL_MODEL_MANIFEST"
  /usr/libexec/PlistBuddy \
    -c 'Copy :models:basicvsrpp-v1.2-coreai-variable-standard :models:basicvsrpp-v1.2-coreai-variable' \
    "$CANONICAL_MODEL_MANIFEST"
  /usr/libexec/PlistBuddy \
    -c 'Delete :models:basicvsrpp-v1.2-coreai-variable-standard' \
    "$CANONICAL_MODEL_MANIFEST"
  plutil -convert json "$CANONICAL_MODEL_MANIFEST"
else
VARIABLE_COREAI_SOURCE_MODELS="${VARIABLE_COREAI_SOURCE_MODELS:-$BUILD_DIR/variable-basicvsrpp-source}"
canonical_standard_variable_root=""
VARIABLE_COREAI_CHECKPOINT="${VARIABLE_COREAI_CHECKPOINT:-$ROOT/model_weights/lada_mosaic_restoration_model_generic_v1.2.pth}"
CANONICAL_VARIABLE_ASSETS=(
  spatial6 flow6
  backward_1_start6 backward_1_continue6
  forward_1_start6 forward_1_continue6
  backward_2_start6 backward_2_continue6
  forward_2_start6 forward_2_continue6
  reconstruction6
)
needs_canonical_variable_export=0
for name in "${CANONICAL_VARIABLE_ASSETS[@]}"; do
  canonical_source_asset="$VARIABLE_COREAI_SOURCE_MODELS/basicvsrpp-variable-$name.aimodel"
  if [[ ! -d "$canonical_source_asset" \
        || "$VARIABLE_COREAI_CHECKPOINT" -nt "$canonical_source_asset" \
        || "$ROOT/scripts/apple/basicvsrpp_coreai_kernels.py" -nt "$canonical_source_asset" \
        || "$ROOT/scripts/apple/export_basicvsrpp_variable_chunk6.py" -nt "$canonical_source_asset" ]]; then
    needs_canonical_variable_export=1
    break
  fi
done
if (( ! needs_canonical_variable_export )) \
  && ! variable_continuations_use_native_state "$VARIABLE_COREAI_SOURCE_MODELS"; then
  needs_canonical_variable_export=1
fi
if (( needs_canonical_variable_export )); then
  if [[ ! -f "$VARIABLE_COREAI_CHECKPOINT" ]]; then
    print -u2 "Missing checkpoint required for cluster identity manifest: $VARIABLE_COREAI_CHECKPOINT"
    exit 1
  fi
  mkdir -p "$VARIABLE_COREAI_SOURCE_MODELS"
  PYTHONPATH="$ROOT" "$LADA_STANDALONE_PYTHON_ENV/bin/python" \
    "$ROOT/scripts/apple/export_basicvsrpp_variable_chunk6.py" \
    --checkpoint "$VARIABLE_COREAI_CHECKPOINT" \
    --output-dir "$VARIABLE_COREAI_SOURCE_MODELS" \
    --native-state-continuations \
    --overwrite
fi

"$LADA_STANDALONE_PYTHON_ENV/bin/python" - \
  "$ROOT/model_weights" \
  "$VARIABLE_COREAI_SOURCE_MODELS" \
  "$canonical_standard_variable_root" \
  "$CANONICAL_MODEL_MANIFEST" <<'PY'
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

weights = Path(sys.argv[1])
variable_root = Path(sys.argv[2])
standard_variable_root = Path(sys.argv[3]) if sys.argv[3] else None
destination = Path(sys.argv[4])


def update_file(digest, path):
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def tree_digest(root):
    if root.is_symlink():
        raise SystemExit(f"canonical model asset contains symlink: {root}")
    digest = hashlib.sha256()
    if root.is_file():
        update_file(digest, root)
        return digest.hexdigest()
    if not root.is_dir():
        raise SystemExit(f"canonical model asset is missing: {root}")
    entries = []
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise SystemExit(f"canonical model asset contains symlink: {candidate}")
        if candidate.is_file():
            relative = unicodedata.normalize("NFC", candidate.relative_to(root).as_posix())
            entries.append((relative, candidate))
    entries.sort(key=lambda item: item[0].encode("utf-8"))
    if len({relative for relative, _ in entries}) != len(entries):
        raise SystemExit(f"canonical model asset has duplicate normalized paths: {root}")
    for relative, candidate in entries:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        update_file(digest, candidate)
        digest.update(b"\0")
    return digest.hexdigest()


def collection_digest(assets):
    digest = hashlib.sha256()
    entries = []
    for asset in assets:
        if asset.is_symlink() or not asset.is_dir():
            raise SystemExit(f"canonical variable asset is invalid: {asset}")
        for candidate in asset.rglob("*"):
            if candidate.is_symlink():
                raise SystemExit(f"canonical variable asset contains symlink: {candidate}")
            if candidate.is_file():
                relative = unicodedata.normalize(
                    "NFC", f"{asset.name}/{candidate.relative_to(asset).as_posix()}"
                )
                entries.append((relative, candidate))
    entries.sort(key=lambda item: item[0].encode("utf-8"))
    if len({relative for relative, _ in entries}) != len(entries):
        raise SystemExit("canonical variable collection has duplicate normalized paths")
    for relative, candidate in entries:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        update_file(digest, candidate)
        digest.update(b"\0")
    return digest.hexdigest()


models = {}


def add(model_id, source, *, required=True, asset_type="source-tree"):
    path = weights / source
    if not path.exists():
        if required:
            raise SystemExit(f"canonical source asset is missing for {model_id}: {path}")
        return
    models[model_id] = {
        "sha256": tree_digest(path),
        "asset_type": asset_type,
        "source_assets": [source],
    }


add("basicvsrpp-v1.2-coreai", "basicvsrpp-v1.2-t18-fp16.aimodel")
add("basicvsrpp-v1.2-coreai-t36", "basicvsrpp-v1.2-t36-fp16.aimodel")
add("basicvsrpp-v1.2-coreai-t90", "basicvsrpp-v1.2-t90-fp16.aimodel")

variable_names = [
    "spatial6", "flow6",
    "backward_1_start6", "backward_1_continue6",
    "forward_1_start6", "forward_1_continue6",
    "backward_2_start6", "backward_2_continue6",
    "forward_2_start6", "forward_2_continue6",
    "reconstruction6",
]
variable_assets = [variable_root / f"basicvsrpp-variable-{name}.aimodel" for name in variable_names]
models["basicvsrpp-v1.2-coreai-variable"] = {
    "sha256": collection_digest(variable_assets),
    "asset_type": "source-collection",
    "source_assets": [asset.name for asset in variable_assets],
}
if standard_variable_root is not None:
    standard_variable_assets = [
        standard_variable_root / f"basicvsrpp-variable-{name}.aimodel"
        for name in variable_names
    ]
    models["basicvsrpp-v1.2-coreai-variable-standard"] = {
        "sha256": collection_digest(standard_variable_assets),
        "asset_type": "source-collection",
        "source_assets": [asset.name for asset in standard_variable_assets],
    }

detection_stems = {
    "v2": "lada_mosaic_detection_model_v2",
    "v3.1-fast": "lada_mosaic_detection_model_v3.1_fast",
    "v3.1-accurate": "lada_mosaic_detection_model_v3.1_accurate",
    "v4-fast": "lada_mosaic_detection_model_v4_fast",
    "v4-accurate": "lada_mosaic_detection_model_v4_accurate",
    "vr-v2-accurate": "lada_mosaic_detection_model_vr_v2_accurate",
}
for model_id, stem in detection_stems.items():
    add(f"{model_id}-coreai", f"{stem}-fp16.aimodel")
    add(f"{model_id}-coreml", f"{stem}.mlpackage")

optional_assets = {
    "jasna-v6-coreai": "rfdetr-v6-576-fp32.aimodel",
    "jasna-v6-coreml": "rfdetr-v6-576-fp32.mlpackage",
    "jasna-v6-large-coreai": "rfdetr-v6-large-768-fp32.aimodel",
    "jasna-v6-large-coreml": "rfdetr-v6-large-768-fp32.mlpackage",
}
for model_id, source in optional_assets.items():
    add(model_id, source, required=False)
payload = {
    "format_version": 1,
    "digest_algorithm": "sha256-tree-v1",
    "models": dict(sorted(models.items())),
}
destination.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY
fi

# Both Dedicated and portable distributions may carry CELF-Net, so append its
# identity after their different manifest branches.
if [[ "$MIOH_MODELESS_DISTRIBUTION" != 1 ]]; then
  "$LADA_STANDALONE_PYTHON_ENV/bin/python" - \
    "$CANONICAL_MODEL_MANIFEST" \
    "$ROOT/model_weights/celfnet-o2-epoch09.mlpackage" <<'PY'
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

destination = Path(sys.argv[1])
manifest = json.loads(destination.read_text(encoding="utf-8"))
optional = Path(sys.argv[2])
if optional.is_dir():
    digest = hashlib.sha256()
    entries = []
    for candidate in optional.rglob("*"):
        if candidate.is_symlink():
            raise SystemExit(f"CELF-Net source contains symlink: {candidate}")
        if candidate.is_file():
            relative = unicodedata.normalize("NFC", candidate.relative_to(optional).as_posix())
            entries.append((relative, candidate))
    for relative, candidate in sorted(entries, key=lambda item: item[0].encode("utf-8")):
        digest.update(relative.encode("utf-8")); digest.update(b"\0")
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    manifest["models"]["celfnet-o2-coreml"] = {
        "sha256": digest.hexdigest(), "asset_type": "source-tree",
        "source_assets": [optional.name],
    }
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
fi

cp "$ROOT/LICENSE.md" "$RESOURCES/LICENSE.md"
ditto "$ROOT/LICENSES" "$RESOURCES/LICENSES"

if [[ -n "${MIOH_PREBUILT_APP_ICON:-}" ]]; then
  ditto "$MIOH_PREBUILT_APP_ICON" "$RESOURCES/AppIcon.icns"
else
  ICONSET="$BUILD_DIR/AppIcon.iconset"
  rm -rf "$ICONSET"
  mkdir -p "$ICONSET"
  SOURCE_ICON="$ROOT/lada/gui/icons/mioh-icon.png"
  for spec in "16 icon_16x16" "32 icon_16x16@2x" "32 icon_32x32" \
              "64 icon_32x32@2x" "128 icon_128x128" "256 icon_128x128@2x" \
              "256 icon_256x256" "512 icon_256x256@2x" "512 icon_512x512" \
              "1024 icon_512x512@2x"; do
    size="${spec%% *}"
    name="${spec#* }"
    sips -z "$size" "$size" "$SOURCE_ICON" --out "$ICONSET/$name.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$RESOURCES/AppIcon.icns"
fi

chmod +x "$CONTENTS/MacOS/mioh" \
  "$RESOURCES/bin/ffmpeg" "$RESOURCES/bin/ffprobe" \
  "$RESOURCES/bin/mioh-preview-videotoolbox-encoder" \
  "$RESOURCES/bin/lada-coreai-runner" \
  "$RESOURCES/bin/lada-basicvsrpp-variable-runner"
chmod +x "$RESOURCES/bin/mioh-native-coreai-preview"
if [[ "$MIOH_BUNDLE_PYTHON_RUNTIME" == 1 ]]; then
  chmod +x "$RESOURCES/runtime/bin/python3.12"
fi
if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  chmod +x \
    "$RESOURCES/bin/mioh-dedicated-model-verifier"
fi

if [[ "$MIOH_MODELESS_DISTRIBUTION" == 1 ]]; then
  print "Skipping model smoke tests for modeless distribution"
elif [[ "${MIOH_SKIP_HARDWARE_SMOKE:-0}" == "1" ]]; then
  print "Skipping MPS/Core AI hardware smoke tests by request"
elif [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  "$RESOURCES/bin/mioh-dedicated-model-verifier" \
    "$RESOURCES/models" \
    "$COREAI_ARCHITECTURE"
else
  env -u LADA_COREAI_ARCHITECTURE -u LADA_COREAI_SWIFT_RUNNER \
    PYTHONPATH="$ROOT" \
    LADA_MODEL_WEIGHTS_DIR="$RESOURCES/models" \
    "$LADA_STANDALONE_PYTHON_ENV/bin/python" \
    "$PACKAGE_DIR/verify_coreai_models.py" \
    --resources "$RESOURCES" \
    --distribution "$COREAI_DISTRIBUTION" \
    --architecture "$COREAI_ARCHITECTURE" \
    --smoke-model basicvsrpp-v1.2-coreai
fi

if [[ "$COREAI_DISTRIBUTION" == "dedicated" ]]; then
  dedicated_python_files=("$APP"/**/*.(py|pyc|pyo)(N))
  if (( ${#dedicated_python_files[@]} )); then
    print -u2 "Dedicated app unexpectedly contains Python files:"
    print -u2 -- "${(F)dedicated_python_files}"
    exit 1
  fi
  dedicated_python_weights=("$RESOURCES/models"/**/*.pth(N))
  if (( ${#dedicated_python_weights[@]} )); then
    print -u2 "Dedicated app unexpectedly contains Python checkpoints:"
    print -u2 -- "${(F)dedicated_python_weights}"
    exit 1
  fi
fi

if [[ "$COREAI_DISTRIBUTION" == "portable" ]]; then
  required_portable_files=(
    "$RESOURCES/runtime/bin/python3.12"
    "$RESOURCES/model-tools/convert-mioh-models.zsh"
    "$RESOURCES/model-tools/download-mioh-models.zsh"
    "$RESOURCES/model-tools/install-swiftvr-models.zsh"
    "$RESOURCES/model-tools/install-roi-refine.zsh"
    "$RESOURCES/model-tools/build-roi-refine-v6.zsh"
    "$RESOURCES/model-tools/build-roi-refine-v14d.zsh"
    "$RESOURCES/model-tools/build-kiyo-ltx-int8.zsh"
    "$RESOURCES/model-tools/scripts/apple/export_ltx23_dit_block_coreai.py"
    "$RESOURCES/model-tools/scripts/apple/prepare_roi_mxfp8_layer.py"
    "$RESOURCES/model-tools/scripts/apple/assemble_roi_baked_pack.py"
    "$RESOURCES/model-tools/scripts/apple/assemble_kiyo_ltx_int8_pack.py"
    "$RESOURCES/model-tools/scripts/apple/probe_coreai_mx_metal.py"
    "$RESOURCES/model-tools/scripts/apple/export_ltx23_roi_refine_constants.py"
    "$RESOURCES/model-tools/scripts/apple/run_ltx23_roi_refine_coreai.py"
    "$RESOURCES/model-tools/scripts/apple/export_swiftvr_components_coreml.py"
    "$RESOURCES/model-tools/scripts/apple/export_swiftvr_dit_group_coreml.py"
    "$RESOURCES/model-tools/scripts/apple/swiftvr_imports.py"
    "$RESOURCES/model-tools/scripts/apple/probe_swiftvr_reae_state_coreml.py"
    "$RESOURCES/model-tools/scripts/apple/probe_swiftvr_reae_decoder_state_coreml.py"
    "$RESOURCES/model-tools/scripts/apple/export_basicvsrpp_coreai.py"
    "$RESOURCES/model-tools/scripts/apple/export_basicvsrpp_variable_chunk6.py"
    "$RESOURCES/model-tools/scripts/apple/export_v4_fast_coreai.py"
    "$RESOURCES/model-tools/scripts/apple/export_v4_fast_coreml.py"
  )
  for required_file in "${required_portable_files[@]}"; do
    if [[ ! -e "$required_file" ]]; then
      print -u2 "Portable build is missing required conversion resource: $required_file"
      exit 1
    fi
  done
  PYTHONHOME="$RESOURCES/runtime" \
  PYTHONPATH="$RESOURCES/runtime/lib/python3.12/site-packages:$RESOURCES/model-tools/scripts/apple:$RESOURCES/model-tools/scripts" \
    "$RESOURCES/runtime/bin/python3.12" -c \
    'import coreai, coremltools, torch; print("Packaged conversion runtime OK")'
fi

if [[ "$MIOH_BUNDLE_PYTHON_RUNTIME" == 1 ]]; then
  find "$RESOURCES/runtime" -type d -name '__pycache__' -prune -exec rm -rf {} +
  find "$RESOURCES/runtime" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
  rm -rf \
    "$RESOURCES/runtime/lib/python3.12/site-packages/rfdetr" \
    "$RESOURCES/runtime/lib/python3.12/site-packages/lada/models/rfdetr" \
    "$RESOURCES/runtime/lib/python3.12/site-packages"/rfdetr-*.dist-info(N)
  rm -f "$RESOURCES/runtime/bin/rfdetr"
  rm -rf \
    "$RESOURCES/runtime/bin/pip" \
    "$RESOURCES/runtime/bin/pip3" \
    "$RESOURCES/runtime/bin/pip3.12" \
    "$RESOURCES/runtime/lib/python3.12/site-packages/pip" \
    "$RESOURCES/runtime/lib/python3.12/site-packages"/pip-*.dist-info(N) \
    "$RESOURCES/runtime/lib/python3.12/site-packages/setuptools" \
    "$RESOURCES/runtime/lib/python3.12/site-packages"/setuptools-*.dist-info(N) \
    "$RESOURCES/runtime/lib/python3.12/site-packages/wheel" \
    "$RESOURCES/runtime/lib/python3.12/site-packages"/wheel-*.dist-info(N) \
    "$RESOURCES/runtime/lib/python3.12/site-packages/tests" \
    "$RESOURCES/runtime/lib/python3.12/site-packages/test" \
    "$RESOURCES/runtime/lib/python3.12/site-packages/yapftests"
fi

codesign --force --deep --sign - "$APP"

if [[ "${MIOH_SKIP_DMG:-0}" == 1 ]]; then
  print "App: $APP"
  exit 0
fi

DMG_ROOT="$BUILD_DIR/dmg-root"
rm -f "$DMG"
rm -rf "$DMG_ROOT"
mkdir -p "$DMG_ROOT"
ditto "$APP" "$DMG_ROOT/$APP_BASENAME.app"
ln -s /Applications "$DMG_ROOT/Applications"
if [[ "$INCLUDE_USER_MANUAL" == 1 ]]; then
  if [[ ! -f "$USER_MANUAL_PDF" ]]; then
    print -u2 "Missing mioh user manual: $USER_MANUAL_PDF"
    print -u2 "Generate it with scripts/docs/build_mioh_manual_pdf.py before building."
    exit 1
  fi
  cp "$USER_MANUAL_PDF" "$DMG_ROOT/mioh ユーザーマニュアル.pdf"
fi
if [[ -d "$RESOURCES/model-tools" ]]; then
  ditto "$RESOURCES/model-tools" "$DMG_ROOT/model-tools"
  ln -s "model-tools/download-mioh-models.zsh" "$DMG_ROOT/download-mioh-models.zsh"
  ln -s "model-tools/convert-mioh-models.zsh" "$DMG_ROOT/convert-mioh-models.zsh"
  ln -s "model-tools/install-swiftvr-models.zsh" "$DMG_ROOT/install-swiftvr-models.zsh"
  ln -s "model-tools/install-roi-refine.zsh" "$DMG_ROOT/install-roi-refine.zsh"
  ln -s "model-tools/build-roi-refine-v14d.zsh" "$DMG_ROOT/build-roi-refine-v14d.zsh"
  ln -s "model-tools/build-kiyo-ltx-int8.zsh" "$DMG_ROOT/build-kiyo-ltx-int8.zsh"
fi
diskutil image create from \
  --volumeName "$APP_BASENAME" \
  --format UDZO \
  "$DMG_ROOT" \
  "$DMG"

print "App: $APP"
print "DMG: $DMG"
