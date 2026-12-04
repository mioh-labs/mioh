# mioh model tools

The maintainer build and release procedure is documented in
[`docs/mioh-universal-build-release-runbook.md`](../../../../docs/mioh-universal-build-release-runbook.md).
It includes the required bundled-runtime conversion checks and the clean-Mac
acceptance test.

The universal DMG does not bundle model weights. Install the app first, then run
these scripts from the mounted DMG or from this folder.

Recommended first run:

```zsh
./download-mioh-models.zsh --app /Applications/mioh-universal.app
./convert-mioh-models.zsh --app /Applications/mioh-universal.app
```

The downloader writes source weights into:

```text
/Applications/mioh-universal.app/Contents/Resources/models
```

The converter then creates the Core ML and Core AI model assets used by the app.
Core AI conversion requires macOS 27 and the packaged Python environment with
`coreai-torch`. Core ML conversion requires the packaged `coremltools` and
`ultralytics` dependencies.

Useful options:

```zsh
./download-mioh-models.zsh --app /Applications/mioh-universal.app --minimal
./convert-mioh-models.zsh --app /Applications/mioh-universal.app --coreml-only
./convert-mioh-models.zsh --app /Applications/mioh-universal.app --coreai-only
```

`--minimal` downloads the standard restoration model and v2/v3.1/v4 detection
models. SwiftVR, ROI Distill and ROI Refine use separately prepared models.
The VR detection checkpoint is not distributed or downloaded by mioh;
the converter only accepts an existing local copy if the user provides one.

## ROI Refine pack (macOS 27+)

ROI Refine uses an external pack that survives app updates. The standard installer downloads the
converted v5 pack from a pinned revision of `okatti/mioh-roi-refine`. Request access there first,
then run `hf auth login` or set `HF_TOKEN`.

```zsh
./install-roi-refine.zsh --app /Applications/mioh-universal.app
```

### v14d packs from the mioh-roi-refine checkpoints

`build-roi-refine-v14d.zsh` builds a pack from one of the three v14d checkpoints on
`okatti/mioh-roi-refine` (the LoRAs are already merged into them):

| `--model` | Steps | Guidance | Notes |
|---|---|---|---|
| `v14d` | 3-8 (8 recommended) | CFG 1, STG 1, rescale 0.7 | slowest, the most detail |
| `v14d-1step` | 1 | CFG 1, STG 0 | fastest |
| `v14d-2step` | 2 | CFG 1, STG 0 | more fine detail than v14d-1step |

```zsh
./build-roi-refine-v14d.zsh --model v14d-2step --fps 29.970
```

The script downloads the 46 GB checkpoint, the ROI Refine server, the PrunaVAED decoder and the
manifests (`support/v14d`, pinned revision), checks them against the repository's `SHA256SUMS`, and
clones a pinned LTX-2 source checkout. It converts the 48 DiT layers to MXFP8 and exports the VAE and
the window constants. Plan for ~70 GiB free with one frame rate and ~3.3 GiB more per extra rate;
the finished pack is about 18 GiB with one rate. Interrupted runs reuse finished files. The pack is
written to `~/Library/Application Support/mioh/ROIRefine/mioh-roi-refine-MODEL-mxfp8` unless `--pack`
is given. The server is built from https://github.com/mioh-labs/ltx-video-swift-mlx.

### v6 pack

If you already have the v6 LoRA, embeddings, server, manifest and Metal library, build the v6 MXFP8
pack locally with the optional converter:

```zsh
./build-roi-refine-v6.zsh --support /path/to/v6-support --fps 29.970
```

The script downloads the ~43 GiB Sulphur 2 distilled checkpoint and a pinned LTX-2 source checkout,
converts the DiT to Core AI and MXFP8, and exports the VAE and the window constants. Plan for ~130 GiB
free with every frame rate (~100 GiB with one). The finished pack is about 65 GiB with every frame
rate. A video at a frame rate you did not prepare cannot use the pack. Interrupted runs reuse finished
files. The pack is written to `~/Library/Application Support/mioh/ROIRefine/mioh-sulphur-v6-step3000-mxfp8`
unless `--pack` is given. Select the printed folder in 復元 → ROIエンハンサー → ROI Refine.
