"""Assemble a kiyo-ltx ROI Refine pack in INT8 (MLX 8-bit affine), with the stock LTX decoder (no PrunaVAED).

kukkiri's kiyo-ltx-v1.1 and v1.2 are an IC-LoRA (rank 128, strength 1.0, no alpha scaling) for the shared LTX-2.5 22B
distilled transformer, which is stored as int8_w8a8 rows with a float32 per-output-channel scale. This script builds the
48 layers straight from those two files, in one pass:

  * the checkpoint's int8 rows are dequantised, the LoRA is added in float32 and the sum is rounded to bf16 (exactly what
    prepare_roi_mxfp8_layer.py --bake-lora does), then the ten block projections are quantised to MLX 8-bit affine
    (one bf16 scale and bias per --group inputs, default 128) with the same rounding rules as mlx.core.quantize, so no
    MLX is needed. A layer's other tensors (norms, gates, modulation) stay bf16 in rest.safetensors;
  * the pack's window constants come from --constants (export_ltx23_roi_refine_constants.py, kiyo's fixed restore
    context and sigmas 1.0, 0.725, 0), the VAE from kiyo's VAE file with the "vae." prefix the server expects;
  * the server (bin/, mxfp8/kernels-direct.metallib) comes from --support. Its launcher is stripped of the PrunaVAED
    settings, no decoder weights are shipped and the manifest says "decoder": "ltx": the stock LTX VAE decoder.

Nothing is written into the inputs: the pack is built in a staging folder next to --output and renamed when complete.

usage: assemble_kiyo_ltx_int8_pack.py --transformer ltx-2.5-22b-distilled-transformer-int8.safetensors
           --lora kiyo-ltx-v1.2-lora.safetensors --prompt-embedding PROMPT --vae kiyo-ltx-v1-vae.safetensors
           --constants DIR --support DIR --license LICENSE-LTX-2.x.txt --output PACK [--name kiyo-ltx-v1.2]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

FORMAT = "mioh-int8-affine-v1"
LINEARS = ["attn1.to_k", "attn1.to_out.0", "attn1.to_q", "attn1.to_v", "attn2.to_k", "attn2.to_out.0", "attn2.to_q",
           "attn2.to_v", "ff.net.0.proj", "ff.net.2"]
LICENSE_TEXT = ("LTX-2.x Community License Agreement (LICENSE-LTX-2.x.txt): a Derivative of LTX-2.x by Lightricks; "
                "content made with it must be disclosed as machine-generated where published")
PRUNA_LINE = re.compile(r"^\s*export\s+LTX_PRUNA_\w+=")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def round_half_away(value: torch.Tensor) -> torch.Tensor:
    """Metal's round(): halves go away from zero (torch.round goes to even)."""
    return torch.sign(value) * torch.floor(value.abs() + 0.5)


def quantize_affine8(weight: torch.Tensor, group: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """mlx.core.quantize(weight, group_size=group, bits=8) for a bf16 (n, k) weight: uint8 values (n, k), and bf16 scales
    and biases (n, k // group). One value in a million can differ from MLX by one step where a rounding ties."""
    n, k = weight.shape
    if k % group:
        raise ValueError(f"K={k} is not a multiple of the group size {group}")
    grouped = weight.float().reshape(n, k // group, group)
    low, high = grouped.amin(-1), grouped.amax(-1)
    bins = 255
    scale = torch.clamp((high - low) / bins, min=1e-7)
    side = low.abs() > high.abs()
    scale = torch.where(side, scale, -scale)
    edge = torch.where(side, low, high)
    zero_point = round_half_away(edge / scale)
    shifted = zero_point != 0
    scale = torch.where(shifted, edge / torch.where(shifted, zero_point, torch.ones_like(zero_point)), scale)
    bias = torch.where(shifted, edge, torch.zeros_like(edge))
    values = torch.clamp(round_half_away((grouped - bias[..., None]) / scale[..., None]), 0, bins)
    return values.reshape(n, k).to(torch.uint8), scale.bfloat16(), bias.bfloat16()


def prepare_layer(weights: dict[str, torch.Tensor], output: Path, group: int) -> tuple[list[dict], int]:
    """Write one layer's ten INT8 projections and its rest.safetensors; return the catalog rows and the rest's bytes."""
    weights = {key: value.bfloat16() for key, value in weights.items()}
    rest = dict(weights)
    rows = []
    for key, weight in weights.items():
        name = key.removesuffix(".weight")
        if not key.endswith(".weight") or weight.ndim != 2 or weight.shape[0] < 64 or name + ".bias" not in weights:
            continue
        n, k = weight.shape
        folder = output / f"linear{len(rows):02d}"
        folder.mkdir(parents=True)
        values, scales, biases = quantize_affine8(weight, group)
        values.numpy().tofile(folder / "q.bin")
        scales.view(torch.uint16).numpy().tofile(folder / "scales.bin")
        biases.view(torch.uint16).numpy().tofile(folder / "biases.bin")
        weights[name + ".bias"].view(torch.uint16).numpy().tofile(folder / "bias.bin")
        rows.append({"name": name, "path": folder.name, "n": n, "k": k, "int8_bytes": n * k + n * (k // group) * 4 + n * 2})
        del rest[key], rest[name + ".bias"]
    if [row["name"] for row in rows] != LINEARS:
        raise ValueError(f"unexpected projections in the layer: {[row['name'] for row in rows]}")
    save_file(rest, str(output / "rest.safetensors"))
    return rows, sum(tensor.nbytes for tensor in rest.values())


def strip_pruna(launcher: str, reference_cache: str) -> str:
    """The server's launcher without the PrunaVAED settings; the stock decoder is asked for by name."""
    lines = []
    for line in launcher.splitlines():
        if PRUNA_LINE.match(line):
            continue
        if line.startswith("export LTX_ROI_REFERENCE_CACHE="):
            line = f'export LTX_ROI_REFERENCE_CACHE="${{LTX_ROI_REFERENCE_CACHE:-{reference_cache}}}"'
        if line.startswith("# VAE speed-ups for this pack"):
            line = ("# Launcher for the kiyo-ltx INT8 pack: the stock LTX VAE decoder (no PrunaVAED). Each default can be "
                    "overridden from the environment.")
        lines.append(line)
    for index, line in enumerate(lines):
        if line.startswith("exec "):
            lines.insert(index, 'export LTX_ROI_DECODER="${LTX_ROI_DECODER:-ltx}"')
            break
    return "\n".join(lines) + "\n"


def manifest_for(name: str, lora: Path, lora_digest: str, prompt: Path, prompt_digest: str, group: int) -> dict:
    return {
        "version": 1,
        "model": (f"{name} (kukkiri, treehog): the shared LTX-2.5 22B distilled int8_w8a8 transformer with the {name} "
                  "IC-LoRA (rank 128, strength 1.0) baked in before the INT8 quantisation, as kukkiri merges it"),
        "inputMode": "structure-guide",
        "trainingWindow": [121, 512, 512],
        "window": [121, 512, 512],
        "rectangularWindows": [],
        "defaultSteps": 2,
        "lora": lora.name,
        "loraSHA256": lora_digest,
        "notes": (f"INT8: the base projections in MLX 8-bit affine, groups of {group}, in place of MXFP8; the stock LTX "
                  f"decoder (no PrunaVAED). {name} from kukkiri (github.com/treehog2/kukkiri), run as kukkiri does: mosaic "
                  "crop as the reference, two steps (sigmas 1.0, 0.725, 0), CFG 1, STG 0."),
        "promptEmbedding": prompt.name,
        "prompt": "restore",
        "promptEmbeddingSHA256": prompt_digest,
        "precisionPolicy": (f"INT8 base projections (MLX 8-bit affine, bf16 scale and bias per {group} inputs) of the "
                            "dequantised int8 kiyo weights with the LoRA baked in; residual weights bf16"),
        "constantsSource": f"{name} transformer head and its fixed restore context",
        "schedule": f"{name}:2",
        "recommendedGuidance": {"cfg": 1.0, "stg": 0.0, "rescale": 0.0},
        "stepRange": [2, 2],
        "reference": "mosaic",
        "refinementModes": ["redraw"],
        "preservationPolicy": "unfiltered restoration target; training-compatible shape reference; mask-only; "
                              "exact lower-noise exported suffix",
        "ditBackend": "mxfp8",
        "mxfp8Format": FORMAT,
        "mxfp8LoraSHA256": lora_digest,
        "decoder": "ltx",
        "mxfp8LoraBaked": True,
        "license": LICENSE_TEXT,
    }


def build(a: argparse.Namespace, out: Path) -> None:
    from export_ltx23_dit_block_coreai import load_weights

    with safe_open(str(a.prompt_embedding), framework="pt") as handle:
        if "embeddings" not in handle.keys():
            raise ValueError(f"{a.prompt_embedding}: not a prompt embedding (no 'embeddings')")
    lora_digest, prompt_digest = sha256(a.lora), sha256(a.prompt_embedding)

    out.mkdir(parents=True)
    (out / "blocks").mkdir()   # the app looks for blocks/ in every pack; a native pack has no Core AI blocks
    shutil.copytree(a.support / "bin", out / "bin", symlinks=True)
    launcher = out / "bin" / "ltx-video"
    launcher.write_text(strip_pruna(launcher.read_text(), "0"))   # two steps: the reference-token cache does not help
    for name in ("ltx-video", "ltx-video-native"):
        (out / "bin" / name).chmod(0o755)
    link_or_copy(a.vae, out / "vae.safetensors")
    link_or_copy(a.prompt_embedding, out / a.prompt_embedding.name)
    link_or_copy(a.lora, out / a.lora.name)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.txt"):
        for folder in (a.support, a.support.parent.parent):
            if (folder / name).is_file():
                shutil.copy2(folder / name, out / name)
                break
    for license_file in a.license:
        shutil.copy2(license_file, out / license_file.name)

    count = 0
    for folder in sorted(a.constants.glob("constants*")):
        for file in sorted(folder.rglob("fps-*.safetensors")):
            target = out / file.relative_to(a.constants)
            target.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(file, target)
            count += 1
    if not (out / "constants-f121").is_dir() or count == 0:
        raise ValueError(f"no 121-frame window constants in {a.constants}")

    mx = out / "mxfp8"
    catalog = {"format": FORMAT, "loraSHA256": lora_digest, "baked": True, "layers": [], "linears": [],
               "remaining_bytes": 0, "provenance": [], "groupSize": a.group}
    torch.set_num_threads(a.threads)
    for index in range(48):
        layer_dir = mx / "layers" / f"{index:02d}"
        rows, remaining = prepare_layer(load_weights(a.transformer, index, a.lora, 1.0), layer_dir, a.group)
        for row in rows:
            catalog["linears"].append({"name": f"layer{index}.{row['name']}", "path": f"layers/{index:02d}/{row['path']}",
                                       "n": row["n"], "k": row["k"], "int8_bytes": row["int8_bytes"]})
        catalog["layers"].append({"prefix": f"layer{index}.", "path": f"layers/{index:02d}"})
        catalog["remaining_bytes"] += remaining
        catalog["provenance"].append({"checkpoint": a.transformer.name, "layer": index, "lora": a.lora.name,
                                      "lora_sha256": lora_digest, "lora_baked": True})
        print(f"layer {index}: INT8 g{a.group}", flush=True)
    link_or_copy(a.support / "kernels-direct.metallib", mx / "kernels-direct.metallib")
    (mx / "catalog.json").write_text(json.dumps(catalog, indent=1))
    manifest = manifest_for(a.name, a.lora, lora_digest, a.prompt_embedding, prompt_digest, a.group)
    (out / "roi-refine-pack.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transformer", type=Path, required=True, help="ltx-2.5-22b-distilled-transformer-int8.safetensors")
    parser.add_argument("--lora", type=Path, required=True, help="kiyo-ltx-v1.2-lora.safetensors (or v1.1)")
    parser.add_argument("--prompt-embedding", type=Path, required=True,
                        help="the restore prompt as {embeddings, mask} (see build-kiyo-ltx-int8.zsh)")
    parser.add_argument("--vae", type=Path, required=True, help="a safetensors file with keys vae.*")
    parser.add_argument("--constants", type=Path, required=True, help="folder holding constants, constants-f65, ...")
    parser.add_argument("--support", type=Path, required=True, help="folder with bin/ and kernels-direct.metallib")
    parser.add_argument("--license", type=Path, nargs="*", default=[])
    parser.add_argument("--name", default="kiyo-ltx-v1.2")
    parser.add_argument("--group", type=int, choices=(64, 128), default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    for field in ("transformer", "lora", "prompt_embedding", "vae", "constants", "support", "output"):
        setattr(a, field, getattr(a, field).resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    staging = a.output.with_name(a.output.name + ".partial-" + uuid.uuid4().hex)
    try:
        build(a, staging)
        staging.rename(a.output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(a.output, flush=True)


if __name__ == "__main__":
    main()
