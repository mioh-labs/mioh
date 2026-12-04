"""Assemble a baked ROI Refine pack (native MXFP8 DiT, LoRAs merged before quantisation) from a mioh-roi-refine checkpoint.

The checkpoint (checkpoint/mioh-roi-refine-*.safetensors on okatti/mioh-roi-refine) already has its LoRAs merged into the
480 block projections and records them in its mioh_merged_* metadata. This script puts together:

  bin/                         the ROI Refine server from the support folder
  mxfp8/                       the 48 layers prepare_roi_mxfp8_layer.py --no-lora wrote from that checkpoint, catalog "baked"
  constants*/                  the window constants export_ltx23_roi_refine_constants.py wrote (student step rows added)
  vae.safetensors              the checkpoint's video VAE
  decoder-pruna.safetensors, prompt and negative prompt embeddings, the manifest template from the support folder

Nothing is written into the inputs: the pack is built in a staging folder next to --output and renamed when complete.
Large files are hardlinked when the work folder is on the same volume, otherwise copied.

usage: assemble_roi_baked_pack.py --support DIR --model NAME --checkpoint FILE --prompt-embedding FILE
                                  --layers DIR --constants DIR --vae FILE --output DIR
"""
import argparse
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

FORMAT = "mioh-mxfp8-e4m3-k32-v1"
PAYLOADS = ("q.bin", "scales.bin", "bias.bin")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def add_student_rows(source: Path, destination: Path, student_sigmas: list[float], schedule: str) -> None:
    """Write `source` to `destination` with the student's steps added to its "schedules" table: "1": [row of sigma 1],
    or for a two-step student "2": [row of 1, row of the second sigma] (DMD2 backward simulation, as it was trained)."""
    with safe_open(str(source), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
        sigmas = handle.get_tensor("sigmas").tolist()
    table = json.loads(metadata["schedules"])
    rows = []
    for wanted in student_sigmas:
        row = min(range(len(sigmas) - 1), key=lambda index: abs(sigmas[index] - wanted))
        if abs(sigmas[row] - wanted) > 1e-4:
            raise ValueError(f"{source}: no row at sigma {wanted} (nearest {sigmas[row]})")
        rows.append(row)
    table[str(len(rows))] = rows
    metadata["schedules"] = json.dumps(dict(sorted(table.items(), key=lambda item: int(item[0]))), separators=(", ", ": "))
    metadata["schedule"] = schedule
    save_file(load_file(str(source)), str(destination), metadata=metadata)


def build(a: argparse.Namespace, out: Path) -> None:
    manifest = json.loads((a.support / f"roi-refine-pack-{a.model}.json").read_text())
    with safe_open(str(a.checkpoint), framework="pt") as handle:
        merged = handle.metadata() or {}
    lora_sha = merged.get("mioh_merged_lora_sha256", "")
    if len(lora_sha) != 64 or merged.get("mioh_merged_lora_pairs") != "480":
        raise ValueError(f"{a.checkpoint.name} is not a mioh-roi-refine checkpoint (no complete mioh_merged_* metadata)")
    if sha256(a.prompt_embedding) != manifest["promptEmbeddingSHA256"]:
        raise ValueError(f"{a.prompt_embedding} is not the prompt embedding this model was trained with")

    out.mkdir(parents=True)
    # The app checks for blocks/ in every pack; a native MXFP8 pack has no Core AI blocks, so it stays empty.
    (out / "blocks").mkdir()
    shutil.copytree(a.support / "bin", out / "bin", symlinks=True)
    launcher = out / "bin" / "ltx-video"
    # Few-step students reuse nothing from the reference-token cache; the multi-step base does (1.4-1.6x faster DiT).
    cache = "0" if manifest["stepRange"][1] <= 2 or manifest.get("studentSigmas") or manifest["defaultSteps"] == 1 else "1"
    lines = [f'export LTX_ROI_REFERENCE_CACHE="${{LTX_ROI_REFERENCE_CACHE:-{cache}}}"'
             if line.startswith("export LTX_ROI_REFERENCE_CACHE=") else line
             for line in launcher.read_text().splitlines()]
    launcher.write_text("\n".join(lines) + "\n")
    for name in ("ltx-video", "ltx-video-native"):
        (out / "bin" / name).chmod(0o755)

    link_or_copy(a.vae, out / "vae.safetensors")
    link_or_copy(a.support / manifest["decoderWeights"], out / manifest["decoderWeights"])
    link_or_copy(a.prompt_embedding, out / manifest["promptEmbedding"])
    link_or_copy(a.support / manifest["negativePromptEmbedding"], out / manifest["negativePromptEmbedding"])
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.txt"):
        for folder in (a.support, a.support.parent.parent):
            if (folder / name).is_file():
                shutil.copy2(folder / name, out / name)
                break

    # constants: the base exports every count in the schedule; a student adds its own step rows
    student = manifest.get("studentSigmas") or ([1.0] if manifest["stepRange"][0] == 1 else None)
    count = 0
    for folder in sorted(a.constants.glob("constants*")):
        for file in sorted(folder.rglob("*.safetensors")):
            target = out / file.relative_to(a.constants)
            target.parent.mkdir(parents=True, exist_ok=True)
            if student:
                add_student_rows(file, target, student, manifest["schedule"])
            else:
                link_or_copy(file, target)
            count += 1
    if not (out / "constants-f121").is_dir() or count == 0:
        raise ValueError(f"no 121-frame window constants in {a.constants}")

    # MXFP8 layers, baked: no adapter in any layer (a stray one would be applied twice)
    mx = out / "mxfp8"
    catalog = {"format": FORMAT, "loraSHA256": lora_sha, "baked": True, "layers": [], "linears": [],
               "remaining_bytes": 0, "provenance": []}
    for index in range(48):
        layer = a.layers / f"{index:02d}"
        data = json.loads((layer / "catalog.json").read_text())
        provenance = data["provenance"]
        if provenance.get("layer") != index or not provenance.get("no_adapter") \
                or Path(provenance["checkpoint"]).name != a.checkpoint.name or len(data["linears"]) != 10:
            raise ValueError(f"{layer}: not layer {index} of {a.checkpoint.name} prepared with --no-lora")
        dest = mx / "layers" / f"{index:02d}"
        dest.mkdir(parents=True)
        link_or_copy(layer / "rest.safetensors", dest / "rest.safetensors")
        for number, entry in enumerate(data["linears"]):
            target = dest / f"linear{number:02d}"
            target.mkdir()
            sizes = (entry["n"] * entry["k"], entry["n"] * entry["k"] // 32, entry["n"] * 2)
            for name, size in zip(PAYLOADS, sizes):
                payload = layer / entry["path"] / name
                if payload.stat().st_size != size:
                    raise ValueError(f"incorrect payload size: {payload}")
                link_or_copy(payload, target / name)
            catalog["linears"].append({"name": f"layer{index}.{entry['name']}", "path": f"layers/{index:02d}/linear{number:02d}",
                                       "n": entry["n"], "k": entry["k"], "mxfp8_bytes": entry["mxfp8_bytes"],
                                       "dense_bytes": entry["dense_bytes"]})
        catalog["layers"].append({"prefix": f"layer{index}.", "path": f"layers/{index:02d}"})
        catalog["remaining_bytes"] += data["remaining_bytes"]
        catalog["provenance"].append(dict(provenance, checkpoint=a.checkpoint.name))
    if len({entry["name"] for entry in catalog["linears"]}) != 480:
        raise ValueError("expected 480 distinct projections")
    link_or_copy(a.support / "kernels-direct.metallib", mx / "kernels-direct.metallib")
    (mx / "catalog.json").write_text(json.dumps(catalog, indent=1))

    manifest.update(loraSHA256=lora_sha, mxfp8LoraSHA256=lora_sha, mxfp8Format=FORMAT, ditBackend="mxfp8",
                    mxfp8LoraBaked=True, bakedCheckpoint=a.checkpoint.name,
                    bakedLoRAs=merged.get("mioh_merged_lora", ""))
    (out / "roi-refine-pack.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--support", type=Path, required=True, help="support/v14d from the mioh repository")
    parser.add_argument("--model", required=True, help="v14d, v14d-1step or v14d-2step")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-embedding", type=Path, required=True)
    parser.add_argument("--layers", type=Path, required=True, help="folder with 00-47 from prepare_roi_mxfp8_layer.py")
    parser.add_argument("--constants", type=Path, required=True, help="folder holding constants, constants-f65, ...")
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    for name in ("support", "checkpoint", "prompt_embedding", "layers", "constants", "vae", "output"):
        setattr(a, name, getattr(a, name).resolve())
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
