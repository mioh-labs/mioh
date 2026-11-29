"""Assemble a portable native MXFP8 ROI pack without modifying its source pack.

Conversion/preparation is offline Python; inference uses only Swift/Metal/MLX.
On one volume immutable payloads are hardlinked, not duplicated. Manifests
and executables are installed as new directory entries, never overwritten
through an existing hardlink.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _assemble(source, prepared, runtime, output):
    manifest = json.loads((source / "roi-refine-pack.json").read_text())
    catalog = json.loads((prepared / "catalog.json").read_text())
    with (source / manifest["lora"]).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["loraSHA256"]:
        raise ValueError("Source pack LoRA hash mismatch")
    if len(catalog["layers"]) != 48 or len(catalog["linears"]) != 480:
        raise ValueError("Expected 48 complete layers")
    provenance = catalog.get("provenance", [])
    if len(provenance) != 48 or any(
        row.get("layer") != index or row.get("lora_sha256") != digest
        for index, row in enumerate(provenance)
    ):
        raise ValueError("Prepared layers must all match this pack's LoRA")
    if output.exists():
        raise FileExistsError(output)
    shutil.copytree(source, output, copy_function=link_or_copy, symlinks=True)
    mxroot = output / "mxfp8"
    mxroot.mkdir()
    converted = dict(catalog, layers=[], linears=[], format="mioh-mxfp8-e4m3-k32-v1", loraSHA256=digest)
    for index, layer in enumerate(catalog["layers"]):
        if layer["prefix"] != f"layer{index}.":
            raise ValueError("Unordered layer catalog")
        dest = mxroot / "layers" / f"{index:02d}"
        dest.mkdir(parents=True)
        link_or_copy(prepared / layer["path"] / "rest.safetensors", dest / "rest.safetensors")
        converted["layers"].append({"prefix": layer["prefix"], "path": f"layers/{index:02d}"})
        entries = [e for e in catalog["linears"] if e["name"].startswith(layer["prefix"])]
        if len(entries) != 10:
            raise ValueError("Expected ten base projections per layer")
        for number, entry in enumerate(entries):
            target = dest / f"linear{number:02d}"
            target.mkdir()
            for name, size in (("q.bin", entry["n"] * entry["k"]),
                               ("scales.bin", entry["n"] * entry["k"] // 32),
                               ("bias.bin", entry["n"] * 2)):
                payload = prepared / entry["path"] / name
                if payload.stat().st_size != size:
                    raise ValueError(f"Incorrect payload size: {payload}")
                link_or_copy(payload, target / name)
            converted["linears"].append(dict(entry, path=f"layers/{index:02d}/linear{number:02d}"))
    link_or_copy(prepared / "kernels-direct.metallib", mxroot / "kernels-direct.metallib")
    (mxroot / "catalog.json").write_text(json.dumps(converted, indent=2))
    manifest.update(ditBackend="mxfp8", mxfp8Format=converted["format"],
                    mxfp8LoraSHA256=digest,
                    model=manifest["model"] + " / native resident MXFP8",
                    precisionPolicy="MXFP8 E4M3 base projections, UE8M0 per K32; original separate LoRA and residual weights unchanged")
    destination = output / "roi-refine-pack.json"
    destination.unlink()
    destination.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    destination = output / "bin" / "ltx-video"
    destination.unlink()
    # Keep the pack executable independent of future builds/link mutations.
    shutil.copy2(runtime, destination)


def assemble(source, prepared, runtime, output):
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name(output.name + ".partial-" + uuid.uuid4().hex)
    try:
        _assemble(source, prepared, runtime, staging)
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    assemble(a.source.resolve(), a.prepared.resolve(), a.runtime.resolve(), a.output.resolve())


if __name__ == "__main__":
    main()
