import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "packaging/macOS/standalone/model-tools/build-roi-refine-v6.zsh"
STABLE_INSTALLER = INSTALLER.with_name("install-roi-refine.zsh")
BUILD_SCRIPT = ROOT / "packaging/macOS/standalone/build_app.sh"
RATES = ("23.976", "29.970")
WINDOWS = ("constants", "constants-f65", "constants-f89", "constants-f121")
SIDES = ("384", "768", "1024")


def test_installer_and_converters_are_bundled_with_universal() -> None:
    build = BUILD_SCRIPT.read_text()
    assert '"$RESOURCES/model-tools/install-roi-refine.zsh"' in build
    assert '"$DMG_ROOT/install-roi-refine.zsh"' in build
    assert '"$RESOURCES/model-tools/build-roi-refine-v6.zsh"' in build
    assert "ef593b113ce47cb82b115f1999fc828e9c42f265" in STABLE_INSTALLER.read_text()
    subprocess.run(["zsh", "-n", str(STABLE_INSTALLER)], check=True)
    for script in ("export_ltx23_dit_block_coreai.py", "export_ltx23_roi_refine_constants.py",
                   "prepare_roi_mxfp8_layer.py", "combine_roi_mxfp8_layers.py", "assemble_roi_mxfp8_pack.py",
                   "probe_coreai_mx_metal.py"):
        assert f"    {script}\n" in build
        assert script in INSTALLER.read_text()
        assert (ROOT / "scripts/apple" / script).is_file()
    subprocess.run(["zsh", "-n", str(INSTALLER)], check=True)


def make_pack(root: Path) -> Path:
    pack = root / "pack"
    (pack / "bin/mlx-swift_Cmlx.bundle").mkdir(parents=True)
    server = pack / "bin/ltx-video"
    server.write_bytes(b"server")
    server.chmod(0o755)
    for name in ("vae.safetensors", "roi-refine-pack.json", "lora_weights_step_03000.safetensors",
                 "prompt-embedding-v6-pytorch.safetensors", "negative-prompt-embedding-v6-pytorch.safetensors"):
        (pack / name).write_bytes(b"x")
    for layer in range(0, 48, 4):
        (pack / f"blocks/group{layer:02d}.aimodel").mkdir(parents=True)
        (pack / f"blocks/group{layer:02d}.aimodel.json").write_text("{}")
    for layer in range(48):
        (pack / f"mxfp8/layers/{layer:02d}").mkdir(parents=True)
        (pack / f"mxfp8/layers/{layer:02d}/rest.safetensors").write_bytes(b"x")
    (pack / "mxfp8/catalog.json").write_text("{}")
    (pack / "mxfp8/kernels-direct.metallib").write_bytes(b"x")
    for window in WINDOWS:
        for rate in RATES:
            (pack / window).mkdir(exist_ok=True)
            (pack / f"{window}/fps-{rate}.safetensors").write_bytes(b"c")
            for side in SIDES:
                (pack / f"{window}/size-{side}").mkdir(exist_ok=True)
                (pack / f"{window}/size-{side}/fps-{rate}.safetensors").write_bytes(b"c")
    return pack


def test_verify_only_checks_every_pack_asset() -> None:
    with tempfile.TemporaryDirectory() as directory:
        pack = make_pack(Path(directory))
        command = ["zsh", str(INSTALLER), "--pack", str(pack), "--verify-only"]
        result = subprocess.run(command, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert "pack verified" in result.stdout

        for missing in ("constants-f121/size-1024/fps-29.970.safetensors", "mxfp8/layers/47/rest.safetensors",
                        "blocks/group44.aimodel.json", "lora_weights_step_03000.safetensors"):
            target = pack / missing
            data = target.read_bytes()
            target.unlink()
            result = subprocess.run(command, text=True, capture_output=True)
            assert result.returncode != 0, missing
            target.write_bytes(data)


def test_refuses_an_unknown_rate_and_an_unpinned_download() -> None:
    text = INSTALLER.read_text()
    assert 'die "unknown frame rate' in text
    assert 'SUPPORT_REVISION=""' in text
    assert "--mode" not in text
    # the exports must match what the shipped pack was built with
    for flag in ("--lora-separate --lora-dtype bfloat16", "--self-attn-skip-input", "--stg-blocks 28",
                 "--sigmas ltx2:2-8", "--omit-dense", "--negative-prompt-embedding"):
        assert flag in text
