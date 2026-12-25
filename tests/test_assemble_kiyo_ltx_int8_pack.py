"""The kiyo-ltx INT8 pack: MLX-compatible 8-bit quantisation, a layer's files, the stock-decoder launcher and manifest."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kiyo_int8", ROOT / "scripts/apple/assemble_kiyo_ltx_int8_pack.py")
kiyo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kiyo)


def synthetic_layer(n=64, k=256):
    generator = torch.Generator().manual_seed(0)
    weights = {}
    for name in kiyo.LINEARS:
        weights[f"{name}.weight"] = torch.randn(n, k, generator=generator) * 0.05
        weights[f"{name}.bias"] = torch.randn(n, generator=generator) * 0.01
    weights["attn1.q_norm.weight"] = torch.ones(k)
    weights["scale_shift_table"] = torch.zeros(9, k)
    return weights


class QuantizeTests(unittest.TestCase):
    def test_round_trip_error_is_small_and_shapes_are_mlx_layout(self):
        weight = (torch.randn(64, 256, generator=torch.Generator().manual_seed(1)) * 0.05).bfloat16()
        values, scales, biases = kiyo.quantize_affine8(weight, 128)
        self.assertEqual((values.dtype, tuple(values.shape)), (torch.uint8, (64, 256)))
        self.assertEqual((scales.dtype, tuple(scales.shape), tuple(biases.shape)), (torch.bfloat16, (64, 2), (64, 2)))
        restored = (values.float().reshape(64, 2, 128) * scales.float()[..., None] + biases.float()[..., None]).reshape(64, 256)
        error = (restored - weight.float()).norm() / weight.float().norm()
        self.assertLess(error.item(), 0.01)

    def test_constant_rows_do_not_divide_by_zero(self):
        values, scales, biases = kiyo.quantize_affine8(torch.zeros(64, 128).bfloat16(), 128)
        self.assertTrue(torch.isfinite(scales.float()).all() and torch.isfinite(biases.float()).all())
        self.assertEqual(int(values.max()), 0)

    def test_group_must_divide_k(self):
        with self.assertRaises(ValueError):
            kiyo.quantize_affine8(torch.zeros(64, 192).bfloat16(), 128)

    def test_matches_mlx_when_it_is_installed(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx is not installed")
        weight = (torch.randn(128, 512, generator=torch.Generator().manual_seed(2)) * 0.05).bfloat16()
        values, scales, biases = kiyo.quantize_affine8(weight, 128)
        q, s, b = mx.quantize(mx.array(weight.view(torch.uint16).numpy()).view(mx.bfloat16), group_size=128, bits=8)
        self.assertGreater((values.numpy() == np.array(q).view(np.uint8).reshape(128, 512)).mean(), 0.999)
        self.assertGreater((scales.view(torch.uint16).numpy() == np.array(s.view(mx.uint16))).mean(), 0.999)
        self.assertGreater((biases.view(torch.uint16).numpy() == np.array(b.view(mx.uint16))).mean(), 0.999)


class LayerAndManifestTests(unittest.TestCase):
    def test_layer_files_and_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "00"
            rows, remaining = kiyo.prepare_layer(synthetic_layer(), out, 128)
            self.assertEqual([row["name"] for row in rows], kiyo.LINEARS)
            self.assertEqual(rows[0]["int8_bytes"], 64 * 256 + 64 * 2 * 4 + 64 * 2)
            folder = out / "linear00"
            self.assertEqual((folder / "q.bin").stat().st_size, 64 * 256)
            self.assertEqual((folder / "scales.bin").stat().st_size, 64 * 2 * 2)
            self.assertEqual((folder / "biases.bin").stat().st_size, 64 * 2 * 2)
            self.assertEqual((folder / "bias.bin").stat().st_size, 64 * 2)
            self.assertEqual(sorted(load_file(str(out / "rest.safetensors"))), ["attn1.q_norm.weight", "scale_shift_table"])
            self.assertEqual(remaining, (256 + 9 * 256) * 2)

    def test_unexpected_projections_are_rejected(self):
        weights = synthetic_layer()
        del weights["ff.net.2.weight"], weights["ff.net.2.bias"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                kiyo.prepare_layer(weights, Path(tmp) / "00", 128)

    def test_launcher_loses_pruna_settings_and_asks_for_the_stock_decoder(self):
        text = "\n".join([
            "#!/bin/zsh", "# VAE speed-ups for this pack (PrunaVAED decoder; LTX_ROI_DECODER=ltx uses the stock decoder).",
            'ROOT="${0:A:h}"', 'export LTX_ENCODER_PACKED_GPU="${LTX_ENCODER_PACKED_GPU:-1}"',
            'export LTX_PRUNA_PREPARE_GPU="${LTX_PRUNA_PREPARE_GPU:-1}"', 'export LTX_PRUNA_CONV_GPU="${LTX_PRUNA_CONV_GPU:-winograd}"',
            'export LTX_ROI_REFERENCE_CACHE="${LTX_ROI_REFERENCE_CACHE:-1}"', 'exec "$ROOT/ltx-video-native" "$@"'])
        result = kiyo.strip_pruna(text, "0")
        self.assertNotIn("PRUNA", result.replace("PrunaVAED", ""))
        self.assertNotIn("PrunaVAED decoder", result)
        self.assertIn("LTX_ENCODER_PACKED_GPU", result)
        self.assertIn("LTX_ROI_REFERENCE_CACHE:-0", result)
        lines = result.splitlines()
        self.assertEqual(lines[-2], 'export LTX_ROI_DECODER="${LTX_ROI_DECODER:-ltx}"')
        self.assertTrue(lines[-1].startswith("exec "))

    def test_manifest_names_the_stock_decoder_and_no_decoder_weights(self):
        manifest = kiyo.manifest_for("kiyo-ltx-v1.2", Path("kiyo-ltx-v1.2-lora.safetensors"), "a" * 64,
                                     Path("prompt-embedding-kiyo-ltx-v1.safetensors"), "b" * 64, 128)
        self.assertEqual((manifest["decoder"], manifest["mxfp8Format"], manifest["stepRange"]), ("ltx", kiyo.FORMAT, [2, 2]))
        self.assertNotIn("decoderWeights", manifest)
        self.assertEqual(manifest["loraSHA256"], manifest["mxfp8LoraSHA256"])
        self.assertTrue(manifest["mxfp8LoraBaked"])
        json.dumps(manifest)


class PackagingTests(unittest.TestCase):
    def test_universal_build_ships_the_script_and_its_assembler(self):
        build = (ROOT / "packaging/macOS/standalone/build_app.sh").read_text()
        self.assertGreaterEqual(build.count("build-kiyo-ltx-int8.zsh"), 4)
        self.assertGreaterEqual(build.count("assemble_kiyo_ltx_int8_pack.py"), 2)
        script = (ROOT / "packaging/macOS/standalone/model-tools/build-kiyo-ltx-int8.zsh").read_text()
        self.assertEqual(script.count("decoder-pruna"), 1)   # only the check that the pack holds none
        for shipped in ("export_ltx23_dit_block_coreai.py", "export_ltx23_roi_refine_constants.py",
                        "run_ltx23_roi_refine_coreai.py"):
            self.assertIn(shipped, build)


if __name__ == "__main__":
    unittest.main()
