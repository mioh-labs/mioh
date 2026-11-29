"""Exercise pack validation for SwiftPM and standalone MLX resources."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'packaging/macOS/standalone/ROIRefineSceneEnhancer.swift'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class ROIRefinePackTests(unittest.TestCase):
    def test_resource_layouts_and_missing_assets(self):
        validator = re.search(r'enum ROIRefinePack \{.*?\n}\n', SOURCE.read_text(), re.S).group(0)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'main.swift'
            source.write_text('import Foundation\n' + validator + r'''
let fm = FileManager.default
let root = URL(fileURLWithPath: CommandLine.arguments[1])
try fm.createDirectory(at: root.appendingPathComponent("bin"), withIntermediateDirectories: true)
for item in ["bin/ltx-video", "vae.safetensors", "blocks", "constants"] {
  try Data().write(to: root.appendingPathComponent(item))
}
func rejected() -> Bool {
  do { try ROIRefinePack.validate(root); return false } catch { return true }
}
precondition(rejected(), "Missing MLX resources must fail")
let bundle = root.appendingPathComponent("bin/mlx-swift_Cmlx.bundle")
try fm.createDirectory(at: bundle, withIntermediateDirectories: true)
try ROIRefinePack.validate(root)
try fm.removeItem(at: bundle)
let library = root.appendingPathComponent("bin/mlx.metallib")
try Data([1]).write(to: library)
try ROIRefinePack.validate(root)
try fm.removeItem(at: root.appendingPathComponent("vae.safetensors"))
precondition(rejected(), "Standalone resources must not bypass model validation")
''')
            binary = directory / 'validate'
            result = subprocess.run(['swiftc', str(source), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(binary), str(directory / 'pack')], check=True)


if __name__ == '__main__':
    unittest.main()
