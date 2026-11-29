"""The step counts offered and exported for ROI Refine must be ones the pack holds schedules for."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'packaging/macOS/standalone/MiohApp.swift'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class ROIRefineStepRangeTests(unittest.TestCase):
    def test_range_comes_from_the_manifest(self):
        function = re.search(r'func miohROIRefineStepRange\(.*?\n}\n', APP.read_text(), re.S).group(0)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            pack = directory / 'pack'
            pack.mkdir()
            (pack / 'roi-refine-pack.json').write_text(json.dumps({'stepRange': [2, 8]}))
            old = directory / 'old'
            old.mkdir()
            (old / 'roi-refine-pack.json').write_text('{}')
            (directory / 'main.swift').write_text('import Foundation\n' + function + f"""
precondition(miohROIRefineStepRange(packPath: "{pack}") == 2...8)
precondition(miohROIRefineStepRange(packPath: "{old}") == 1...8)
precondition(miohROIRefineStepRange(packPath: "{directory}/none") == 1...8)
""")
            build = subprocess.run(['swiftc', str(directory / 'main.swift'), '-o', str(directory / 'main')], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            subprocess.run([str(directory / 'main')], check=True)

    def test_the_picker_and_the_export_use_the_range(self):
        source = APP.read_text()
        self.assertIn('ForEach(Array(runner.roiRefineStepRange), id: \\.self)', source)
        self.assertIn('supportedROIRefineSteps(packPath: nativeEnhancer?.url.path)', source)


if __name__ == '__main__':
    unittest.main()
