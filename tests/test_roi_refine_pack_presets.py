"""A ROI Refine pack lists its recommended steps and guidance in its manifest; mioh reads them and offers them as a choice.

The parser is a small Foundation-only file so it compiles and runs alone; the app wiring is checked in the source."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STANDALONE = ROOT / "packaging" / "macOS" / "standalone"
PARSER = STANDALONE / "ROIRefinePackPresets.swift"
HARNESS = ROOT / "tests" / "swift" / "ROIRefinePackPresetsHarness.swift"
APP = STANDALONE / "MiohApp.swift"
BUILD = STANDALONE / "build_app.sh"


class ROIRefinePackPresetsTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("xcrun"), "needs the Swift toolchain")
    def test_the_parser_keeps_valid_rows_and_drops_the_rest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "harness"
            compiled = subprocess.run(
                ["xcrun", "swiftc", "-module-cache-path", str(root / "module-cache"), "-parse-as-library",
                 str(PARSER), str(HARNESS), "-o", str(executable)],
                capture_output=True, text=True, timeout=180)
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            completed = subprocess.run([str(executable)], capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("ROIRefinePackPresets OK", completed.stdout)

    def test_the_parser_is_part_of_the_app_build(self):
        self.assertIn("ROIRefinePackPresets.swift", BUILD.read_text())

    def test_the_settings_offer_the_packs_presets_without_changing_anything_until_chosen(self):
        source = APP.read_text()
        for needle in ("var roiRefinePackPresets: [ROIRefinePackPreset]", "var roiRefinePackPresetName: String?",
                       "ROIRefinePackPresets.load(packPath:", "ROIRefinePackPresets.matches(",
                       'Picker("このパックのおすすめ", selection: $runner.roiRefinePackPresetName)'):
            self.assertIn(needle, source)
        # the picker only appears for a pack that lists presets, and choosing applies exactly four values
        self.assertIn("if !runner.roiRefinePackPresets.isEmpty", source)
        setter = source.split("var roiRefinePackPresetName: String?", 1)[1].split("\n  }\n", 1)[0]
        for assignment in ("roiRefineSteps = preset.steps", "roiRefineCFGScale = preset.cfg",
                           "roiRefineSTGScale = preset.stg", "roiRefineGuidanceRescale = preset.rescale"):
            self.assertIn(assignment, setter)
        self.assertNotIn("roiRefineWindow", setter)


if __name__ == "__main__":
    unittest.main()
