"""Clip continuation must still find the previous clip's frames when the clips overlap by more than 17 frames."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENHANCER = ROOT / 'packaging/macOS/standalone/ROIRefineSceneEnhancer.swift'
PIPELINE = ROOT / 'packaging/macOS/standalone/NativePreviewPipeline.swift'


class ClipCarryTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
    def test_the_kept_frames_reach_back_over_the_whole_overlap(self):
        function = re.search(r'  static func clipCarryStart\(.*?\n  }\n', ENHANCER.read_text(), re.S).group(0)
        harness = 'enum Carry {\n' + function + '''}
@main struct Main {
 static func main() {
  for overlap in [0, 1, 9, 17, 18, 33, 61, 120] {
   let start = Carry.clipCarryStart(clipFrames: 121, overlap: overlap)
   // the next clip starts `overlap` frames before this one ended
   precondition(start <= 121 - overlap, "overlap \\(overlap): the next clip starts before \\(start)")
   precondition(start == 121 - max(17, overlap), "overlap \\(overlap): \\(start)")
  }
  precondition(Carry.clipCarryStart(clipFrames: 12, overlap: 33) == 0, "a short clip keeps all it has")
 }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'main.swift').write_text(harness)
            build = subprocess.run(['swiftc', '-parse-as-library', str(directory / 'main.swift'), '-o',
                                    str(directory / 'main')], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            subprocess.run([str(directory / 'main')], check=True)

    def test_the_export_keeps_the_frames_of_its_overlap(self):
        pipeline = PIPELINE.read_text()
        self.assertIn('ROIRefineSceneEnhancer.clipCarryStart(clipFrames: detected.count, overlap: clipOverlap)', pipeline)
        self.assertIn('clipOverlap: overlap\n', pipeline)


if __name__ == '__main__':
    unittest.main()
