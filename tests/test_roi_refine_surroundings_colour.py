"""The colour correction reads only original footage clear of the mask and must not draw a step of its own."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'packaging/macOS/standalone/ROIRefineSurroundingsColour.swift'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class SurroundingsColourTests(unittest.TestCase):
    def run_harness(self, body):
        harness = 'import Foundation\n@main struct Main {\n static func main() {\n' + body + '\n }\n}\n'
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'main.swift').write_text(harness)
            build = subprocess.run(
                ['swiftc', '-parse-as-library', str(SOURCE), str(directory / 'main.swift'), '-o', str(directory / 'main')],
                capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            subprocess.run([str(directory / 'main')], check=True)

    SETUP = r'''
  let s=128,p=s*s
  var mask=[Float](repeating:0,count:p)
  for y in 48..<80 { for x in 48..<80 { mask[y*s+x]=1 } }
'''

    def test_uniform_shift_is_removed_everywhere_without_reading_masked_or_far_pixels(self):
        self.run_harness(self.SETUP + r'''
  let generated=[Float16](repeating:0.4,count:3*p)
  var original=[Float16](repeating:0.5,count:3*p)
  for c in 0..<3 { for i in 0..<p where mask[i]>0 { original[c*p+i]=0.95 } }
  let first=ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s)
  for c in 0..<3 { for i in 0..<p { precondition(abs(Float(first[c*p+i])-0.5)<0.002) } }
  for c in 0..<3 { for i in 0..<p where mask[i]>0 { original[c*p+i]=0.02 } }
  precondition(first==ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s))
  for c in 0..<3 { for y in 0..<8 { for x in 0..<8 { original[c*p+y*s+x]=0.99 } } }
  precondition(first==ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s))
''')

    def test_pixels_next_to_the_mask_do_not_count_as_clean_reference(self):
        self.run_harness(self.SETUP + r'''
  let generated=[Float16](repeating:0.4,count:3*p)
  var original=[Float16](repeating:0.5,count:3*p)
  let first=ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s)
  // the outer mosaic blocks sit just outside the detection mask
  for c in 0..<3 { for y in 44..<84 { for x in 44..<84 where mask[y*s+x]==0 { original[c*p+y*s+x]=0.55 } } }
  precondition(first==ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s))
''')

    def test_no_step_at_the_mask_edge_and_a_local_difference_is_followed(self):
        self.run_harness(self.SETUP + r'''
  let generated=[Float16](repeating:0.4,count:3*p)
  var original=[Float16](repeating:0.4,count:3*p)
  // the ROI comes out darker than the footage on the left only
  for c in 0..<3 { for y in 0..<s { for x in 0..<(s/2) { original[c*p+y*s+x]=0.46 } } }
  let out=ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s)
  for y in 0..<s { for x in 1..<s { precondition(abs(Float(out[y*s+x])-Float(out[y*s+x-1]))<0.01) } }
  for x in 0..<s { for y in 1..<s { precondition(abs(Float(out[y*s+x])-Float(out[(y-1)*s+x]))<0.01) } }
  precondition(abs(Float(out[64*s+24])-0.46)<0.01)
  precondition(abs(Float(out[64*s+104])-0.40)<0.01)
''')

    def test_moved_outlines_are_ignored(self):
        self.run_harness(self.SETUP + r'''
  let generated=[Float16](repeating:0.4,count:3*p)
  var original=[Float16](repeating:0.45,count:3*p)
  for c in 0..<3 { for y in 0..<s { for x in 30..<34 { original[c*p+y*s+x]=0.95 } } }
  let out=ROIRefineSurroundingsColour.match(generated,original:original,mask:mask,maskSide:s,side:s)
  for i in 0..<p { precondition(abs(Float(out[i])-0.45)<0.004) }
''')

    def test_correction_is_averaged_over_neighbouring_frames(self):
        self.run_harness(self.SETUP + r'''
  let frames=[[Float16]](repeating:[Float16](repeating:0.4,count:3*p),count:9)
  let out=ROIRefineSurroundingsColour.matchScene(frames,original:{ i in
    [Float16](repeating:i%2==0 ? 0.46 : 0.42,count:3*p)
  },masks:[[Float]](repeating:mask,count:9),maskSide:s,side:s,temporalRadius:8)
  let values=out.map { Float($0[10*s+10]) }
  precondition(values.max()!-values.min()!<0.001)
  precondition(abs(values[0]-(0.4+(5*0.06+4*0.02)/9))<0.002)
''')

    def test_nothing_to_measure_leaves_the_frame_alone(self):
        self.run_harness(self.SETUP + r'''
  let generated=[Float16](repeating:0.4,count:3*p)
  let original=[Float16](repeating:0.5,count:3*p)
  let full=[Float](repeating:1,count:p),empty=[Float](repeating:0,count:p)
  precondition(ROIRefineSurroundingsColour.match(generated,original:original,mask:full,maskSide:s,side:s)==generated)
  precondition(ROIRefineSurroundingsColour.match(generated,original:original,mask:empty,maskSide:s,side:s)==generated)
''')


if __name__ == '__main__':
    unittest.main()
