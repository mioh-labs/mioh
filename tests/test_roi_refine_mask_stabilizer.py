"""The mask vote must remove outline wobble without lagging behind real motion or mixing up crops."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'packaging/macOS/standalone/ROIRefineMaskStabilizer.swift'
PIPELINE = ROOT / 'packaging/macOS/standalone/NativePreviewPipeline.swift'
BUILD = ROOT / 'packaging/macOS/standalone/build_app.sh'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class MaskStabilizerTests(unittest.TestCase):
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
  typealias S=ROIRefineMaskStabilizer
  let w=40,h=20
  func bar(_ right:Int,width:Int=40,shift:Int=0)->[Float] {
    var m=[Float](repeating:0,count:width*h)
    for y in 5..<15 { for x in 0..<(right-shift) { m[y*width+x]=1 } }
    return m
  }
'''

    def test_wobble_is_removed(self):
        self.run_harness(self.SETUP + r'''
  let masks=(0..<9).map { bar($0%2==0 ? 20 : 23) }
  let crops=[S.Crop](repeating:.init(left:0,top:0,width:w,height:h),count:9)
  let out=S.stabilized(masks,crops:crops,radius:2)
  // frames 2...6 see three of five votes at their own parity
  precondition(out[3]==out[5])
  precondition(out[2]==out[4]&&out[4]==out[6])
  let once=(0..<9).map { $0==4 ? bar(26) : bar(20) }
  let single=S.stabilized(once,crops:crops,radius:2)
  for i in 0..<9 { precondition(single[i]==bar(20),"frame \(i)") }
''')

    def test_steady_motion_keeps_its_place(self):
        self.run_harness(self.SETUP + r'''
  let masks=(0..<11).map { bar(10+$0*2) }
  let crops=[S.Crop](repeating:.init(left:0,top:0,width:w,height:h),count:11)
  let out=S.stabilized(masks,crops:crops,radius:2)
  for i in 2..<9 { precondition(out[i]==masks[i],"frame \(i)") }
''')

    def test_votes_are_taken_in_frame_coordinates(self):
        self.run_harness(self.SETUP + r'''
  // the same bar in the frame, seen through crops that start at different x
  let lefts=[0,4,8,4,0]
  let masks=lefts.map { bar(20,shift:$0) }
  let crops=lefts.map { S.Crop(left:$0,top:0,width:w,height:h) }
  let out=S.stabilized(masks,crops:crops,radius:2)
  precondition(out[2]==masks[2])
''')

    def test_radius_zero_and_mismatched_input_change_nothing(self):
        self.run_harness(self.SETUP + r'''
  let masks=(0..<5).map { bar(20+$0) }
  let crops=[S.Crop](repeating:.init(left:0,top:0,width:w,height:h),count:5)
  precondition(S.stabilized(masks,crops:crops,radius:0)==masks)
  precondition(S.stabilized(masks,crops:Array(crops.dropLast()),radius:2)==masks)
''')

    def test_inside_blend_never_reaches_past_the_mask(self):
        self.run_harness(self.SETUP + r'''
  let m=bar(30)
  let b=S.insideBlend(m,width:w,height:h,fade:3,fadesLeft:false,fadesTop:false,fadesRight:false,fadesBottom:false)
  for i in m.indices where m[i]<=0.5 { precondition(b[i]==0) }
  // full weight well inside, rising towards it from the edge; the frame's own left edge does not fade
  precondition(b[10*w+15]==1)
  precondition(b[10*w+0]==1)
  precondition(b[10*w+29]>0 && b[10*w+29]<b[10*w+28] && b[10*w+28]<=b[10*w+26])
  let edged=S.insideBlend(m,width:w,height:h,fade:3,fadesLeft:true,fadesTop:false,fadesRight:false,fadesBottom:false)
  precondition(edged[10*w+0]<1)
''')

    def test_a_hole_in_the_mask_is_pasted_too(self):
        self.run_harness(self.SETUP + r'''
  var ring=[Float](repeating:0,count:w*h)
  for y in 2..<18 { for x in 5..<35 { ring[y*w+x]=1 } }
  for y in 7..<13 { for x in 15..<25 { ring[y*w+x]=0 } }
  let b=S.insideBlend(ring,width:w,height:h,fade:2,fadesLeft:false,fadesTop:false,fadesRight:false,fadesBottom:false)
  precondition(b[10*w+20]==1,"hole")
  precondition(b[0]==0,"outside")
  precondition(b[10*w+1]==0,"outside left")
  // a gap open to the outside is not a hole
  var open=ring
  for x in 20..<35 { open[10*w+x]=0 }
  let c=S.filledHoles(open,width:w,height:h)
  precondition(!c[10*w+20],"open gap")
''')

    def test_runs_on_roi_refine_scenes_and_is_built(self):
        pipeline = PIPELINE.read_text()
        grow = pipeline.index('let roiRefineBlock = growROIRefineMasksByMosaicBlock(')
        vote = pipeline.index('ROIRefineMaskStabilizer.stabilized(')
        blend = pipeline.index('blendMask = restoreMaskOnly')
        self.assertLess(grow, vote)
        self.assertLess(vote, blend)
        self.assertIn('ROIRefineMaskStabilizer.swift', BUILD.read_text())


if __name__ == '__main__':
    unittest.main()
