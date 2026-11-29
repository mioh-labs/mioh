"""The block measurement must find real mosaics, refuse smooth footage, and grow masks by whole squares."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'packaging/macOS/standalone/ROIRefineMosaicBlock.swift'
PIPELINE = ROOT / 'packaging/macOS/standalone/NativePreviewPipeline.swift'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class MosaicBlockTests(unittest.TestCase):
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

    def test_a_box_of_one_or_two_blocks_is_tiny(self):
        self.run_harness(r'''
  typealias M=ROIRefineMosaicBlock
  let b=45
  // one square, two squares side by side: tiny; a 2x2 patch and a real mosaic: restored
  precondition(M.isTiny(boxAreas:[b*b],block:b,blocks:3))
  precondition(M.isTiny(boxAreas:[2*b*b],block:b,blocks:3))
  precondition(!M.isTiny(boxAreas:[4*b*b],block:b,blocks:3))
  precondition(!M.isTiny(boxAreas:[200*200],block:b,blocks:3))
  // the middle of the scene decides, so a mosaic leaving the frame for a moment stays
  precondition(!M.isTiny(boxAreas:[100,200*200,200*200,200*200,100],block:b,blocks:3))
  precondition(M.isTiny(boxAreas:[100,100,100,200*200,200*200],block:b,blocks:3))
  precondition(!M.isTiny(boxAreas:[],block:b,blocks:3))
  precondition(!M.isTiny(boxAreas:[1],block:b,blocks:0))
  precondition(M.typicalBlock(frameHeight:1080)==32)
  precondition(M.typicalBlock(frameHeight:2160)==64)
''')

    def test_only_a_short_scene_standing_alone_is_a_false_detection(self):
        self.run_harness(r'''
  typealias M=ROIRefineMosaicBlock
  precondition(M.isLoneShort(frames:5,alone:true))
  precondition(M.isLoneShort(frames:44,alone:true))
  precondition(!M.isLoneShort(frames:45,alone:true))
  precondition(!M.isLoneShort(frames:5,alone:false))
''')

    def test_short_scenes_stay_out_of_the_block_history(self):
        text = PIPELINE.read_text()
        self.assertIn('measured: isShort ? nil : measured', text)
        self.assertIn('if isShort, measured == nil { return (nil, true) }', text)
        self.assertIn('precededByScenes: previousBatchHadScenes', text)

    def test_a_small_box_is_only_dropped_when_brief_alone_and_unsure(self):
        text = PIPELINE.read_text()
        rule = text[text.index('let alone = !precededByScenes && candidates.count == 1'):]
        rule = rule[:rule.index('report(scene, "tiny")')]
        self.assertIn('if alone, scene.frames.count < ROIRefineMosaicBlock.shortSceneFrames', rule)
        self.assertIn('< ROIRefineMosaicBlock.confidentDetection', rule)

    def test_the_filter_runs_before_any_restoration(self):
        text = PIPELINE.read_text()
        self.assertIn('ROIRefineMosaicBlock.isTiny(', text)
        self.assertLess(text.index('let scenes = Self.droppingFalseDetectionScenes('), text.index('for scene in orderedScenes {'))

    def test_steady_block_ignores_a_stray_measurement_and_covers_unmeasured_scenes(self):
        self.run_harness(r'''
  var history:[Int]=[]
  precondition(ROIRefineMosaicBlock.steadyBlock(history:&history,measured:nil)==nil)
  precondition(ROIRefineMosaicBlock.steadyBlock(history:&history,measured:45)==45)
  _=ROIRefineMosaicBlock.steadyBlock(history:&history,measured:47)
  // one far measurement among similar ones moves little
  let stray=ROIRefineMosaicBlock.steadyBlock(history:&history,measured:32)
  precondition(stray==45,"\(String(describing:stray))")
  precondition(ROIRefineMosaicBlock.steadyBlock(history:&history,measured:nil)==45)
  // only the recent scenes count, so a new mosaic takes over
  for _ in 0..<9 { _=ROIRefineMosaicBlock.steadyBlock(history:&history,measured:20) }
  precondition(history.count==9)
  precondition(ROIRefineMosaicBlock.steadyBlock(history:&history,measured:nil)==20)
''')

    def test_finds_the_block_size_and_refuses_smooth_footage(self):
        self.run_harness(r'''
  let w=400,h=360
  var mask=[Float](repeating:0,count:w*h)
  for y in 60..<300 { for x in 60..<340 { mask[y*w+x]=1 } }
  for block in [12,24,37,55] {
    var luma=[Float](repeating:0,count:w*h)
    var state:UInt64=UInt64(block)
    var cells=[Float](repeating:0,count:64*64)
    for i in cells.indices { state=state &* 6364136223846793005 &+ 1442695039; cells[i]=Float(state>>56)/4+100 }
    for y in 0..<h { for x in 0..<w { luma[y*w+x]=cells[(y+5)/block*64+(x+3)/block] } }
    let found=ROIRefineMosaicBlock.blockSize(luma:luma,mask:mask,width:w,height:h)
    precondition(found==block,"block \(block) found \(String(describing:found))")
  }
  var smooth=[Float](repeating:0,count:w*h)
  for y in 0..<h { for x in 0..<w { smooth[y*w+x]=100+Float(x)/8+20*sin(Float(y)/30) } }
  precondition(ROIRefineMosaicBlock.blockSize(luma:smooth,mask:mask,width:w,height:h)==nil)
  let empty=[Float](repeating:0,count:w*h)
  precondition(ROIRefineMosaicBlock.blockSize(luma:smooth,mask:empty,width:w,height:h)==nil)
''')

    def test_scene_block_needs_several_frames_and_ignores_outliers(self):
        self.run_harness(r'''
  precondition(ROIRefineMosaicBlock.sceneBlock([24,nil,24,60,24])==24)
  precondition(ROIRefineMosaicBlock.sceneBlock([24,nil,nil,24])==nil)
''')

    def test_grows_by_a_square(self):
        self.run_harness(r'''
  let w=40,h=30
  var mask=[Float](repeating:0,count:w*h)
  mask[15*w+20]=1
  let out=ROIRefineMosaicBlock.grown(mask,width:w,height:h,radius:3)
  for y in 0..<h { for x in 0..<w {
    let expected:Float=abs(y-15)<=3 && abs(x-20)<=3 ? 1:0
    precondition(out[y*w+x]==expected)
  } }
  precondition(ROIRefineMosaicBlock.grown(mask,width:w,height:h,radius:0)==mask)
''')

    def test_pipeline_grows_before_the_masks_are_used_and_only_for_roi_refine(self):
        text = PIPELINE.read_text()
        self.assertLess(text.index('growROIRefineMasksByMosaicBlock(&hardMasks'), text.index('createMaskOnlyBlend(\n            hardMasks'))
        self.assertIn('guard roiRefiner != nil, labelFieldMode || Self.roiRefineMaskGrowthBlocks > 0', text)
        self.assertLess(text.index('if labelFieldMode {\n      let block ='), text.index('masks[index] = ROIRefineMosaicBlock.grown('))
        self.assertIn('roiRefiner != nil && roiRefineBlock?.block == nil ?', text)


if __name__ == '__main__':
    unittest.main()
