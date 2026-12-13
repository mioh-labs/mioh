"""The BasicVSR++ colour match must remove coarse shifts at any output side and leave fine detail alone."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'packaging/macOS/standalone/ROIRefineRestorationColour.swift'
MOSAIC_BLOCK = SOURCE.with_name('ROIRefineMosaicBlock.swift')
PIPELINE = ROOT / 'packaging/macOS/standalone/NativePreviewPipeline.swift'
BUILD = ROOT / 'packaging/macOS/standalone/build_app.sh'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class RestorationColourTests(unittest.TestCase):
    def run_harness(self, body):
        harness = 'import Foundation\n@main struct Main {\n static func main() {\n' + body + '\n }\n}\n'
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'main.swift').write_text(harness)
            build = subprocess.run(
                ['swiftc', '-parse-as-library', str(SOURCE), str(MOSAIC_BLOCK), str(directory / 'main.swift'), '-o', str(directory / 'main')],
                capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            subprocess.run([str(directory / 'main')], check=True)

    def test_the_temporal_median_drops_a_two_frame_spike_and_keeps_a_lasting_change(self):
        self.run_harness(r'''
  // one channel of 4 cells: 1 level every frame, a 2-frame spike of 30 at frames 5-6, then a lasting step to 10
  var shifts:[[[Float]]?] = (0..<16).map { i in [[Float](repeating: i >= 11 ? 10 : (i == 5 || i == 6) ? 30 : 1, count:4)] }
  shifts[2] = nil
  let out = ROIRefineRestorationColour.temporalMedian(shifts, radius:2)
  precondition(out[2] == nil, "a frame without a shift keeps none")
  for i in [4,5,6,7] { precondition(out[i]![0][0] == 1, "spike at \(i): \(out[i]![0][0])") }
  for i in 13..<16 { precondition(out[i]![0][0] == 10, "step at \(i)") }
  let same = ROIRefineRestorationColour.temporalMedian(shifts, radius:0)
  precondition(same[5]![0][0] == 30, "radius 0 leaves the shifts alone")
''')

    def test_the_boundary_colour_match_takes_the_median_of_neighbouring_frames(self):
        pipeline = PIPELINE.read_text()
        self.assertIn('ROIRefineRestorationColour.temporalMedian(measured, radius: Self.roiRefineColourMedianFrames)', pipeline)
        self.assertIn('"MIOH_ROI_REFINE_COLOUR_MEDIAN"].flatMap(Int.init) ?? 2', pipeline)

    def test_uniform_shift_is_removed_at_every_side(self):
        self.run_harness(r'''
  let g=256
  for side in [256,384,512,768,1024] {
    let px=[Float16](repeating:0.5,count:3*side*side)
    let restored=[Float16](repeating:0.45,count:3*g*g)
    let out=ROIRefineRestorationColour.match(px,restored:restored,center:0,grid:g,side:side)
    for v in out { precondition(abs(Float(v)-0.45)<0.002,"side \(side)") }
  }
''')

    def test_a_shift_stays_where_it_is_at_a_side_that_is_no_multiple_of_the_grid(self):
        self.run_harness(r'''
  let g=256,side=384
  let px=[Float16](repeating:0.5,count:3*side*side)
  var restored=[Float16](repeating:0.5,count:3*g*g)
  for c in 0..<3 { for y in 0..<g { for x in 128..<g { restored[c*g*g+y*g+x]=0.4 } } }
  let out=ROIRefineRestorationColour.match(px,restored:restored,center:0,grid:g,side:side)
  // right side comes down, left side stays
  precondition(abs(Float(out[192*side+10])-0.5)<0.005)
  precondition(abs(Float(out[192*side+373])-0.4)<0.005)
''')

    def test_fine_detail_is_untouched_and_the_right_frame_is_used(self):
        self.run_harness(r'''
  let g=256,side=768,p=side*side
  var px=[Float16](repeating:0.5,count:3*p)
  for c in 0..<3 { for y in 0..<side { for x in 0..<side where (x/4+y/4)%2==0 { px[c*p+y*side+x]=0.56 } } }
  var restored=[Float16](repeating:0.9,count:2*3*g*g)
  for i in (3*g*g)..<(2*3*g*g) { restored[i]=0.5 }
  let out=ROIRefineRestorationColour.match(px,restored:restored,center:1,grid:g,side:side)
  var low:Float=2,high:Float = -2
  for i in (300*side+300)..<(300*side+340) { low=min(low,Float(out[i])-Float(px[i]));high=max(high,Float(out[i])-Float(px[i])) }
  // one smooth shift (the mean of 0.5 and 0.56 down to 0.5), so the checker keeps its full contrast
  precondition(high-low<0.002,"\(high-low)")
  precondition(abs(low+0.03)<0.003,"\(low)")
''')

    def test_a_small_shift_moves_chroma_but_leaves_luma_detail(self):
        self.run_harness(r'''
  let g=256,side=256,p=side*side
  // a small patch that differs from the restoration in luma and one that differs in chroma
  func patch(_ r:Float,_ gg:Float,_ b:Float)->[Float16] {
    var a=[Float16](repeating:0.5,count:3*p)
    for y in 120..<136 { for x in 120..<136 { a[y*side+x]=Float16(r);a[p+y*side+x]=Float16(gg);a[2*p+y*side+x]=Float16(b) } }
    return a
  }
  let flat=[Float16](repeating:0.5,count:3*p)
  let bright=patch(0.6,0.6,0.6)
  let out=ROIRefineRestorationColour.match(bright,restored:flat,center:0,grid:g,side:side)
  // a luma patch far smaller than the wide blur keeps nearly all of its contrast
  precondition(Float(out[128*side+128])-Float(out[60*side+60])>0.09,"luma")
  let red=patch(0.6,0.5,0.5)
  let cast=ROIRefineRestorationColour.match(red,restored:flat,center:0,grid:g,side:side)
  // the red cast of a patch is pulled towards the restoration by the narrow chroma blur
  let centre=Float(cast[128*side+128])-Float(cast[p+128*side+128])
  precondition(centre<0.06,"chroma \(centre)")
''')

    def test_luma_follows_the_reference_and_chroma_the_restoration(self):
        self.run_harness(r'''
  let g=256,side=256,p=side*side
  let px=[Float16](repeating:0.5,count:3*p)
  // the restoration tints the frame, the mosaic only darkens it: tint and darkening both have to arrive
  var restored=[Float16](repeating:0.5,count:3*p)
  for i in 0..<p { restored[i]=0.52 }
  let mosaic=[Float16](repeating:0.4,count:3*p)
  let out=ROIRefineRestorationColour.match(px,restored:restored,center:0,grid:g,side:side,lumaReference:mosaic,lumaReferenceRadius:8)
  let i=128*side+128
  let luma=0.2126*Float(out[i])+0.7152*Float(out[p+i])+0.0722*Float(out[2*p+i])
  precondition(abs(luma-0.4)<0.003,"luma \(luma)")
  precondition(abs((Float(out[i])-Float(out[p+i]))-0.02)<0.003,"tint")
  // a pattern of the mosaic's block size does not reach the frame
  var blocks=mosaic
  for c in 0..<3 { for y in 0..<side { for x in 0..<side where (x/17+y/17)%2==0 { blocks[c*p+y*side+x]=0.46 } } }
  let flat=ROIRefineRestorationColour.match(px,restored:px,center:0,grid:g,side:side,lumaReference:blocks,lumaReferenceRadius:17)
  var low:Float=2,high:Float = -2
  for x in 100..<160 { low=min(low,Float(flat[128*side+x]));high=max(high,Float(flat[128*side+x])) }
  precondition(high-low<0.015,"\(high-low)")
''')

    def test_chroma_blur_radius_keeps_a_blocky_reference_out_of_the_frame(self):
        self.run_harness(r'''
  let g=256,side=256,p=side*side
  let px=[Float16](repeating:0.5,count:3*p)
  // a mosaic taken as the reference: 17 px blocks that differ in tint, which must not come back as a pattern
  var blocks=[Float16](repeating:0.5,count:3*p)
  for y in 0..<side { for x in 0..<side where (x/17+y/17)%2==0 { blocks[y*side+x]=0.56; blocks[p+y*side+x]=0.44 } }
  func ripple(_ o:[Float16])->Float {
    var low:Float=2,high:Float = -2
    for x in 100..<160 { let v=Float(o[128*side+x])-Float(o[p+128*side+x]); low=min(low,v);high=max(high,v) }
    return high-low
  }
  let narrow=ROIRefineRestorationColour.match(px,restored:blocks,center:0,grid:g,side:side)
  let wide=ROIRefineRestorationColour.match(px,restored:blocks,center:0,grid:g,side:side,chromaBlurRadius:17)
  precondition(ripple(narrow)>0.05,"the default radius should still show the blocks \(ripple(narrow))")
  precondition(ripple(wide)<0.03,"a block-sized radius should hide them \(ripple(wide))")
''')

    def test_is_the_default_for_roi_refine_and_is_built(self):
        pipeline = PIPELINE.read_text()
        self.assertIn('ROIRefineRestorationColour.shift(', pipeline)
        self.assertIn('ROIRefineRestorationColour.temporallyAveraged(', pipeline)
        self.assertIn('ROIRefineRestorationColour.apply(', pipeline)
        self.assertIn('ROIRefineRestorationColour.swift', BUILD.read_text())

    def test_paste_correction_lifts_a_darker_redraw_at_native_size(self):
        self.run_harness(r'''
  let w=240,h=200,row=w*4
  var mask=[Float](repeating:0,count:w*h),alpha=mask
  for y in 40..<160 { for x in 40..<200 {
    mask[y*w+x]=1
    alpha[y*w+x]=min(1,Float(min(min(x-39,200-x),min(y-39,160-y)))/32)
  } }
  let source=[UInt8](repeating:128,count:row*h)
  var output=source
  for y in 0..<h { for x in 0..<w { for c in 0..<3 { output[y*row+x*4+c]=UInt8((128-8*alpha[y*w+x]).rounded()) } } }
  output.withUnsafeMutableBufferPointer { o in source.withUnsafeBufferPointer { s in
    ROIRefineRestorationColour.correctPaste(o.baseAddress!,outputRowBytes:row,source:s.baseAddress!,sourceRowBytes:row,
      left:0,top:0,width:w,height:h,mask:mask,alpha:alpha,rim:32)
  } }
  for y in 0..<h { for x in 0..<w { precondition(abs(Int(output[y*row+x*4])-128)<=1,"\\(x) \\(y) \\(output[y*row+x*4])") } }
''')


if __name__ == '__main__':
    unittest.main()
