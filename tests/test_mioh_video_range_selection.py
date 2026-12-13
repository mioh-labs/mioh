from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
STANDALONE = ROOT / "packaging" / "macOS" / "standalone"


def test_mioh_build_includes_native_range_selector():
    build = (STANDALONE / "build_app.sh").read_text()
    source = (STANDALONE / "MiohVideoRangeSelection.swift").read_text()
    assert '"$PACKAGE_DIR/MiohVideoRangeSelection.swift"' in build
    for label in ("ここを開始に", "ここを終了に", "選択時間（長さ）", "動画全体を選択"):
        assert label in source
    assert "MiohVideoPreviewSurface(player: preview.player)" in source
    assert "view.controlsStyle = .none" in source
    for seconds in ("skipButton(-10,", "skipButton(-1,", "skipButton(1,", "skipButton(10,"):
        assert seconds in source
    assert ".overlay(alignment: .bottom)" in source
    assert "step: 0.01" in source
    assert 'Slider(value: binding, in: 0...safeDuration' in source


def test_mioh_selected_range_reaches_native_decoder_and_progress():
    app = (STANDALONE / "MiohApp.swift").read_text()
    pipeline = (STANDALONE / "NativePreviewPipeline.swift").read_text()
    assert "selectedDecodeStartNanoseconds" in app
    assert "outputCoreStartNanoseconds: selectedCoreStartNanoseconds" in app
    assert "outputCoreEndNanoseconds: selectedCoreEndNanoseconds" in app
    assert "startNanoseconds: selectedDecodeStartNanoseconds" in app
    assert "position - progressStart" in pipeline
    assert "progressEnd - progressStart" in pipeline


def test_mioh_partial_export_trims_audio_to_the_same_half_open_range():
    pipeline = (STANDALONE / "NativePreviewPipeline.swift").read_text()
    assert "sourceStartNanoseconds: config.outputCoreStartNanoseconds" in pipeline
    assert "sourceEndNanoseconds: config.outputCoreEndNanoseconds" in pipeline
    assert '"-ss", String(format: "%.9f", selectedRange.start)' in pipeline
    assert '"-t", String(format: "%.9f", selectedRange.duration)' in pipeline
    assert "selectedRangeDuration == nil" in pipeline


def test_cluster_refuses_to_silently_ignore_a_partial_range():
    cluster = (STANDALONE / "MiohClusterController.swift").read_text()
    assert "guard !runner.usesPartialVideoRange" in cluster
    assert "現在ローカル実行を選択してください" in cluster


def test_mioh_range_can_be_typed_as_timecode_or_frames_and_is_kept_per_video():
    app = (STANDALONE / "MiohApp.swift").read_text()
    source = (STANDALONE / "MiohVideoRangeSelection.swift").read_text()
    assert "frameRate: runner.sourceInfo?.frameRate ?? 0" in app
    assert app.count("    rememberRange()\n") == 4   # start, length, end and the whole video
    assert "self.rangeMemory.range(for: url, duration: info.durationSeconds)" in app
    for piece in ('prompt: "H:M:S"', 'prompt: "フレーム"', 'prompt: "秒数"'):
        assert piece in source


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("swiftc"), reason="Swift required")
def test_mioh_range_input_and_memory(tmp_path):
    harness = r'''
import Foundation
@main struct Main {
  static func main() {
    typealias I = MiohRangeInput
    precondition(I.seconds(fromTimecode: "1:23:45.5") == 5025.5)
    precondition(I.seconds(fromTimecode: " 23:45 ") == 1425)
    precondition(I.seconds(fromTimecode: "90") == 90)
    precondition(I.seconds(fromTimecode: "１：０２") == 62)
    for bad in ["", "1:", "1:75", "1:2:3:4", "1.5:00", "abc", "-3", "1e3"] {
      precondition(I.seconds(fromTimecode: bad) == nil, "\(bad)")
    }
    precondition(I.frameNumber("529") == 529 && I.frameNumber("-1") == nil && I.frameNumber("1.5") == nil)
    // every frame survives the round trip and falls inside [start, end) by its own time
    for rate in [23.976, 29.97002997002997, 30.0, 59.94005994005994] {
      let duration = 3000.0 / rate
      for n in [0, 1, 2, 29, 30, 529, 1800, 2998] {
        let start = I.startSeconds(ofFrame: n, frameRate: rate)
        let end = I.endSeconds(includingFrame: n, frameRate: rate, duration: duration)
        precondition(I.frame(at: start, frameRate: rate) == n, "start \(n) @ \(rate)")
        precondition(I.lastFrame(endSeconds: end, duration: duration, frameRate: rate) == n, "end \(n) @ \(rate)")
        let pts = Double(n) / rate
        precondition(pts >= start && pts < end && Double(n + 1) / rate >= end)
        if n > 0 { precondition(Double(n - 1) / rate < start) }
      }
      precondition(I.endSeconds(includingFrame: 2999, frameRate: rate, duration: duration) == duration)
      precondition(I.lastFrame(endSeconds: duration, duration: duration, frameRate: rate) == 2999)
    }
    let suite = "mioh.range.test.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suite)!
    defer { defaults.removePersistentDomain(forName: suite) }
    let memory = MiohRangeMemory(defaults: defaults)
    let url = URL(fileURLWithPath: "/tmp/a.mp4"), other = URL(fileURLWithPath: "/tmp/b.mp4")
    memory.store(start: 10, end: 20, duration: 100, for: url)
    precondition(memory.range(for: url, duration: 100)! == (10, 20))
    precondition(memory.range(for: other, duration: 100) == nil)
    precondition(memory.range(for: url, duration: 200) == nil, "another file under the same name")
    memory.store(start: 0, end: 100, duration: 100, for: url)
    precondition(memory.range(for: url, duration: 100) == nil, "the whole video is not kept")
    for i in 0...MiohRangeMemory.maximumCount {
      memory.store(start: 1, end: 2, duration: 100, for: URL(fileURLWithPath: "/tmp/\(i).mp4"),
                   now: Date(timeIntervalSince1970: Double(i)))
    }
    precondition(memory.range(for: URL(fileURLWithPath: "/tmp/0.mp4"), duration: 100) == nil, "the oldest goes")
    precondition(memory.range(for: URL(fileURLWithPath: "/tmp/1.mp4"), duration: 100) != nil)
  }
}
'''
    main = tmp_path / "main.swift"
    main.write_text(harness)
    binary = tmp_path / "main"
    build = subprocess.run(["swiftc", "-parse-as-library", str(STANDALONE / "MiohVideoRangeSelection.swift"),
                            str(main), "-o", str(binary)], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    subprocess.run([str(binary)], check=True)
