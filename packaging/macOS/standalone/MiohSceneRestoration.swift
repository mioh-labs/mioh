import AVKit
import SwiftUI

struct MiohRestorationScene: Identifiable {
  static let original = "mioh-original-scene"
  let start: Int64
  let end: Int64
  let firstFramePTS: Int64
  let lastFramePTS: Int64
  let previousPTS: Int64?
  let frames: Int
  var model: String
  var pack: String
  var id: Int64 { start }
}

struct MiohSceneSource: Equatable {
  let url: URL
  let size: Int?
  let modified: Date?
  let start: Int64
  let end: Int64

  init(_ url: URL, start: Double, end: Double) throws {
    let info = try url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
    self.url = url
    size = info.fileSize
    modified = info.contentModificationDate
    self.start = Int64((start * 1e9).rounded())
    self.end = Int64((end * 1e9).rounded())
  }
}

enum MiohSceneScan {
  static func arguments(_ source: MiohSceneSource) -> [String] {
    // Keep original presentation times after an input seek. The metadata filter prints integer
    // nanoseconds, including the PTS immediately before each cut for the FPS conversion gate.
    let filter = "scale=-2:'min(ih,360)',settb=1/1000000000,select='gte(scene,0)',metadata=mode=print:key=lavfi.scene_score:file=-"
    return ["-v", "error", "-nostdin", "-copyts", "-start_at_zero",
      "-ss", String(Double(source.start) / 1e9), "-t", String(Double(source.end - source.start) / 1e9),
      "-i", source.url.path, "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filter, "-f", "null", "-"]
  }

  static func scenes(report: URL, source: MiohSceneSource, model: String, pack: String,
                     threshold: Double, minimumFrames: Int) async throws -> [MiohRestorationScene] {
    var rows: [(start: Int64, previous: Int64?, frame: Int)] = [(source.start, nil, 0)]
    var frame = 0
    var stamp: Int64?
    var first: Int64?
    var previous: Int64?
    for try await line in report.lines {
      try Task.checkCancellation()
      if line.hasPrefix("frame:"), let prefix = line.range(of: " pts:") {
        stamp = Int64(line[prefix.upperBound...].drop(while: { $0 == " " }).prefix(while: { !$0.isWhitespace }))
      } else if line.hasPrefix("lavfi.scene_score=") {
        guard let pts = stamp, let score = Double(line.dropFirst("lavfi.scene_score=".count)) else {
          throw RunnerError.unsupportedFeature("シーン検出の時刻を読み取れません")
        }
        stamp = nil
        guard pts >= source.start, pts < source.end else { continue }
        if let previous, pts <= previous { throw RunnerError.unsupportedFeature("映像の表示時刻が連続していません") }
        if score > threshold, frame - rows[rows.count - 1].frame >= minimumFrames {
          rows.append((pts, previous, frame))
        }
        if first == nil { first = pts }
        previous = pts
        frame += 1
      }
    }
    guard let first, let last = previous else {
      throw RunnerError.unsupportedFeature("指定範囲に映像フレームがありません")
    }
    if rows.count > 1, frame - rows[rows.count - 1].frame < minimumFrames { rows.removeLast() }
    return rows.indices.map { i in
      let next = i + 1 < rows.count ? rows[i + 1] : nil
      return MiohRestorationScene(
        start: rows[i].start, end: next?.start ?? source.end,
        firstFramePTS: i == 0 ? first : rows[i].start,
        lastFramePTS: next?.previous ?? last,
        previousPTS: rows[i].previous, frames: (next?.frame ?? frame) - rows[i].frame,
        model: model, pack: pack
      )
    }
  }
}

struct MiohSceneEditor: View {
  @ObservedObject var runner: RestorationRunner
  @State private var preview: MiohRestorationScene?

  var body: some View {
    Section("シーン別復元") {
      Toggle("シーンごとに復元モデルを指定", isOn: $runner.sceneMode)
      if runner.sceneMode {
        HStack {
          Text("検出しきい値")
          Slider(value: $runner.sceneThreshold, in: 0.05...0.95, step: 0.05)
            .frame(maxWidth: 150)
          Text(runner.sceneThreshold, format: .number.precision(.fractionLength(2)))
          Stepper("最小 \(runner.sceneMinimumFrames) フレーム", value: $runner.sceneMinimumFrames, in: 1...300)
          Button(runner.scenes.isEmpty ? "シーンを検出" : "再検出") { runner.scanScenes() }
            .disabled(runner.sourceDurationSeconds <= 0)
        }
        if !runner.scenes.isEmpty {
          Text("\(runner.scenes.count) シーン").font(.caption)
          ScrollView {
            LazyVStack(alignment: .leading) {
              ForEach($runner.scenes) { $scene in
                HStack {
                  Button { preview = scene } label: { Image(systemName: "play.rectangle") }
                    .help("シーンの先頭から確認")
                  Text("\(time(scene.start)) – \(time(scene.end))").monospacedDigit()
                  Spacer()
                  Picker("復元モデル", selection: $scene.model) {
                    Text("復元しない").tag(MiohRestorationScene.original)
                    ForEach(runner.restorationModels, id: \.self) { model in
                      Text(restorationModelLabel(model)).tag(model)
                    }
                  }.labelsHidden().frame(maxWidth: 285)
                  if isIntegratedPackRestoration(scene.model) {
                    Button(scene.pack.isEmpty ? "パックを選択…" : URL(fileURLWithPath: scene.pack).lastPathComponent) {
                      let panel = NSOpenPanel()
                      panel.canChooseDirectories = true
                      panel.canChooseFiles = false
                      if panel.runModal() == .OK, let url = panel.url { scene.pack = url.path }
                    }.lineLimit(1).help(scene.pack)
                  }
                }
              }
            }
          }.frame(height: min(220, CGFloat(runner.scenes.count) * 34))
        }
      }
    }
    .disabled(runner.isRunning)
    .sheet(item: $preview) { scene in
      if let url = runner.inputURL {
        MiohScenePreview(url: url, scene: scene)
      }
    }
  }

  private func time(_ ns: Int64) -> String { MiohVideoRangeSelector.timecode(Double(ns) / 1e9) }
}

private struct MiohScenePreview: View {
  let url: URL
  let scene: MiohRestorationScene
  @Environment(\.dismiss) private var dismiss
  @StateObject private var playback = MiohVideoPreviewController()
  @AppStorage("mioh.scenePreviewMuted") private var isMuted = false

  private var start: Double { Double(scene.start) / 1e9 }
  private var end: Double { Double(scene.end) / 1e9 }
  private var duration: Double { end - start }
  // Seek inside the sample, allowing for the scan's nanosecond rounding.
  private var firstFrame: Double { Double(scene.firstFramePTS + 1) / 1e9 }
  private var lastFrame: Double { Double(scene.lastFramePTS + 1) / 1e9 }
  private var elapsed: Double { min(max(0, playback.currentSeconds - start), duration) }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      Text("元動画  \(MiohVideoRangeSelector.timecode(start)) – \(MiohVideoRangeSelector.timecode(end))")
        .font(.caption.monospacedDigit())
        .foregroundStyle(.secondary)
      MiohVideoPreviewSurface(player: playback.player)
        .frame(minWidth: 640, minHeight: 360)
        .background(.black)
      Slider(
        value: Binding(
          get: { elapsed },
          set: { seek(to: start + $0) }
        ),
        in: 0...duration,
        onEditingChanged: playback.setScrubbing
      )
      .accessibilityLabel("シーン内の再生位置")
      HStack {
        Button { seek(to: start) } label: {
          Label("先頭", systemImage: "backward.end.fill")
        }
        Button {
          playback.togglePlayback(
            duration: end, start: firstFrame,
            timescale: 1_000_000_000
          )
        } label: {
          Label(playback.isPlaying ? "一時停止" : "再生",
                systemImage: playback.isPlaying ? "pause.fill" : "play.fill")
        }
        Button {
          playback.pause()
          seek(to: end)
        } label: {
          Label("末尾", systemImage: "forward.end.fill")
        }
        Text("\(MiohVideoRangeSelector.timecode(elapsed)) / \(MiohVideoRangeSelector.timecode(duration))")
          .font(.caption.monospacedDigit())
        Spacer()
        Button { isMuted.toggle() } label: {
          Label(isMuted ? "消音を解除" : "消音",
                systemImage: isMuted ? "speaker.slash.fill" : "speaker.wave.2.fill")
        }
        Button("閉じる") { dismiss() }.keyboardShortcut(.cancelAction)
      }
    }
    .padding()
    .onAppear {
      playback.load(url)
      playback.player.currentItem?.forwardPlaybackEndTime =
        CMTime(value: scene.end - 1, timescale: 1_000_000_000)
      seek(to: start)
    }
    .onChange(of: isMuted, initial: true) { _, muted in
      playback.player.isMuted = muted
    }
    .onDisappear { playback.pause() }
  }

  private func seek(to seconds: Double) {
    // Start and end can sit between samples. Show the first and last actual frames
    // in the scene and let the slider span the whole selected time range.
    playback.seek(to: min(max(firstFrame, seconds), lastFrame), duration: end, timescale: 1_000_000_000)
  }
}
