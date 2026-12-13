import AVFoundation
import AVKit
import SwiftUI

@MainActor
final class MiohVideoPreviewController: ObservableObject {
  let player = AVPlayer()

  @Published private(set) var currentSeconds = 0.0
  @Published private(set) var isPlaying = false

  private var loadedURL: URL?
  private var timeObserver: Any?
  private var isScrubbing = false
  private var resumeAfterScrubbing = false

  init() {
    timeObserver = player.addPeriodicTimeObserver(
      forInterval: CMTime(seconds: 1.0 / 30.0, preferredTimescale: 60_000),
      queue: .main
    ) { [weak self] time in
      Task { @MainActor [weak self] in
        guard let self, !self.isScrubbing else { return }
        if time.seconds.isFinite { self.currentSeconds = max(0, time.seconds) }
        self.isPlaying = self.player.timeControlStatus == .playing
      }
    }
  }

  deinit {
    if let timeObserver { player.removeTimeObserver(timeObserver) }
  }

  func load(_ url: URL) {
    guard loadedURL != url else { return }
    player.pause()
    player.replaceCurrentItem(with: AVPlayerItem(url: url))
    player.actionAtItemEnd = .pause
    loadedURL = url
    currentSeconds = 0
    isPlaying = false
    isScrubbing = false
    resumeAfterScrubbing = false
  }

  func seek(to seconds: Double, duration: Double, timescale: CMTimeScale = 60_000) {
    let clamped = min(max(0, seconds), max(0, duration))
    currentSeconds = clamped
    player.seek(
      to: CMTime(seconds: clamped, preferredTimescale: timescale),
      toleranceBefore: .zero,
      toleranceAfter: .zero
    )
  }

  func setScrubbing(_ editing: Bool) {
    if editing, !isScrubbing {
      resumeAfterScrubbing = player.timeControlStatus == .playing
      isScrubbing = true
      player.pause()
      isPlaying = false
    } else if !editing, isScrubbing {
      isScrubbing = false
      if resumeAfterScrubbing {
        player.play()
        isPlaying = true
      }
      resumeAfterScrubbing = false
    }
  }

  func togglePlayback(duration: Double, start: Double = 0, timescale: CMTimeScale = 60_000) {
    guard duration > 0 else { return }
    if player.timeControlStatus == .playing {
      player.pause()
      isPlaying = false
    } else {
      if currentSeconds >= duration - 0.01 {
        seek(to: start, duration: duration, timescale: timescale)
      }
      player.play()
      isPlaying = true
    }
  }

  func pause() {
    player.pause()
    isPlaying = false
  }
}

/// The picture only: AVKit's own controls have a fixed 15-second skip, so the selector below supplies the controls.
struct MiohVideoPreviewSurface: NSViewRepresentable {
  let player: AVPlayer

  func makeNSView(context: Context) -> AVPlayerView {
    let view = AVPlayerView()
    view.controlsStyle = .none
    view.player = player
    return view
  }

  func updateNSView(_ view: AVPlayerView, context: Context) {
    if view.player !== player { view.player = player }
  }
}

/// Typing a range as H:M:S or as frame numbers. Frames count from 0 in the source video; the end frame is the last
/// one included, while the range itself is half open (the frame at its end time is not exported).
enum MiohRangeInput {
  /// The boundary sits this far before a frame's time, so the frame stays on the intended side of it.
  static let margin = 0.001

  /// "1:23:45.6", "23:45" or "90" in seconds; full-width digits and colons as a Japanese input method types them.
  static func seconds(fromTimecode text: String) -> Double? {
    let halfWidth = text.applyingTransform(.fullwidthToHalfwidth, reverse: false) ?? text
    let parts = halfWidth.trimmingCharacters(in: .whitespacesAndNewlines)
      .split(separator: ":", omittingEmptySubsequences: false)
    guard (1...3).contains(parts.count) else { return nil }
    var total = 0.0
    for (index, part) in parts.enumerated() {
      guard !part.isEmpty, part.allSatisfy({ $0.isASCII && ($0.isNumber || $0 == ".") }),
        let value = Double(part), index == parts.count - 1 || value == value.rounded(),
        index == 0 || value < 60
      else { return nil }
      total = total * 60 + value
    }
    return total
  }

  static func frameNumber(_ text: String) -> Int? {
    let halfWidth = text.applyingTransform(.fullwidthToHalfwidth, reverse: false) ?? text
    guard let value = Int(halfWidth.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0 else { return nil }
    return value
  }

  static func frameCount(duration: Double, frameRate: Double) -> Int {
    max(0, Int((duration * frameRate).rounded()))
  }

  /// The frame whose time is nearest to `seconds`.
  static func frame(at seconds: Double, frameRate: Double) -> Int {
    max(0, Int((seconds * frameRate).rounded()))
  }

  static func startSeconds(ofFrame frame: Int, frameRate: Double) -> Double {
    max(0, Double(frame) / frameRate - margin)
  }

  /// The end of a range whose last frame is `frame` (the whole video's end for its last frame or beyond).
  static func endSeconds(includingFrame frame: Int, frameRate: Double, duration: Double) -> Double {
    frame + 1 >= frameCount(duration: duration, frameRate: frameRate)
      ? duration : Double(frame + 1) / frameRate - margin
  }

  static func lastFrame(endSeconds: Double, duration: Double, frameRate: Double) -> Int {
    let count = frameCount(duration: duration, frameRate: frameRate)
    return max(0, min(count, frame(at: endSeconds, frameRate: frameRate)) - 1)
  }
}

/// The range chosen for each video, so that it is still there when the video is opened again.
struct MiohRangeMemory {
  struct Entry: Codable, Equatable {
    var start: Double
    var end: Double
    var duration: Double
    var saved: Date
  }
  static let key = "mioh.videoRanges.v1"
  static let maximumCount = 300
  var defaults: UserDefaults = .standard

  private func entries() -> [String: Entry] {
    guard let data = defaults.data(forKey: Self.key) else { return [:] }
    return (try? JSONDecoder().decode([String: Entry].self, from: data)) ?? [:]
  }

  /// The saved range of the video at `url`, unless the file there now has another length.
  func range(for url: URL, duration: Double) -> (start: Double, end: Double)? {
    guard let entry = entries()[url.standardizedFileURL.path], abs(entry.duration - duration) < 0.5,
      entry.start >= 0, entry.start < entry.end, entry.start < duration
    else { return nil }
    return (entry.start, min(entry.end, duration))
  }

  /// Keeps the range (the whole video is not kept: it is what an unknown video starts with).
  func store(start: Double, end: Double, duration: Double, for url: URL, now: Date = Date()) {
    var all = entries()
    let path = url.standardizedFileURL.path
    if start <= 0.000_5 && end >= duration - 0.000_5 {
      all[path] = nil
    } else {
      all[path] = Entry(start: start, end: end, duration: duration, saved: now)
    }
    while all.count > Self.maximumCount, let oldest = all.min(by: { $0.value.saved < $1.value.saved })?.key {
      all[oldest] = nil
    }
    if let data = try? JSONEncoder().encode(all) { defaults.set(data, forKey: Self.key) }
  }
}

/// A text field that applies what was typed on Return or on leaving it, and never reformats while being typed in.
private struct MiohCommitField: View {
  let text: String
  let prompt: String
  let width: CGFloat
  /// Applies the typed text; text it cannot read is dropped.
  let commit: (String) -> Void

  @State private var draft = ""
  @FocusState private var isFocused: Bool

  var body: some View {
    TextField(prompt, text: $draft)
      .textFieldStyle(.roundedBorder)
      .labelsHidden()
      .font(.body.monospacedDigit())
      .multilineTextAlignment(.trailing)
      .frame(width: width)
      .focused($isFocused)
      .onAppear { draft = text }
      .onChange(of: text) { _, value in draft = value }
      .onChange(of: isFocused) { _, focused in if !focused { apply() } }
      .onSubmit(apply)
  }

  private func apply() {
    guard draft != text else { return }
    commit(draft)
    draft = text
  }
}

struct MiohVideoRangeSelector: View {
  private enum TimeInputField: Hashable { case start, duration, end }

  let url: URL
  let duration: Double
  let frameRate: Double
  let start: Double
  let end: Double
  let isDisabled: Bool
  let setStart: (Double) -> Void
  let setDuration: (Double) -> Void
  let setEnd: (Double) -> Void
  let selectFull: () -> Void

  @StateObject private var preview = MiohVideoPreviewController()
  @State private var isHoveringPreview = false

  /// Shown over the picture while the pointer is on it.
  private var skipControls: some View {
    HStack(spacing: 14) {
      skipButton(-10, label: "10秒戻る") { Image(systemName: "gobackward.10") }
      skipButton(-1, label: "1秒戻る") { Text("-1") }
      Button {
        preview.togglePlayback(duration: duration)
      } label: {
        Image(systemName: preview.isPlaying ? "pause.fill" : "play.fill")
          .frame(width: 24, height: 24)
          .contentShape(Rectangle())
      }
      .help(preview.isPlaying ? "一時停止" : "再生")
      skipButton(1, label: "1秒進む") { Text("+1") }
      skipButton(10, label: "10秒進む") { Image(systemName: "goforward.10") }
    }
    .buttonStyle(.plain)
    .font(.body.weight(.semibold).monospacedDigit())
    .foregroundStyle(.white)
    .padding(.horizontal, 14)
    .padding(.vertical, 6)
    .background(.black.opacity(0.6), in: Capsule())
  }

  private func skipButton<Icon: View>(
    _ seconds: Double, label: String, @ViewBuilder icon: () -> Icon
  ) -> some View {
    Button {
      preview.seek(to: preview.currentSeconds + seconds, duration: duration)
    } label: {
      icon()
        .frame(width: 24, height: 24)
        .contentShape(Rectangle())
    }
    .help(label)
    .accessibilityLabel(label)
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      MiohVideoPreviewSurface(player: preview.player)
        .frame(maxWidth: .infinity)
        .frame(height: 300)
        .background(Color.black)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(alignment: .bottom) {
          skipControls
            .padding(.bottom, 10)
            .opacity(isHoveringPreview ? 1 : 0)
            .animation(.easeOut(duration: 0.15), value: isHoveringPreview)
        }
        .onHover { isHoveringPreview = $0 }

      Slider(
        value: Binding(
          get: { min(max(0, preview.currentSeconds), safeDuration) },
          set: { preview.seek(to: $0, duration: duration) }
        ),
        in: 0...safeDuration,
        step: 0.01,
        onEditingChanged: preview.setScrubbing
      )

      HStack(spacing: 10) {
        Button {
          preview.togglePlayback(duration: duration)
        } label: {
          Label(
            preview.isPlaying ? "一時停止" : "再生",
            systemImage: preview.isPlaying ? "pause.fill" : "play.fill"
          )
        }
        Text("\(Self.timecode(preview.currentSeconds)) / \(Self.timecode(duration))")
          .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        Spacer()
        Button("開始位置へ") { preview.seek(to: start, duration: duration) }
        Button("ここを開始に") { setStart(preview.currentSeconds) }
          .buttonStyle(.borderedProminent)
        Button("ここを終了に") { setEnd(preview.currentSeconds) }
          .buttonStyle(.borderedProminent)
        Button("終了位置へ") { preview.seek(to: end, duration: duration) }
      }
      .controlSize(.small)

      MiohRangeTimeline(duration: duration, start: start, end: end)
      HStack {
        Text(Self.timecode(start))
        Spacer()
        Text(selectionSummary).foregroundStyle(.secondary)
        Spacer()
        Text(Self.timecode(end))
      }
      .font(.caption.monospacedDigit())

      HStack {
        Text("共通目盛（動画全体）")
          .font(.caption.weight(.semibold))
        Text("先頭  \(Self.timecode(0))")
        Spacer()
        Text("末尾  \(Self.timecode(duration))")
      }
      .font(.caption.monospacedDigit())
      .foregroundStyle(.secondary)

      timeField("開始時刻", field: .start, value: start, minimum: 0,
                maximum: max(0.01, end - 0.05), setter: setStart)
      timeField("選択時間（長さ）", field: .duration, value: max(0, end - start),
                minimum: 0.05, maximum: max(0.05, duration - start), setter: setDuration)
      timeField("終了時刻", field: .end, value: end,
                minimum: min(duration, start + 0.05), maximum: max(0.01, duration), setter: setEnd)

      HStack {
        Button("動画全体を選択", action: selectFull)
        Spacer()
        Text("時刻（H:M:S）・フレーム番号・秒のどれでも入力できます。フレーム番号は元の動画のもので、先頭が0、終了フレームは範囲に含みます。選んだ範囲は動画ごとに保存されます。")
          .font(.caption).foregroundStyle(.secondary)
      }
    }
    .disabled(isDisabled || duration <= 0)
    .onAppear { preview.load(url) }
    .onChange(of: url) { _, value in preview.load(value) }
    .onChange(of: isDisabled) { _, disabled in if disabled { preview.pause() } }
    .onDisappear { preview.pause() }
  }

  private var selectionSummary: String {
    let length = "選択: \(Self.timecode(max(0, end - start)))"
    guard hasFrames else { return length }
    let first = MiohRangeInput.frame(at: start, frameRate: frameRate)
    let last = MiohRangeInput.lastFrame(endSeconds: end, duration: duration, frameRate: frameRate)
    return "\(length)（\(first)〜\(last)フレーム、\(max(0, last - first + 1))枚）"
  }

  private var hasFrames: Bool { frameRate.isFinite && frameRate > 0 }

  private func frameText(_ field: TimeInputField, value: Double) -> String {
    switch field {
    case .start: return String(MiohRangeInput.frame(at: value, frameRate: frameRate))
    case .duration: return String(MiohRangeInput.frameCount(duration: value, frameRate: frameRate))
    case .end:
      return String(MiohRangeInput.lastFrame(endSeconds: value, duration: duration, frameRate: frameRate))
    }
  }

  /// The seconds a typed frame number (a count, for the length) stands for.
  private func seconds(ofFrames number: Int, field: TimeInputField) -> Double {
    switch field {
    case .start: return MiohRangeInput.startSeconds(ofFrame: number, frameRate: frameRate)
    case .duration: return Double(number) / frameRate
    case .end:
      return MiohRangeInput.endSeconds(includingFrame: number, frameRate: frameRate, duration: duration)
    }
  }

  private func timeField(
    _ title: String,
    field: TimeInputField,
    value: Double,
    minimum: Double,
    maximum: Double,
    setter: @escaping (Double) -> Void
  ) -> some View {
    let safeMaximum = max(minimum + 0.01, maximum)
    let set = { (typed: Double) in setter(min(max(minimum, typed), safeMaximum)) }
    let binding = Binding<Double>(
      get: { min(max(minimum, value), safeMaximum) },
      set: set
    )
    return LabeledContent(title) {
      HStack(spacing: 8) {
        Slider(value: binding, in: 0...safeDuration, step: 0.01)
          .frame(minWidth: 120)
        MiohCommitField(text: Self.timecode(value), prompt: "H:M:S", width: 104) { typed in
          if let seconds = MiohRangeInput.seconds(fromTimecode: typed) { set(seconds) }
        }
        .help("時:分:秒（例 1:23:45.50、23:45）")
        if hasFrames {
          MiohCommitField(text: frameText(field, value: value), prompt: "フレーム", width: 76) { typed in
            if let number = MiohRangeInput.frameNumber(typed) { set(seconds(ofFrames: number, field: field)) }
          }
          .help(field == .duration ? "枚数" : "フレーム番号（先頭が0）")
          Text(field == .duration ? "枚" : "F").foregroundStyle(.secondary)
        }
        MiohCommitField(text: String(format: "%.3f", value), prompt: "秒数", width: 84) { typed in
          if let seconds = Double(typed.trimmingCharacters(in: .whitespaces)), seconds.isFinite { set(seconds) }
        }
        Text("秒").foregroundStyle(.secondary)
      }
    }
  }

  private var safeDuration: Double { max(0.01, duration.isFinite ? duration : 0.01) }

  static func timecode(_ seconds: Double) -> String {
    guard seconds.isFinite, seconds >= 0 else { return "00:00.00" }
    let centiseconds = Int((seconds * 100).rounded())
    let hours = centiseconds / 360_000
    let minutes = (centiseconds / 6_000) % 60
    let remainder = centiseconds % 6_000
    return hours > 0
      ? String(format: "%d:%02d:%02d.%02d", hours, minutes, remainder / 100, remainder % 100)
      : String(format: "%02d:%02d.%02d", minutes, remainder / 100, remainder % 100)
  }
}

private struct MiohRangeTimeline: View {
  let duration: Double
  let start: Double
  let end: Double

  var body: some View {
    GeometryReader { geometry in
      let safeDuration = max(0.001, duration)
      let startFraction = min(1, max(0, start / safeDuration))
      let endFraction = min(1, max(startFraction, end / safeDuration))
      ZStack(alignment: .leading) {
        Capsule().fill(Color.secondary.opacity(0.18))
        Capsule().fill(Color.accentColor)
          .frame(width: max(2, geometry.size.width * (endFraction - startFraction)))
          .offset(x: geometry.size.width * startFraction)
      }
    }
    .frame(height: 10)
  }
}
