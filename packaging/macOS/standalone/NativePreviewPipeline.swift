// SPDX-FileCopyrightText: Lada Authors
// SPDX-License-Identifier: AGPL-3.0

import AVFoundation
import Accelerate
import CoreAI
import CoreImage
import CoreML
import CoreVideo
import Darwin
import Foundation
import Metal

private let detectorSize = 640
private let prototypeSize = 160
private let restorationSize = 256
private let candidateCount = 8400
private let maximumTemporalBatchFrames = 180
/// A clip is one ROI Refine scene; without BasicVSR++ (pass-through restoration) it can be much longer.
private let maximumPassthroughTemporalBatchFrames = 1200
private let maximumInternalExportSegmentSeconds = 60.0

private func makeMetalBackedCIContext() -> CIContext {
  if let device = MTLCreateSystemDefaultDevice() {
    return CIContext(
      mtlDevice: device,
      options: [.cacheIntermediates: false]
    )
  }
  return CIContext(options: [.cacheIntermediates: false])
}

private struct NativePreviewConfiguration: Decodable {
  let mode: String?
  let input: String
  let inputByteCount: Int64?
  let inputSHA256: String?
  let outputDirectory: String
  let ffmpegTemporaryDirectory: String?
  let miohTemporaryDirectory: String?
  let outputFile: String?
  let ffmpeg: String?
  let detectionModel: String
  let detectionBackend: String?
  let detectionInputSize: Int?
  let detectionCandidateChannels: Int
  let detectionQueries: Int?
  let detectionLogitClasses: Int?
  let detectionMaxDet: Int?
  let detectionComputeUnits: String?
  let restorationModels: String
  let restorationRunner: String
  let restorationFrameCount: Int?
  let startNanoseconds: Int64
  // Cluster workers may decode a padded range while emitting only the core
  // range. This preserves temporal warm-up/crossfade context without making
  // adjacent workers write duplicate frames.
  let decodeEndNanoseconds: Int64?
  let outputCoreStartNanoseconds: Int64?
  let outputCoreEndNanoseconds: Int64?
  let sceneFrames: Int?
  let scenePreviousPTS: Int64?
  let workerMode: Bool?
  let jobID: String?
  let attemptID: String?
  let generation: Int
  let splitMode: String?
  let segmentCount: Int?
  let segmentSeconds: Double
  let bufferLimitSeconds: Double
  let temporalBatchFrames: Int
  let temporalOverlap: Int?
  let ringCapacity: Int
  let decoderBackend: String?
  let detailedDiagnostics: Bool?
  let exportDetectionMasks: Bool?
  let overwriteDetectionMasks: Bool?
  let nativeParallelWorkers: Int?
  let confidenceThreshold: Float
  let iouThreshold: Float
  let contextFraction: Float
  let blendFeather: Float?
  /// Paste the restoration only over the detected mosaic (plus a margin),
  /// not over the whole crop rectangle. Absent (older configurations) keeps
  /// the whole-crop paste.
  let restoreMaskOnly: Bool?
  /// How overlapping mosaics become restoration ROIs. Absent or
  /// "perDetection" restores each detection (the established behaviour);
  /// "labelField" gives every mosaic pixel one owner (CELF, see
  /// MosaicLabelFieldTracker.swift).
  let multiMosaicMode: String?
  let sharpenStrength: Float?
  let detailBoost: Float?
  let textureMix: Float?
  let smoothStrength: Float?
  let effectUpscale: Int?
  let roiEnhancerModel: String?
  let roiEnhancerStrength: Float?
  let roiEnhancerScale: Int?
  let roiExpertMode: Bool?
  /// SwiftVR and ROI Distill: Apple temporal noise filter; 0 or absent is off.
  let swiftVRTemporalFilter: Float?
  /// SwiftVR only: frames on each side that the stabilization blends; 1 if absent.
  let swiftVRStabilizationRadius: Int?
  /// SwiftVR and ROI Distill: frames over which the crop view is averaged;
  /// 0 or 1 is off, absent is 0 (configurations written before it).
  let swiftVRFrameSmoothing: Int?
  /// ROI Refine: ROI Distill model (roi-distill-x2.mlmodelc) layered on refined scenes whose largest crop side
  /// exceeds `roiRefineDistillMinimumCrop` source pixels (default 512). Absent: no Distill layer.
  let roiRefineDistillModel: String?
  let roiRefineDistillMinimumCrop: Int?
  /// How much of Distill's detail the layer adds, 0...1 (absent: all of it).
  let roiRefineDistillStrength: Float?
  /// Largest internal LTX canvas. Absent defaults to 512; 1024 is an explicit opt-in.
  let roiRefineMaximumWindowSide: Int?
  /// Clean continuation frames carried between adjacent 33-frame LTX windows.
  let roiRefineConditionFrames: Int?
  /// Denoising steps per LTX window, 1...8. Absent defaults to the pack's 2.
  let roiRefineSteps: Int?
  /// Match the refined ROI's coarse colour to the BasicVSR++ crop (matchSwiftVRColour). Absent defaults to true.
  let roiRefineColourMatch: Bool?
  let roiRefineOutputCorrections: Bool?
  let roiRefineTemporalNoiseCorrelation: Float?
  let roiRefineSeed: Int?
  let roiRefineMemoryFirst: Bool?
  let roiRefineMLXCacheMiB: Int?
  let roiRefineRingCapacity: Int?
  let roiRefineAlignedVAE: Bool?
  let roiRefinePruneTokens: Bool?
  let roiRefineTensorOpsTile: String?
  let roiRefinePreserveRestoration: Bool?
  let roiRefineMaximumNoiseSigma: Float?

  /// Frames per LTX window (8n + 1). Absent defaults to 33; longer needs the pack's constants-f<frames>.
  let roiRefineWindowFrames: Int?
  /// Step between overlapping LTX window starts in frames (8n), the windows averaged in latent space after every
  /// denoising step. Absent or 0: windows chained on the previous window's last frames.
  let roiRefineWindowHop: Int?
  /// CFG / STG / guidance rescale for ROI Refine (ltx-trainer validation: 3 / 1 / 0.7). Absent: 1 / 0 / 0 (off).
  let roiRefineCFGScale: Float?
  let roiRefineSTGScale: Float?
  let roiRefineGuidanceRescale: Float?
  let detectionEmptyLookahead: Int?
  let detectionMaskReuseSkipFrames: Int?
  let detectFaceMosaics: Bool?
  let crossfade: Bool?
  // The exact target rate: 29.970fps arrives as 30000/1001, never as 30.
  // A configuration written before rational rates omits the denominator, and
  // the whole-number request is then resolved against the source timebase.
  let targetFPS: Int?
  let targetFPSDenominator: Int?
  // Preview may cap only high-rate sources without trying to up-convert
  // 23.976/25/29.97fps inputs. The source NTSC/integer family is preserved.
  let maximumFPS: Int?
  let preFPSConversion: Bool?
  let videoCodec: String?
  let averageBitRate: Int?
  let bitrateMultiplier: Double?
  let mp4FastStart: Bool?
  /// Continue a stopped export from completed `export-gN-XXXXXX.mp4` files in outputDirectory.
  let resumeExistingSegments: Bool?

  var isExport: Bool { mode == "export" }
  var isWorker: Bool { workerMode ?? false }
}

private enum NativePreviewError: LocalizedError {
  case invalidArguments
  case invalidConfiguration(String)
  case missingVideoTrack
  case reader(String)
  case pixelBuffer(String)
  case detector(String)
  case restorer(String)
  case export(String)

  var errorDescription: String? {
    switch self {
    case .invalidArguments:
      return "usage: mioh-native-coreai-preview <configuration.json>"
    case .invalidConfiguration(let message):
      return "invalid native preview configuration: \(message)"
    case .missingVideoTrack:
      return "input has no video track"
    case .reader(let message):
      return "native preview decoder failed: \(message)"
    case .pixelBuffer(let message):
      return "native preview pixel buffer failed: \(message)"
    case .detector(let message):
      return "native preview detector failed: \(message)"
    case .restorer(let message):
      return "native preview restorer failed: \(message)"
    case .export(let message):
      return "native export failed: \(message)"
    }
  }
}

/// Only numeric context and error identities are logged. Localized NSError
/// descriptions and arbitrary userInfo can contain source titles, paths or URLs.
private enum NativeDecodeDiagnostics {
  static func failure(
    _ error: Error,
    stage: String,
    decodedFrames: Int = 0,
    lastPTS: Int64? = nil,
    readerStatus: Int? = nil,
    readerError: Error? = nil,
    sidecarStatus: Int? = nil,
    sidecarError: Error? = nil
  ) -> NativePreviewError {
    var nodes: [[String: Any]] = []
    var seen = Set<ObjectIdentifier>()
    var truncated = false
    func visit(_ error: NSError, at path: String, depth: Int = 0) {
      guard depth < 8, nodes.count < 16 else {
        truncated = true
        return
      }
      guard seen.insert(ObjectIdentifier(error)).inserted else { return }
      // System error domains are identifiers, not free-text diagnostics.
      let domain = error.domain
      let safeDomain = domain.count <= 128
        && domain.range(of: #"^[A-Za-z0-9_.-]+$"#, options: .regularExpression) != nil
        ? domain : "[redacted-domain]"
      nodes.append(["source": path, "domain": safeDomain, "code": error.code])
      if let underlying = error.userInfo[NSUnderlyingErrorKey] as? NSError {
        visit(underlying, at: path + ".underlying", depth: depth + 1)
      }
      if let underlying = error.userInfo[NSMultipleUnderlyingErrorsKey] as? [NSError] {
        for (index, child) in underlying.prefix(16).enumerated() {
          visit(child, at: path + ".underlying[\(index)]", depth: depth + 1)
        }
        if underlying.count > 16 { truncated = true }
      }
    }
    visit(error as NSError, at: "thrown")
    if let readerError { visit(readerError as NSError, at: "reader") }
    if let sidecarError { visit(sidecarError as NSError, at: "sidecar") }
    let version = ProcessInfo.processInfo.operatingSystemVersion
    var payload: [String: Any] = [
      "stage": stage,
      "decoded_frames": decodedFrames,
      "last_decoded_pts_ns": lastPTS.map { $0 as Any } ?? NSNull(),
      "last_decoded_seconds": lastPTS.map { Double($0) / 1_000_000_000 as Any }
        ?? NSNull(),
      "errors": nodes,
      "error_chain_truncated": truncated,
      "macos": "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)",
    ]
    if let readerStatus { payload["reader_status"] = readerStatus }
    if let sidecarStatus { payload["sidecar_status"] = sidecarStatus }
    // These decoder-generated invariant messages are fixed strings, unlike
    // Foundation's localized descriptions. Preserve them for diagnostics.
    if let native = error as? NativePreviewError, case .reader(let reason) = native {
      payload["decoder_reason"] = reason
    }
    guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
      let json = String(data: data, encoding: .utf8)
    else { return .reader("decoder diagnostics could not be serialized") }
    return .reader(json)
  }
}

private enum MiohCoreAIModelLoader {
  static func load(_ modelURL: URL) async throws -> AIModel {
    let options = try specializationOptions()
    if modelURL.pathExtension.lowercased() == "aimodel" {
      return try await AIModel.specialize(
        contentsOf: modelURL,
        options: options,
        cache: .default,
        cachePolicy: try cachePolicy()
      )
    }
    return try await AIModel(contentsOf: modelURL, options: options)
  }

  private static func specializationOptions() throws -> SpecializationOptions {
    let rawValue = ProcessInfo.processInfo.environment[
      "MIOH_COREAI_PREFERRED_COMPUTE"
    ]?
      .trimmingCharacters(in: .whitespacesAndNewlines)
      .lowercased()
    let options: SpecializationOptions
    switch rawValue {
    case nil, "", "default", "all":
      options = .default
    case "gpu":
      options = SpecializationOptions(preferredComputeUnitKind: .gpu)
    case "ane", "neuralengine", "neural_engine":
      options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    case "cpu":
      options = .cpuOnly
    default:
      throw NativePreviewError.invalidConfiguration(
        "MIOH_COREAI_PREFERRED_COMPUTE must be default, gpu, ane, or cpu"
      )
    }
    return try applyingRuntimeSpecializationOverrides(to: options)
  }

  private static func applyingRuntimeSpecializationOverrides(
    to options: SpecializationOptions
  ) throws -> SpecializationOptions {
    var result = options
    let rawValue = ProcessInfo.processInfo.environment[
      "MIOH_COREAI_EXPECT_FREQUENT_RESHAPES"
    ]?
      .trimmingCharacters(in: .whitespacesAndNewlines)
      .lowercased()
    switch rawValue {
    case nil, "", "0", "false", "no", "default":
      break
    case "1", "true", "yes":
      result.expectFrequentReshapes = true
    default:
      throw NativePreviewError.invalidConfiguration(
        "MIOH_COREAI_EXPECT_FREQUENT_RESHAPES must be 0 or 1"
      )
    }
    return result
  }

  private static func cachePolicy() throws -> AIModelCache.Policy {
    let rawValue = ProcessInfo.processInfo.environment[
      "MIOH_COREAI_CACHE_POLICY"
    ]?
      .trimmingCharacters(in: .whitespacesAndNewlines)
      .lowercased()
    switch rawValue {
    case nil, "", "default", "safe":
      return .default
    case "persistent":
      return AIModelCache.Policy.persistent
    case "storage-pressure", "storage_pressure", "storagepressure":
      return AIModelCache.Policy(purgeConditions: [.storagePressure])
    case "source-change", "source_changed", "source-asset":
      return AIModelCache.Policy(purgeConditions: [.sourceAssetChangedOrDeleted])
    case "none", "no-purge", "nopurge":
      return AIModelCache.Policy(purgeConditions: [])
    default:
      throw NativePreviewError.invalidConfiguration(
        "MIOH_COREAI_CACHE_POLICY must be default, persistent, storage-pressure, source-change, or none"
      )
    }
  }
}

private struct VideoDescription {
  let width: Int
  let height: Int
  let fpsNumerator: Int
  let fpsDenominator: Int
  let averageFPS: Double
  let durationSeconds: Double
  let estimatedDataRate: Double
}

private enum SourceFrameRate {
  /// A few long sample durations lower the track average without changing
  /// its normal cadence. Verify that cadence from compressed samples before
  /// deciding that a request would require frame interpolation. This reads
  /// at most 128 samples and does not start a pixel-buffer decoder.
  static func probe(
    asset: AVAsset, track: AVAssetTrack, averageFPS: Double
  ) async throws -> (numerator: Int, denominator: Int) {
    let reader = try AVAssetReader(asset: asset)
    defer { reader.cancelReading() }
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
    let provider = reader.outputProvider(for: output)
    try reader.start()
    var durations: [CMTime] = []
    while durations.count < 128, let sample = try await provider.next() {
      durations.append(sample.withUnsafeSampleBuffer {
        CMSampleBufferGetNumSamples($0) == 1 ? CMSampleBufferGetDuration($0) : .invalid
      })
    }
    return measured(averageFPS: averageFPS, durations: durations)
  }

  static func measured(
    averageFPS: Double, durations: [CMTime]
  ) -> (numerator: Int, denominator: Int) {
    let fallback = rational(averageFPS)
    guard averageFPS.isFinite, averageFPS > 0 else { return fallback }
    struct Rate: Hashable {
      let numerator: Int
      let denominator: Int
    }
    var counts: [Rate: Int] = [:]
    var validCount = 0
    for duration in durations where duration.isNumeric && duration.value > 0 {
      // The inverse duration is an exact rational, not a rounded decimal.
      guard duration.timescale > 0, duration.value <= Int64(Int32.max) else {
        continue
      }
      let divisor = greatestCommonDivisor(Int(duration.timescale), Int(duration.value))
      let rate = Rate(numerator: Int(duration.timescale) / divisor,
                      denominator: Int(duration.value) / divisor)
      counts[rate, default: 0] += 1
      validCount += 1
    }
    // Genuine VFR, short clips, and a cadence far from the track average
    // retain the existing average-rate policy. A single unusually short
    // sample (including an edit-list boundary) cannot raise the source rate.
    guard validCount >= 24, let dominant = counts.max(by: { $0.value < $1.value }),
      dominant.value * 10 >= validCount * 9 else { return fallback }
    let cadence = Double(dominant.key.numerator) / Double(dominant.key.denominator)
    guard abs(cadence - averageFPS) <= averageFPS * 0.01 else { return fallback }
    return (dominant.key.numerator, dominant.key.denominator)
  }

  static func rational(_ fps: Double) -> (numerator: Int, denominator: Int) {
    guard fps.isFinite, fps > 0 else { return (1, 1) }
    let ntscWhole = max(1, Int((fps * 1.001).rounded()))
    let ntsc = Double(ntscWhole) * 1000.0 / 1001.0
    if abs(fps - ntsc) < 0.001 {
      return (ntscWhole * 1000, 1001)
    }
    let whole = max(1, Int(fps.rounded()))
    if abs(fps - Double(whole)) < 0.001 {
      return (whole, 1)
    }
    let denominator = 1000
    let numerator = max(1, Int((fps * Double(denominator)).rounded()))
    let divisor = greatestCommonDivisor(numerator, denominator)
    return (numerator / divisor, denominator / divisor)
  }

  private static func greatestCommonDivisor(_ a: Int, _ b: Int) -> Int {
    var x = abs(a)
    var y = abs(b)
    while y != 0 {
      (x, y) = (y, x % y)
    }
    return max(1, x)
  }

  static func matches(
    _ lhs: (numerator: Int, denominator: Int),
    _ rhs: (numerator: Int, denominator: Int)
  ) -> Bool {
    Int64(lhs.numerator) * Int64(rhs.denominator)
      == Int64(rhs.numerator) * Int64(lhs.denominator)
  }
}

private struct DecodedFrame: @unchecked Sendable {
  let pixelBuffer: CVPixelBuffer
  let ptsNanoseconds: Int64
}

private struct ProcessedFrame: @unchecked Sendable {
  let pixelBuffer: CVPixelBuffer
  let ptsNanoseconds: Int64
  var celfCrossfadePrevious: LabelFieldFrame? = nil
  var crossfadeLaterWeight: Float? = nil
}

/// Frame rates are never converted between the integer and NTSC families.
/// A 59.94fps source halved is 29.97fps, a 60fps source halved is 30fps, and
/// the request itself only ever names the whole number.
enum NTSCFrameRate {
  /// True when `numerator / denominator` is a whole rate divided by 1.001.
  static func isNTSC(numerator: Int, denominator: Int) -> Bool {
    guard numerator > 0, denominator > 0 else { return false }
    let pulled = Double(numerator) * 1.001 / Double(denominator)
    return abs(pulled - pulled.rounded()) < 0.001 && pulled.rounded() >= 1
  }

  static func target(
    wholeFPS: Int,
    sourceNumerator: Int,
    sourceDenominator: Int
  ) -> (numerator: Int, denominator: Int) {
    let whole = max(1, wholeFPS)
    guard isNTSC(numerator: sourceNumerator, denominator: sourceDenominator)
    else {
      return (whole, 1)
    }
    return (whole * 1000, 1001)
  }
}

/// Selects the first source frame in each absolute target-rate time slot.
/// Slot zero is anchored at source PTS zero, so separate cluster shards make
/// the same decision in their overlap and never restart conversion phase at a
/// shard boundary. SegmentWriter emits the accepted frames at the requested
/// exact rational output rate.
private struct PTSFrameRateGate: Sendable {
  private let numerator: Double
  private let denominatorNanoseconds: Double
  private var lastSlot: Int64?

  init(numerator: Int, denominator: Int) {
    self.numerator = Double(max(1, numerator))
    denominatorNanoseconds = Double(max(1, denominator)) * 1_000_000_000
  }

  init(numerator: Int, denominator: Int, previousPTS: Int64?) {
    self.init(numerator: numerator, denominator: denominator)
    if let previousPTS { _ = accepts(previousPTS) }
  }

  mutating func accepts(_ ptsNanoseconds: Int64) -> Bool {
    let slot = Int64(
      floor(
        Double(max(0, ptsNanoseconds)) * numerator / denominatorNanoseconds
          + 1e-8
      )
    )
    guard slot != lastSlot else { return false }
    lastSlot = slot
    return true
  }
}

/// Opt-in, monotonic stage measurements. The timer reports even while a
/// producer or consumer is blocked; it never reads media paths or metadata.
private final class NativePipelineDiagnostics: @unchecked Sendable {
  private let lock = NSLock()
  private let reportLock = NSLock()
  private let generation: Int
  private let backend: String
  private let started = ProcessInfo.processInfo.systemUptime
  private var lastReport = ProcessInfo.processInfo.systemUptime
  private var sequence = 0
  private var active: [Int: (String, Double)] = [:]
  private var seconds: [String: Double] = [:]
  private var maxima: [String: Double] = [:]
  private var counts: [String: Int] = [:]
  private var positions: [String: Int64] = [:]
  private var gauges: [String: Double] = [:]
  private var previousSeconds: [String: Double] = [:]
  private var previousCounts: [String: Int] = [:]
  private var timer: DispatchSourceTimer?

  init(generation: Int, backend: String) {
    self.generation = generation
    self.backend = backend
  }

  func start() {
    report(event: "start")
    let source = DispatchSource.makeTimerSource(queue:
      DispatchQueue(label: "mioh.diagnostics", qos: .utility))
    source.schedule(deadline: .now() + 5, repeating: 5, leeway: .milliseconds(200))
    source.setEventHandler { [weak self] in self?.report(event: "interval") }
    timer = source
    source.resume()
  }

  func stop() {
    timer?.cancel()
    timer = nil
    report(event: "stop")
  }

  func begin(_ stage: String) -> Int {
    lock.withLock {
      sequence += 1
      active[sequence] = (stage, ProcessInfo.processInfo.systemUptime)
      return sequence
    }
  }

  func end(_ token: Int?, stage: String) {
    guard let token else { return }
    lock.withLock {
      guard let (_, start) = active.removeValue(forKey: token) else { return }
      let elapsed = max(0, ProcessInfo.processInfo.systemUptime - start)
      seconds[stage, default: 0] += elapsed
      maxima[stage] = max(maxima[stage] ?? 0, elapsed)
    }
  }

  func addSeconds(_ stage: String, _ value: Double) {
    lock.withLock { seconds[stage, default: 0] += max(0, value) }
  }

  func frames(_ stage: String, count: Int, pts: Int64? = nil) {
    lock.withLock {
      counts[stage, default: 0] += count
      if let pts { positions[stage] = pts }
    }
  }

  func gauge(_ name: String, _ value: Double) {
    lock.withLock { gauges[name] = value }
  }

  func report(event: String, extra: [String: Any] = [:]) {
    reportLock.lock()
    defer { reportLock.unlock() }
    let now = ProcessInfo.processInfo.systemUptime
    var payload: [String: Any] = lock.withLock {
      let interval = max(0.001, now - lastReport)
      var rates: [String: Double] = [:]
      for (name, count) in counts where ["decoded", "detected", "encoded"].contains(name) {
        rates[name] = Double(count - (previousCounts[name] ?? 0)) / interval
      }
      var delta: [String: Double] = [:]
      for (name, value) in seconds { delta[name] = value - (previousSeconds[name] ?? 0) }
      var activeTimes: [String: Double] = [:]
      for (_, (stage, start)) in active {
        activeTimes[stage] = max(activeTimes[stage] ?? 0, now - start)
      }
      previousCounts = counts
      previousSeconds = seconds
      lastReport = now
      return [
        "kind": "diagnostic", "generation": generation, "event": event,
        "decoder_backend": backend, "elapsed_seconds": now - started,
        "interval_seconds": interval, "interval_fps": rates,
        "frame_counts": counts, "last_pts_ns": positions,
        "stage_seconds_total": seconds, "stage_seconds_delta": delta,
        "stage_max_seconds": maxima, "active_stage_seconds": activeTimes,
        "gauges": gauges,
      ]
    }
    // Never include source URLs, NSError descriptions, command lines or raw
    // subprocess stderr. Metrics are process/system values and fixed keys only.
    payload["memory"] = Self.memorySnapshot()
    payload["thermal_state"] = ProcessInfo.processInfo.thermalState.rawValue
    let version = ProcessInfo.processInfo.operatingSystemVersion
    payload["macos"] = "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    #if arch(arm64)
      payload["process_architecture"] = "arm64"
    #elseif arch(x86_64)
      payload["process_architecture"] = "x86_64"
    #endif
    for (key, value) in extra { payload[key] = value }
    emit(payload)
  }

  static func memorySnapshot() -> [String: Any] {
    var result: [String: Any] = ["scope": "native_process_and_system"]
    var usage = rusage()
    if getrusage(RUSAGE_SELF, &usage) == 0 {
      result["process_cpu_user_seconds"] = Double(usage.ru_utime.tv_sec)
        + Double(usage.ru_utime.tv_usec) / 1_000_000
      result["process_cpu_system_seconds"] = Double(usage.ru_stime.tv_sec)
        + Double(usage.ru_stime.tv_usec) / 1_000_000
    }
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size
      / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    if status == KERN_SUCCESS {
      result["process_footprint_mib"] = Double(info.phys_footprint) / 1_048_576
      result["process_resident_mib"] = Double(info.resident_size) / 1_048_576
      // The ROI Refine server runs as a child process; count it so the totals match what the export uses.
      if let child = ROIRefineChildMemory.footprintMiB() {
        result["child_footprint_mib"] = child
        result["total_footprint_mib"] = Double(info.phys_footprint) / 1_048_576 + child
      }
    }
    var swap = xsw_usage()
    var size = MemoryLayout<xsw_usage>.size
    if sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0 {
      result["system_swap_used_mib"] = Double(swap.xsu_used) / 1_048_576
    }
    var pressure: Int32 = 0
    size = MemoryLayout<Int32>.size
    if sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nil, 0) == 0 {
      result["system_pressure_level"] = pressure
    }
    return result
  }
}

/// A bounded producer/consumer ring. Each slot retains its CVPixelBuffer
/// until it is handed to the consumer.
private final class PixelBufferRing: @unchecked Sendable {
  private let condition = NSCondition()
  private var slots: [DecodedFrame?]
  private var readIndex = 0
  private var writeIndex = 0
  private var count = 0
  private var finished = false
  private var stopped = false
  private var failure: Error?
  private let diagnostics: NativePipelineDiagnostics?

  init(capacity: Int, diagnostics: NativePipelineDiagnostics? = nil) {
    slots = Array(repeating: nil, count: max(2, capacity))
    self.diagnostics = diagnostics
    diagnostics?.gauge("ring_capacity", Double(slots.count))
  }

  func push(_ frame: DecodedFrame) -> Bool {
    condition.lock()
    defer { condition.unlock() }
    let wait = count == slots.count ? diagnostics?.begin("ring_full_wait") : nil
    defer { diagnostics?.end(wait, stage: "ring_full_wait") }
    while count == slots.count && !stopped {
      condition.wait()
    }
    guard !stopped else { return false }
    slots[writeIndex] = frame
    writeIndex = (writeIndex + 1) % slots.count
    count += 1
    diagnostics?.gauge("ring_buffered_frames", Double(count))
    condition.broadcast()
    return true
  }

  func pop() throws -> DecodedFrame? {
    condition.lock()
    defer { condition.unlock() }
    let wait = count == 0 ? diagnostics?.begin("ring_empty_wait") : nil
    defer { diagnostics?.end(wait, stage: "ring_empty_wait") }
    while count == 0 && !finished && !stopped {
      condition.wait()
    }
    if let failure {
      throw failure
    }
    guard count > 0 else { return nil }
    let frame = slots[readIndex]
    slots[readIndex] = nil
    readIndex = (readIndex + 1) % slots.count
    count -= 1
    diagnostics?.gauge("ring_buffered_frames", Double(count))
    condition.broadcast()
    return frame
  }

  func complete(_ error: Error? = nil) {
    condition.lock()
    failure = error
    finished = true
    condition.broadcast()
    condition.unlock()
  }

  func stop() {
    condition.lock()
    stopped = true
    slots = Array(repeating: nil, count: slots.count)
    count = 0
    diagnostics?.gauge("ring_buffered_frames", 0)
    condition.broadcast()
    condition.unlock()
  }
}

private struct H264BitReader {
  let bytes: [UInt8]
  private var bitPosition = 0

  mutating func unsignedExpGolomb() -> Int? {
    var leadingZeros = 0
    while true {
      guard let value = readBit() else { return nil }
      if value == 1 { break }
      leadingZeros += 1
      guard leadingZeros <= 31 else { return nil }
    }
    var result = (1 << leadingZeros) - 1
    for index in 0..<leadingZeros {
      guard let value = readBit() else { return nil }
      result += value << (leadingZeros - 1 - index)
    }
    return result
  }

  mutating func signedExpGolomb() -> Int? {
    guard let value = unsignedExpGolomb() else { return nil }
    return value.isMultiple(of: 2) ? -(value / 2) : (value + 1) / 2
  }

  mutating func fixedBits(_ count: Int) -> Int? {
    guard count >= 0 else { return nil }
    var result = 0
    for _ in 0..<count {
      guard let value = readBit() else { return nil }
      result = (result << 1) | value
    }
    return result
  }

  private mutating func readBit() -> Int? {
    guard bitPosition < bytes.count * 8 else { return nil }
    let value = Int(
      (bytes[bitPosition / 8] >> (7 - bitPosition % 8)) & 1
    )
    bitPosition += 1
    return value
  }
}

private enum H264SequenceParameters {
  static func maximumReorderFrames(
    bytes: UnsafePointer<UInt8>,
    count: Int
  ) -> Int? {
    guard count > 1 else { return nil }
    let nal = Array(UnsafeBufferPointer(start: bytes, count: count))
    guard nal[0] & 0x1f == 7 else { return nil }
    var rbsp: [UInt8] = []
    rbsp.reserveCapacity(count - 1)
    var zeroCount = 0
    for byte in nal.dropFirst() {
      if zeroCount >= 2, byte == 3 {
        zeroCount = 0
        continue
      }
      rbsp.append(byte)
      zeroCount = byte == 0 ? zeroCount + 1 : 0
    }
    var reader = H264BitReader(bytes: rbsp)
    guard let profile = reader.fixedBits(8),
      reader.fixedBits(8) != nil,
      reader.fixedBits(8) != nil,
      reader.unsignedExpGolomb() != nil
    else {
      return nil
    }

    let extendedProfiles: Set<Int> = [
      44, 83, 86, 100, 110, 118, 122, 128, 134, 135, 138, 139, 244,
    ]
    if extendedProfiles.contains(profile) {
      guard let chromaFormat = reader.unsignedExpGolomb() else { return nil }
      if chromaFormat == 3, reader.fixedBits(1) == nil { return nil }
      guard reader.unsignedExpGolomb() != nil,
        reader.unsignedExpGolomb() != nil,
        reader.fixedBits(1) != nil,
        let scalingMatrixPresent = reader.fixedBits(1)
      else {
        return nil
      }
      if scalingMatrixPresent == 1 {
        let listCount = chromaFormat == 3 ? 12 : 8
        for index in 0..<listCount {
          guard let present = reader.fixedBits(1) else { return nil }
          if present == 1,
            !skipScalingList(
              index < 6 ? 16 : 64,
              reader: &reader
            )
          {
            return nil
          }
        }
      }
    }

    guard reader.unsignedExpGolomb() != nil,
      let pictureOrderCountType = reader.unsignedExpGolomb()
    else {
      return nil
    }
    if pictureOrderCountType == 0 {
      guard reader.unsignedExpGolomb() != nil else { return nil }
    } else if pictureOrderCountType == 1 {
      guard reader.fixedBits(1) != nil,
        reader.signedExpGolomb() != nil,
        reader.signedExpGolomb() != nil,
        let cycleCount = reader.unsignedExpGolomb()
      else {
        return nil
      }
      for _ in 0..<cycleCount {
        guard reader.signedExpGolomb() != nil else { return nil }
      }
    } else if pictureOrderCountType != 2 {
      return nil
    }

    guard reader.unsignedExpGolomb() != nil,
      reader.fixedBits(1) != nil,
      reader.unsignedExpGolomb() != nil,
      reader.unsignedExpGolomb() != nil,
      let frameOnly = reader.fixedBits(1)
    else {
      return nil
    }
    // The recovery buffer below operates on complete progressive frames.
    // Do not infer display order for field-coded/interlaced H.264.
    guard frameOnly == 1 else { return nil }
    guard reader.fixedBits(1) != nil,
      let cropping = reader.fixedBits(1)
    else {
      return nil
    }
    if cropping == 1 {
      for _ in 0..<4 {
        guard reader.unsignedExpGolomb() != nil else { return nil }
      }
    }
    guard let vuiPresent = reader.fixedBits(1) else { return nil }
    guard vuiPresent == 1 else { return 0 }
    return parseVUI(reader: &reader)
  }

  private static func skipScalingList(
    _ size: Int,
    reader: inout H264BitReader
  ) -> Bool {
    var lastScale = 8
    var nextScale = 8
    for _ in 0..<size {
      if nextScale != 0 {
        guard let delta = reader.signedExpGolomb() else { return false }
        nextScale = (lastScale + delta + 256) % 256
      }
      if nextScale != 0 { lastScale = nextScale }
    }
    return true
  }

  private static func parseVUI(reader: inout H264BitReader) -> Int? {
    guard let aspectRatioPresent = reader.fixedBits(1) else { return nil }
    if aspectRatioPresent == 1 {
      guard let aspectRatio = reader.fixedBits(8) else { return nil }
      if aspectRatio == 255,
        (reader.fixedBits(16) == nil || reader.fixedBits(16) == nil)
      {
        return nil
      }
    }
    guard let overscanPresent = reader.fixedBits(1) else { return nil }
    if overscanPresent == 1, reader.fixedBits(1) == nil { return nil }
    guard let videoSignalPresent = reader.fixedBits(1) else { return nil }
    if videoSignalPresent == 1 {
      guard reader.fixedBits(3) != nil,
        reader.fixedBits(1) != nil,
        let colourDescriptionPresent = reader.fixedBits(1)
      else {
        return nil
      }
      if colourDescriptionPresent == 1,
        (reader.fixedBits(8) == nil
          || reader.fixedBits(8) == nil
          || reader.fixedBits(8) == nil)
      {
        return nil
      }
    }
    guard let chromaLocationPresent = reader.fixedBits(1) else { return nil }
    if chromaLocationPresent == 1,
      (reader.unsignedExpGolomb() == nil
        || reader.unsignedExpGolomb() == nil)
    {
      return nil
    }
    guard let timingPresent = reader.fixedBits(1) else { return nil }
    if timingPresent == 1,
      (reader.fixedBits(32) == nil
        || reader.fixedBits(32) == nil
        || reader.fixedBits(1) == nil)
    {
      return nil
    }
    guard let nalHRDPresent = reader.fixedBits(1) else { return nil }
    if nalHRDPresent == 1, !skipHRD(reader: &reader) { return nil }
    guard let vclHRDPresent = reader.fixedBits(1) else { return nil }
    if vclHRDPresent == 1, !skipHRD(reader: &reader) { return nil }
    if (nalHRDPresent == 1 || vclHRDPresent == 1),
      reader.fixedBits(1) == nil
    {
      return nil
    }
    guard reader.fixedBits(1) != nil,
      let restrictionPresent = reader.fixedBits(1)
    else {
      return nil
    }
    guard restrictionPresent == 1 else { return 0 }
    guard reader.fixedBits(1) != nil,
      reader.unsignedExpGolomb() != nil,
      reader.unsignedExpGolomb() != nil,
      reader.unsignedExpGolomb() != nil,
      reader.unsignedExpGolomb() != nil,
      let maximumReorderFrames = reader.unsignedExpGolomb(),
      reader.unsignedExpGolomb() != nil
    else {
      return nil
    }
    return maximumReorderFrames
  }

  private static func skipHRD(reader: inout H264BitReader) -> Bool {
    guard let countMinusOne = reader.unsignedExpGolomb(),
      reader.fixedBits(4) != nil,
      reader.fixedBits(4) != nil
    else {
      return false
    }
    for _ in 0...countMinusOne {
      guard reader.unsignedExpGolomb() != nil,
        reader.unsignedExpGolomb() != nil,
        reader.fixedBits(1) != nil
      else {
        return false
      }
    }
    return reader.fixedBits(5) != nil
      && reader.fixedBits(5) != nil
      && reader.fixedBits(5) != nil
      && reader.fixedBits(5) != nil
  }
}

private struct H264SliceClassification {
  let isBFrame: Bool
  let isReference: Bool
  let ptsNanoseconds: Int64
}

private enum H264SampleOrder {
  static func isDoNotDisplay(_ sample: CMSampleBuffer) -> Bool {
    guard
      let attachments = CMSampleBufferGetSampleAttachmentsArray(
        sample,
        createIfNecessary: false
      ) as? [[CFString: Any]],
      let dictionary = attachments.first
    else {
      return false
    }
    return (dictionary[kCMSampleAttachmentKey_DoNotDisplay] as? Bool) == true
  }

  static func classification(
    _ sample: CMSampleBuffer,
    nalLengthBytes: Int
  ) -> H264SliceClassification? {
    guard (1...4).contains(nalLengthBytes),
      let block = CMSampleBufferGetDataBuffer(sample)
    else {
      return nil
    }
    let byteCount = CMBlockBufferGetDataLength(block)
    guard byteCount > 0 else { return nil }
    var bytes = [UInt8](repeating: 0, count: byteCount)
    let copyStatus = bytes.withUnsafeMutableBytes { storage in
      CMBlockBufferCopyDataBytes(
        block,
        atOffset: 0,
        dataLength: byteCount,
        destination: storage.baseAddress!
      )
    }
    guard copyStatus == kCMBlockBufferNoErr else {
      return nil
    }

    var offset = 0
    var pictureClassification: H264SliceClassification?
    while offset + nalLengthBytes <= bytes.count {
      var nalLength = 0
      for index in 0..<nalLengthBytes {
        nalLength = (nalLength << 8) | Int(bytes[offset + index])
      }
      offset += nalLengthBytes
      guard nalLength > 0, offset + nalLength <= bytes.count else {
        return nil
      }
      let nalType = bytes[offset] & 0x1f
      if nalType == 1 || nalType == 5 {
        // Only the first two Exp-Golomb values are needed. Keep a small RBSP
        // prefix and remove H.264 emulation-prevention bytes on the way.
        var rbsp: [UInt8] = []
        rbsp.reserveCapacity(min(nalLength, 64))
        var zeroCount = 0
        for byte in bytes[(offset + 1)..<(offset + nalLength)] {
          if zeroCount >= 2, byte == 3 {
            zeroCount = 0
            continue
          }
          rbsp.append(byte)
          zeroCount = byte == 0 ? zeroCount + 1 : 0
          if rbsp.count >= 64 { break }
        }
        var reader = H264BitReader(bytes: rbsp)
        guard reader.unsignedExpGolomb() != nil,
          let sliceType = reader.unsignedExpGolomb()
        else {
          return nil
        }
        let classification = H264SliceClassification(
          isBFrame: sliceType % 5 == 1,
          isReference: (bytes[offset] >> 5) & 0x03 != 0,
          ptsNanoseconds: Int64(
            (
              CMSampleBufferGetPresentationTimeStamp(sample).seconds
                * 1_000_000_000
            ).rounded()
          )
        )
        if let pictureClassification,
          pictureClassification.isBFrame != classification.isBFrame
            || pictureClassification.isReference
              != classification.isReference
        {
          return nil
        }
        pictureClassification = classification
      }
      offset += nalLength
    }
    return pictureClassification
  }
}

private struct MalformedH264FrameReorderBuffer {
  private var heldReference: DecodedFrame?
  private var bFrames: [DecodedFrame] = []
  private var timelinePTS: [Int64] = []

  mutating func accept(
    _ frame: DecodedFrame,
    isBFrame: Bool,
    emit: (DecodedFrame) -> Bool
  ) -> Bool {
    timelinePTS.append(frame.ptsNanoseconds)
    if isBFrame {
      bFrames.append(frame)
      return true
    }
    let pendingBFrames = bFrames
    bFrames.removeAll(keepingCapacity: true)
    for bFrame in pendingBFrames {
      if !emitWithNextPTS(bFrame, emit: emit) { return false }
    }
    if let heldReference,
      !emitWithNextPTS(heldReference, emit: emit)
    {
      return false
    }
    heldReference = frame
    return true
  }

  mutating func finish(emit: (DecodedFrame) -> Bool) -> Bool {
    let pendingBFrames = bFrames
    bFrames.removeAll(keepingCapacity: true)
    for bFrame in pendingBFrames {
      if !emitWithNextPTS(bFrame, emit: emit) { return false }
    }
    if let heldReference,
      !emitWithNextPTS(heldReference, emit: emit)
    {
      return false
    }
    heldReference = nil
    return timelinePTS.isEmpty
  }

  private mutating func emitWithNextPTS(
    _ frame: DecodedFrame,
    emit: (DecodedFrame) -> Bool
  ) -> Bool {
    guard !timelinePTS.isEmpty else { return false }
    let pts = timelinePTS.removeFirst()
    return emit(
      DecodedFrame(pixelBuffer: frame.pixelBuffer, ptsNanoseconds: pts)
    )
  }
}

private enum NativeDecoderBackend: String {
  case avfoundationAsync, avfoundationLegacy, ffmpegSoftware

  static func resolve(_ value: String?) throws -> Self {
    guard let value else { return .avfoundationAsync }
    guard let backend = Self(rawValue: value) else {
      throw NativePreviewError.invalidConfiguration("unknown decoderBackend")
    }
    return backend
  }
}

/// Only the acquisition API differs. Both AVFoundation paths use identical
/// output settings, timestamp validation, backpressure and H.264 recovery.
private final class NativeSampleSource: @unchecked Sendable {
  typealias Sample = CMReadySampleBuffer<CMSampleBuffer.DynamicContent>
  private let reader: AVAssetReader
  private let output: AVAssetReaderTrackOutput
  private let provider: AVAssetReaderOutput.Provider<Sample>?

  init(reader: AVAssetReader, output: AVAssetReaderTrackOutput,
       backend: NativeDecoderBackend) {
    self.reader = reader
    self.output = output
    if backend == .avfoundationLegacy {
      provider = nil
      reader.add(output)
    } else {
      provider = reader.outputProvider(for: output)
    }
  }

  func start() throws {
    if provider != nil { try reader.start() }
    else if !reader.startReading() {
      throw reader.error ?? NativePreviewError.reader("legacy reader start failed")
    }
  }

  func next() async throws -> Sample? {
    if let provider { return try await provider.next() }
    return try autoreleasepool {
      guard let buffer = output.copyNextSampleBuffer() else {
        if reader.status == .failed {
          throw reader.error ?? NativePreviewError.reader("legacy reader failed")
        }
        return nil
      }
      return Sample(unsafeBuffer: buffer)
    }
  }
}

private final class ContinuousVideoDecoder: @unchecked Sendable {
  private typealias DynamicSample =
    CMReadySampleBuffer<CMSampleBuffer.DynamicContent>
  private typealias SampleProvider = NativeSampleSource

  private let asset: AVURLAsset
  // AVAssetResourceLoader.delegate is weak. This owner must stay alive until
  // both decoded and compressed AVAssetReaders have stopped.
  private let remoteResourceLoader: MiohHTTPRangeAsset?
  private let track: AVAssetTrack
  private let assetDuration: CMTime
  private let ring: PixelBufferRing
  private let backend: NativeDecoderBackend
  private let diagnostics: NativePipelineDiagnostics?
  private let input: URL
  private let ffmpeg: URL?
  private let expectedFFmpegSize: (Int, Int)
  // The track's display size before rotation. An anamorphic track (pixel
  // aspect ratio other than 1:1, e.g. 720x478 stored at 8:9) decodes at its
  // storage size unless AVAssetReader is asked to scale; the description and
  // every output pool use the display size, so passthrough frames would then
  // disagree with restored ones (crossfade input dimensions do not match).
  private let decodedSize: (Int, Int)
  private var ffmpegReader: NativeFFmpegReader?
  private let startTime: CMTime
  private let endTime: CMTime?
  // Some malformed H.264 files contain B-slices while declaring PTS == DTS.
  // AVFoundation then reports requiresFrameReordering=false and returns the
  // decoded pixels in coding order. A second compressed reader supplies only
  // the slice type so those same zero-copy pixel buffers can be emitted in
  // display order.
  private let malformedH264NALLength: Int?
  /// End of an empty edit at the start of the track (0 if none). For such a
  /// file (an ffmpeg 8.1 cut had an 11 ms one) AVAssetReader fills
  /// the gap with one extra decoded image that has no compressed sample, so
  /// pairing decoded images with sidecar samples by count ran one frame off
  /// and every later B picture was reordered with the wrong slice type.
  private let leadingEmptyEditNanoseconds: Int64
  private var reader: AVAssetReader?
  private var orderingReader: AVAssetReader?
  private var task: Task<Void, Never>?

  var repairsMalformedH264DisplayOrder: Bool {
    malformedH264NALLength != nil
  }

  init(
    input: URL,
    expectedRemoteByteCount: Int64? = nil,
    expectedRemoteSHA256: String? = nil,
    startNanoseconds: Int64,
    endNanoseconds: Int64? = nil,
    backend: NativeDecoderBackend = .avfoundationAsync,
    ffmpeg: URL? = nil,
    diagnostics: NativePipelineDiagnostics? = nil,
    ring: PixelBufferRing
  ) async throws {
    self.backend = backend
    self.diagnostics = diagnostics
    self.input = input
    self.ffmpeg = ffmpeg
    if backend == .ffmpegSoftware, !input.isFileURL {
      throw NativePreviewError.invalidConfiguration(
        "FFmpeg diagnostic decoder supports local files only")
    }
    if input.isFileURL {
      remoteResourceLoader = nil
      asset = AVURLAsset(url: input)
    } else {
      guard let expectedRemoteByteCount, let expectedRemoteSHA256 else {
        throw NativePreviewError.invalidConfiguration(
          "HTTP cluster input is missing its byte-count/SHA-256 contract"
        )
      }
      let loader = try MiohHTTPRangeAsset(
        remoteURL: input,
        expectedByteCount: expectedRemoteByteCount,
        expectedSHA256: expectedRemoteSHA256
      )
      remoteResourceLoader = loader
      asset = loader.asset
    }
    let tracks = try await asset.loadTracks(withMediaType: .video)
    guard let track = tracks.first else {
      throw NativePreviewError.missingVideoTrack
    }
    self.track = track
    let transform = try await track.load(.preferredTransform)
    let untransformed = try await track.load(.naturalSize)
    decodedSize = (max(1, Int(abs(untransformed.width).rounded())),
                   max(1, Int(abs(untransformed.height).rounded())))
    let natural = untransformed.applying(transform)
    expectedFFmpegSize = (max(1, Int(abs(natural.width).rounded())),
                          max(1, Int(abs(natural.height).rounded())))
    assetDuration = try await asset.load(.duration)
    self.ring = ring
    var leadingEmptyEdit = CMTime.zero
    for segment in try await track.load(.segments) {
      guard segment.isEmpty else { break }
      leadingEmptyEdit = segment.timeMapping.target.end
    }
    leadingEmptyEditNanoseconds = leadingEmptyEdit.isNumeric
      ? Int64((leadingEmptyEdit.seconds * 1_000_000_000).rounded()) : 0
    let requiresFrameReordering = try await track.load(
      .requiresFrameReordering
    )
    let formats = try await track.load(.formatDescriptions)
    if backend != .ffmpegSoftware, !requiresFrameReordering,
      let format = formats.first,
      CMFormatDescriptionGetMediaSubType(format) == kCMVideoCodecType_H264
    {
      var parameterSet: UnsafePointer<UInt8>?
      var parameterSetSize = 0
      var nalLength: Int32 = 0
      let status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        format,
        parameterSetIndex: 0,
        parameterSetPointerOut: &parameterSet,
        parameterSetSizeOut: &parameterSetSize,
        parameterSetCountOut: nil,
        nalUnitHeaderLengthOut: &nalLength
      )
      let maximumReorderFrames = parameterSet.flatMap {
        H264SequenceParameters.maximumReorderFrames(
          bytes: $0,
          count: parameterSetSize
        )
      }
      if let maximumReorderFrames, maximumReorderFrames > 1 {
        throw NativePreviewError.reader(
          "H.264 display recovery supports one reorder frame"
        )
      }
      // Enable recovery only for the contradictory stream description that
      // causes this bug: the H.264 SPS requires display reordering while
      // AVFoundation claims the track does not. Low-delay B streams advertise
      // zero reorder frames and therefore stay on the untouched fast path.
      malformedH264NALLength = status == noErr
        && (1...4).contains(Int(nalLength))
        && maximumReorderFrames == 1
        ? Int(nalLength)
        : nil
    } else {
      malformedH264NALLength = nil
    }
    startTime = CMTime(
      value: max(0, startNanoseconds),
      timescale: 1_000_000_000
    )
    if let endNanoseconds {
      guard endNanoseconds > max(0, startNanoseconds) else {
        throw NativePreviewError.invalidConfiguration(
          "decodeEndNanoseconds must be greater than startNanoseconds"
        )
      }
      endTime = CMTime(
        value: endNanoseconds,
        timescale: 1_000_000_000
      )
    } else {
      endTime = nil
    }
    diagnostics?.report(event: "stream_info", extra: [
      "codec_subtype": formats.first.map { CMFormatDescriptionGetMediaSubType($0) } ?? 0,
      "requires_frame_reordering": requiresFrameReordering,
      "leading_empty_edit_ns": leadingEmptyEditNanoseconds,
      "decode_start_ns": max(0, startNanoseconds),
      "decode_end_ns": endNanoseconds.map { $0 as Any } ?? NSNull(),
    ])
  }

  func description() async throws -> VideoDescription {
    let transform = try await track.load(.preferredTransform)
    let natural = try await track.load(.naturalSize).applying(transform)
    let frameRate = try await track.load(.nominalFrameRate)
    let estimatedDataRate = try await track.load(.estimatedDataRate)
    // nominalFrameRate includes long holds/gaps. Use the verified normal
    // cadence for FPS validation and encoder timing; source PTS still pass
    // through unchanged. minFrameDuration alone is not a cadence estimate.
    let fps = max(1.0, Double(frameRate))
    let rate = (try? await SourceFrameRate.probe(
      asset: asset, track: track, averageFPS: fps
    )) ?? SourceFrameRate.rational(fps)
    let description = VideoDescription(
      width: max(1, Int(abs(natural.width).rounded())),
      height: max(1, Int(abs(natural.height).rounded())),
      fpsNumerator: rate.numerator,
      fpsDenominator: rate.denominator,
      averageFPS: fps,
      durationSeconds: assetDuration.seconds,
      estimatedDataRate: Double(estimatedDataRate)
    )
    return description
  }

  func start() throws {
    if backend == .ffmpegSoftware {
      guard let ffmpeg else {
        throw NativePreviewError.invalidConfiguration("FFmpeg decoder requires ffmpeg")
      }
      let source = NativeFFmpegReader(
        executable: ffmpeg, input: input, start: startTime, end: endTime,
        expectedSize: expectedFFmpegSize,
        ring: ring, diagnostics: diagnostics)
      ffmpegReader = source
      try source.start()
      return
    }
    let reader: AVAssetReader
    do {
      reader = try AVAssetReader(asset: asset)
    } catch {
      throw NativeDecodeDiagnostics.failure(error, stage: "reader.create")
    }
    var decodeRange: CMTimeRange?
    if startTime > .zero || endTime != nil {
      let rangeEnd = endTime ?? assetDuration
      let duration = rangeEnd - startTime
      guard duration > .zero else {
        throw NativePreviewError.reader("requested decode range is empty")
      }
      let range = CMTimeRange(
        start: startTime,
        duration: duration
      )
      reader.timeRange = range
      decodeRange = range
    }
    let decodeEndNanoseconds = Int64(
      (((decodeRange?.end ?? assetDuration).seconds) * 1_000_000_000)
        .rounded()
    )
    let settings: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String:
        Int(kCVPixelFormatType_32BGRA),
      kCVPixelBufferMetalCompatibilityKey as String: true,
      kCVPixelBufferIOSurfacePropertiesKey as String: [:],
      kCVPixelBufferWidthKey as String: decodedSize.0,
      kCVPixelBufferHeightKey as String: decodedSize.1,
    ]
    let output = AVAssetReaderTrackOutput(
      track: track,
      outputSettings: settings
    )
    // Provider.next() vends a Sendable ready sample whose decoded IOSurface
    // stays in Swift/CoreVideo without the deprecated copy-next bridge.
    let decodedProvider = NativeSampleSource(reader: reader, output: output, backend: backend)

    var compressedReader: AVAssetReader?
    var compressedProvider: SampleProvider?
    if malformedH264NALLength != nil {
      do {
        let sidecarReader = try AVAssetReader(asset: asset)
        compressedReader = sidecarReader
        if let decodeRange {
          sidecarReader.timeRange = decodeRange
        }
        let sidecarOutput = AVAssetReaderTrackOutput(
          track: track,
          outputSettings: nil
        )
        let provider = NativeSampleSource(
          reader: sidecarReader, output: sidecarOutput, backend: backend)
        try provider.start()
        compressedProvider = provider
        orderingReader = sidecarReader
      } catch {
        let diagnostic = NativeDecodeDiagnostics.failure(
          error, stage: "sidecar.start", readerStatus: reader.status.rawValue,
          readerError: reader.error, sidecarStatus: compressedReader?.status.rawValue,
          sidecarError: compressedReader?.error
        )
        compressedReader?.cancelReading()
        throw diagnostic
      }
    }
    do {
      try decodedProvider.start()
    } catch {
      let diagnostic = NativeDecodeDiagnostics.failure(
        error, stage: "reader.start", readerStatus: reader.status.rawValue,
        readerError: reader.error, sidecarStatus: compressedReader?.status.rawValue,
        sidecarError: compressedReader?.error
      )
      compressedReader?.cancelReading()
      throw diagnostic
    }
    self.reader = reader
    let nalLength = malformedH264NALLength
    let syntheticHeadEnd = leadingEmptyEditNanoseconds
    let decodedSize = decodedSize
    task = Task.detached(priority: .userInitiated) { [ring, diagnostics, backend] in
      var reorderBuffer = MalformedH264FrameReorderBuffer()
      var failure: Error?
      var failureStage = "decoded.validation"
      var decodedFrames = 0
      var lastDecodedPTS: Int64?
      var decodedReachedEnd = false
      var droppedSyntheticTail = false
      var pairedSampleCount = 0
      var previousDecodedPTS: Int64?
      var previousCompressedPTS: Int64?

      func nextVisibleClassification() async throws
        -> H264SliceClassification?
      {
        guard let compressedProvider, let nalLength else {
          throw NativePreviewError.reader(
            "H.264 display-order sidecar is unavailable"
          )
        }
        do {
          while let readySample = try await compressedProvider.next() {
            let classification = try readySample.withUnsafeSampleBuffer {
              sample -> H264SliceClassification? in
              let sampleCount = CMSampleBufferGetNumSamples(sample)
              if sampleCount == 0 || H264SampleOrder.isDoNotDisplay(sample) {
                return nil
              }
              guard sampleCount == 1 else {
                throw NativePreviewError.reader(
                  "compressed H.264 sample count is not one"
                )
              }
              guard let classification = H264SampleOrder.classification(
                sample,
                nalLengthBytes: nalLength
              ) else {
                throw NativePreviewError.reader(
                  "cannot parse H.264 slice type for display ordering"
                )
              }
              return classification
            }
            if let classification { return classification }
          }
          return nil
        } catch {
          failureStage = "sidecar.next"
          throw error
        }
      }

      while !Task.isCancelled {
        let readySample: DynamicSample?
        do {
          let token = diagnostics?.begin("decode")
          defer { diagnostics?.end(token, stage: "decode") }
          readySample = try await decodedProvider.next()
        } catch {
          failureStage = "decoded.next"
          failure = error
          break
        }
        guard let readySample else {
          decodedReachedEnd = true
          break
        }
        let sampleCount = readySample.withUnsafeSampleBuffer {
          CMSampleBufferGetNumSamples($0)
        }
        if nalLength != nil, sampleCount != 1 {
          failure = NativePreviewError.reader(
            "decoded H.264 sample count is not one"
          )
          break
        }
        guard let pixelSample = CMReadySampleBuffer<CVReadOnlyPixelBuffer>(
          readySample
        ) else {
          if nalLength != nil {
            failure = NativePreviewError.reader(
              "decoded H.264 sample has no image buffer"
            )
            break
          }
          continue
        }
        let pts = pixelSample.presentationTimeStamp
        let ptsNanoseconds = Int64(
          (pts.seconds * 1_000_000_000).rounded()
        )
        let frame = pixelSample.content.withUnsafeBuffer {
          DecodedFrame(
            pixelBuffer: $0,
            ptsNanoseconds: ptsNanoseconds
          )
        }
        guard CVPixelBufferGetWidth(frame.pixelBuffer) == decodedSize.0,
          CVPixelBufferGetHeight(frame.pixelBuffer) == decodedSize.1
        else {
          failure = NativePreviewError.reader(
            "decoded frame size \(CVPixelBufferGetWidth(frame.pixelBuffer))x"
              + "\(CVPixelBufferGetHeight(frame.pixelBuffer)) disagrees with the "
              + "video track's display size \(decodedSize.0)x\(decodedSize.1)"
          )
          break
        }
        decodedFrames += 1
        lastDecodedPTS = ptsNanoseconds
        diagnostics?.frames("decoded", count: 1, pts: ptsNanoseconds)
        // Drop the image AVAssetReader synthesizes for a leading empty edit;
        // it has no compressed sample to pair with.
        if nalLength != nil, syntheticHeadEnd > 0,
          frame.ptsNanoseconds < syntheticHeadEnd - 1_000_000
        {
          continue
        }
        if nalLength != nil {
          do {
            guard let classification = try await nextVisibleClassification()
            else {
              // AVAssetReader can synthesize one final decoded image beyond
              // the compressed sample count to fill an edit-list duration.
              // It has no slice to classify and must not enter the output.
              // Tolerate exactly that one tail image only after proving that
              // both readers are at EOF. This cannot hide an earlier count
              // mismatch or drop a run of valid decoded frames.
              let atDeclaredTail = decodeEndNanoseconds
                - frame.ptsNanoseconds <= 250_000_000
              failureStage = "decoded.tail_next"
              let noAdditionalDecodedFrame = try await decodedProvider.next()
                == nil
              failureStage = "decoded.validation"
              if atDeclaredTail,
                compressedReader?.status == .completed,
                noAdditionalDecodedFrame,
                reader.status == .completed
              {
                decodedReachedEnd = true
                droppedSyntheticTail = true
                break
              }
              throw NativePreviewError.reader(
                "H.264 display-order sidecar ended before decoded video"
              )
            }
            if classification.isBFrame && classification.isReference {
              throw NativePreviewError.reader(
                "H.264 reference-B display recovery is unsupported"
              )
            }
            // The first step is not compared: when an edit list starts a few
            // milliseconds into the media, AVAssetReader clamps the first
            // image to time zero and that step is short by design.
            if pairedSampleCount >= 2,
              let previousDecodedPTS, let previousCompressedPTS
            {
              let decodedDelta = frame.ptsNanoseconds
                - previousDecodedPTS
              let compressedDelta = classification.ptsNanoseconds
                - previousCompressedPTS
              if abs(decodedDelta - compressedDelta) > 1_000_000 {
                throw NativePreviewError.reader(
                  "H.264 display-order readers lost sample synchronization"
                )
              }
            }
            previousDecodedPTS = frame.ptsNanoseconds
            previousCompressedPTS = classification.ptsNanoseconds
            pairedSampleCount += 1
            if !reorderBuffer.accept(
              frame,
              isBFrame: classification.isBFrame,
              emit: { ring.push($0) }
            ) {
              break
            }
          } catch {
            failure = error
            break
          }
        } else if !ring.push(frame) {
          break
        }
      }
      if failure == nil, nalLength != nil, !Task.isCancelled,
        decodedReachedEnd, !droppedSyntheticTail
      {
        do {
          if try await nextVisibleClassification() != nil {
            failure = NativePreviewError.reader(
              "H.264 display-order sidecar has an extra visible sample"
            )
          } else if compressedReader?.status != .completed {
            failure = NativePreviewError.reader(
              "H.264 display-order sidecar did not reach EOF"
            )
          }
        } catch {
          failure = error
        }
      }
      if failure == nil, nalLength != nil, !Task.isCancelled,
        !reorderBuffer.finish(emit: { ring.push($0) })
      {
        failure = NativePreviewError.reader(
          "H.264 display-order buffer could not be flushed"
        )
      }
      if failure == nil, compressedReader?.status == .failed {
        failureStage = "sidecar.status"
        failure = compressedReader?.error
          ?? NativePreviewError.reader("H.264 display-order sidecar failed")
      }
      if failure == nil, reader.status == .failed {
        failureStage = "reader.status"
        failure = reader.error ?? NativePreviewError.reader("decode failed")
      }
      if let failure {
        diagnostics?.report(event: "decode_failure", extra: [
          "decoder_backend": backend.rawValue,
          "reader_status": reader.status.rawValue,
          "stage": failureStage,
        ])
        ring.complete(
          NativeDecodeDiagnostics.failure(
            failure, stage: failureStage, decodedFrames: decodedFrames,
            lastPTS: lastDecodedPTS, readerStatus: reader.status.rawValue,
            readerError: reader.error, sidecarStatus: compressedReader?.status.rawValue,
            sidecarError: compressedReader?.error
          )
        )
      } else {
        ring.complete()
      }
    }
  }

  func stop() async {
    await ffmpegReader?.stop()
    ffmpegReader = nil
    task?.cancel()
    reader?.cancelReading()
    orderingReader?.cancelReading()
    remoteResourceLoader?.cancel()
    ring.stop()
    await task?.value
    task = nil
    reader = nil
    orderingReader = nil
  }
}

/// FFmpeg's showinfo side channel supplies each frame's *integer* PTS and
/// time base. Never infer timestamps from nominal FPS (VFR and seeks must not
/// drift), and never forward stderr, which can contain filenames/metadata.
private final class NativeFFmpegReader: @unchecked Sendable {
  struct Stamp {
    let index: Int
    let pts: Int64
    let width: Int
    let height: Int
  }
  private let process = Process()
  private let pixels = Pipe()
  private let messages = Pipe()
  private let condition = NSCondition()
  private let ring: PixelBufferRing
  private let diagnostics: NativePipelineDiagnostics?
  private let expectedSize: (Int, Int)
  private var stamps: [Stamp] = []
  private var messageEnded = false
  private var cancelled = false
  private var metadataFailed = false
  private var task: Task<Void, Never>?
  private let stderrDone = DispatchGroup()

  init(executable: URL, input: URL, start: CMTime, end: CMTime?,
       expectedSize: (Int, Int),
       ring: PixelBufferRing, diagnostics: NativePipelineDiagnostics?) {
    self.ring = ring
    self.diagnostics = diagnostics
    self.expectedSize = expectedSize
    process.executableURL = executable
    // Passthrough prevents FFmpeg from duplicating/dropping VFR frames.
    // Keep the file's presentation timeline, including a nonzero track start.
    // Seek to the preceding keyframe, then trim using absolute decoded PTS.
    // FFmpeg's accurate input seek can add the stream offset to its discard
    // boundary even with seek_timestamp. start_at_zero would shift the video
    // relative to the original audio, so neither is used here.
    var arguments = ["-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
      "-xerror", "-err_detect", "explode", "-hwaccel", "none", "-threads", "2",
      "-copyts", "-seek_timestamp", "1"]
    if start > .zero {
      arguments += ["-noaccurate_seek", "-ss", String(format: "%.9f", start.seconds)]
    }
    arguments += ["-i", input.path, "-map", "0:v:0", "-an", "-sn", "-dn"]
    // Match the track's display size (including rotation and pixel aspect
    // ratio) before passing frames to the existing restoration/encoder path.
    var filters = "scale=\(expectedSize.0):\(expectedSize.1),setsar=1,format=bgra,trim=start=\(String(format: "%.9f", start.seconds))"
    if let end { filters += ",trim=end=\(String(format: "%.9f", end.seconds))" }
    filters += ",showinfo=checksum=0"
    arguments += ["-vf", filters, "-fps_mode", "passthrough", "-c:v", "rawvideo",
      "-threads:v", "1", "-pix_fmt", "bgra", "-f", "rawvideo", "pipe:1"]
    process.arguments = arguments
    process.standardInput = FileHandle.nullDevice
    process.standardOutput = pixels
    process.standardError = messages
  }

  private static func captures(_ pattern: String, _ line: String) -> [String]? {
    guard let regex = try? NSRegularExpression(pattern: pattern),
      let match = regex.firstMatch(in: line, range: NSRange(line.startIndex..., in: line))
    else { return nil }
    return (1..<match.numberOfRanges).compactMap {
      Range(match.range(at: $0), in: line).map { String(line[$0]) }
    }
  }

  static func parseStamp(_ line: String, timeBase: (Int32, Int32)) -> Stamp? {
    guard line.hasPrefix("[Parsed_showinfo_"), line.contains("fmt:bgra"),
      let numbers = captures(#"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:"#, line),
      let dimensions = captures(#"\bs:(\d+)x(\d+)\b"#, line),
      let index = Int(numbers[0]), let value = Int64(numbers[1]),
      let width = Int(dimensions[0]), let height = Int(dimensions[1]),
      (1...16384).contains(width), (1...16384).contains(height),
      timeBase.0 > 0, timeBase.1 > 0
    else { return nil }
    let multiplied = value.multipliedReportingOverflow(by: Int64(timeBase.0))
    guard !multiplied.overflow else { return nil }
    let pts = CMTimeConvertScale(CMTime(value: multiplied.partialValue, timescale: timeBase.1),
      timescale: 1_000_000_000, method: .roundHalfAwayFromZero)
    guard pts.isNumeric else { return nil }
    return Stamp(index: index, pts: pts.value, width: width, height: height)
  }

  private func readMessages() {
    defer {
      condition.lock()
      messageEnded = true
      condition.broadcast()
      condition.unlock()
    }
    var pending = Data()
    var droppingLongLine = false
    var timeBase: (Int32, Int32)?
    var bytes = [UInt8](repeating: 0, count: 4096)
    while true {
      // FileHandle.read(upToCount:) may wait to fill the requested amount.
      // That deadlocks this side channel when FFmpeg is waiting for us to
      // drain the corresponding raw frame. POSIX read returns available bytes.
      let amount = bytes.withUnsafeMutableBytes {
        Darwin.read(messages.fileHandleForReading.fileDescriptor, $0.baseAddress!, $0.count)
      }
      if amount < 0 && errno == EINTR { continue }
      if amount <= 0 {
        if amount < 0 {
          condition.lock(); metadataFailed = true; condition.broadcast(); condition.unlock()
        }
        return
      }
      for byte in bytes.prefix(amount) {
        if byte != 10 {
          if !droppingLongLine { pending.append(byte) }
          if pending.count > 65_536 { pending.removeAll(keepingCapacity: true); droppingLongLine = true }
          continue
        }
        let line = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        if droppingLongLine { droppingLongLine = false; continue }
        guard line.hasPrefix("[Parsed_showinfo_") else { continue }
        if let values = Self.captures(#"config in time_base:\s*(\d+)/(\d+)"#, line),
          let numerator = Int32(values[0]), let denominator = Int32(values[1]) {
          timeBase = (numerator, denominator)
        }
        guard line.contains("pts_time:") else { continue }
        guard let timeBase, let stamp = Self.parseStamp(line, timeBase: timeBase) else {
          condition.lock(); metadataFailed = true; condition.broadcast(); condition.unlock()
          continue
        }
        condition.lock()
        while stamps.count >= 16 && !cancelled { condition.wait() }
        if cancelled { condition.unlock(); return }
        stamps.append(stamp)
        condition.broadcast()
        condition.unlock()
      }
    }
  }

  private func nextStamp() throws -> Stamp? {
    condition.lock()
    defer { condition.unlock() }
    while stamps.isEmpty && !messageEnded && !cancelled && !metadataFailed { condition.wait() }
    if cancelled { return nil }
    if metadataFailed { throw NativePreviewError.reader("FFmpeg timestamp metadata is invalid") }
    guard !stamps.isEmpty else { return nil }
    let next = stamps.removeFirst()
    condition.broadcast()
    return next
  }

  private func readPixels(_ stamp: Stamp) throws -> CVPixelBuffer {
    var buffer: CVPixelBuffer?
    let result = CVPixelBufferCreate(kCFAllocatorDefault, stamp.width, stamp.height,
      kCVPixelFormatType_32BGRA, [
        kCVPixelBufferMetalCompatibilityKey as String: true,
        kCVPixelBufferIOSurfacePropertiesKey as String: [:],
      ] as CFDictionary, &buffer)
    guard result == kCVReturnSuccess, let buffer else {
      throw NativePreviewError.reader("FFmpeg pixel allocation failed: \(result)")
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(buffer) else {
      throw NativePreviewError.reader("FFmpeg pixel buffer has no base address")
    }
    let rowBytes = stamp.width * 4
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    // Copy packed rawvideo into CoreVideo's potentially padded rows. Neither
    // buffering nor memory consumption grows with the duration of the input.
    let chunks = stride == rowBytes ? 1 : stamp.height
    let chunkBytes = stride == rowBytes ? rowBytes * stamp.height : rowBytes
    for row in 0..<chunks {
      var readCount = 0
      while readCount < chunkBytes {
        let amount = Darwin.read(pixels.fileHandleForReading.fileDescriptor,
          base.advanced(by: row * stride + readCount), chunkBytes - readCount)
        if amount < 0 && errno == EINTR { continue }
        guard amount > 0 else {
          throw NativePreviewError.reader("FFmpeg returned an incomplete decoded frame")
        }
        readCount += amount
      }
    }
    return buffer
  }

  func start() throws {
    do { try process.run() }
    catch { throw NativeDecodeDiagnostics.failure(error, stage: "ffmpeg.start") }
    // Close the parent's copies so EOF arrives even if the child fails.
    try? pixels.fileHandleForWriting.close()
    try? messages.fileHandleForWriting.close()
    diagnostics?.gauge("ffmpeg_pid", Double(process.processIdentifier))
    stderrDone.enter()
    DispatchQueue.global(qos: .utility).async { [self] in
      defer { stderrDone.leave() }
      readMessages()
    }
    task = Task.detached(priority: .userInitiated) { [self] in
      var count = 0
      var lastPTS: Int64?
      var dimensions: (Int, Int)?
      do {
        while !Task.isCancelled {
          let token = diagnostics?.begin("decode")
          let frame: DecodedFrame?
          do {
            defer { diagnostics?.end(token, stage: "decode") }
            if let stamp = try nextStamp() {
              guard stamp.index == count else {
                throw NativePreviewError.reader("FFmpeg frame/timestamp sequence mismatch")
              }
              guard (stamp.width, stamp.height) == expectedSize else {
                throw NativePreviewError.reader("FFmpeg dimensions disagree with the video track")
              }
              if let lastPTS, stamp.pts <= lastPTS {
                throw NativePreviewError.reader("FFmpeg presentation timestamps are not increasing")
              }
              if let dimensions, dimensions != (stamp.width, stamp.height) {
                throw NativePreviewError.reader("FFmpeg frame dimensions changed")
              }
              dimensions = (stamp.width, stamp.height)
              frame = try autoreleasepool {
                DecodedFrame(pixelBuffer: try readPixels(stamp), ptsNanoseconds: stamp.pts)
              }
            } else { frame = nil }
          }
          guard let frame else { break }
          count += 1
          lastPTS = frame.ptsNanoseconds
          diagnostics?.frames("decoded", count: 1, pts: frame.ptsNanoseconds)
          if !ring.push(frame) { break }
        }
        if !isCancelled {
          process.waitUntilExit()
          guard process.terminationStatus == 0 else {
            throw NativePreviewError.reader("FFmpeg software decoder exited: \(process.terminationStatus)")
          }
        }
        ring.complete()
      } catch {
        diagnostics?.report(event: "decode_failure", extra: ["stage": "ffmpeg.read"])
        let diagnostic = NativeDecodeDiagnostics.failure(error, stage: "ffmpeg.read",
          decodedFrames: count, lastPTS: lastPTS)
        cancelProcess()
        ring.complete(diagnostic)
      }
    }
  }

  private var isCancelled: Bool { condition.withLock { cancelled } }

  private func cancelProcess() {
    condition.lock(); cancelled = true; condition.broadcast(); condition.unlock()
    if process.isRunning {
      process.terminate()
      // Termination must also release a reader blocked on stdout/stderr.
      DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 2) { [process] in
        if process.isRunning { kill(process.processIdentifier, SIGKILL) }
      }
    }
  }

  func stop() async {
    task?.cancel()
    cancelProcess()
    ring.stop()
    await task?.value
    if process.isRunning { process.waitUntilExit() }
    await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
      stderrDone.notify(queue: .global(qos: .utility)) { continuation.resume() }
    }
    try? pixels.fileHandleForReading.close()
    try? messages.fileHandleForReading.close()
    task = nil
  }
}

private enum DetectionMaskProjection: Hashable {
  case yoloLetterbox
  case directResize
}

private struct Detection {
  let left: Int
  let top: Int
  let right: Int
  let bottom: Int
  let confidence: Float
  let classIndex: Int
  /// YOLO stores a 640px letterboxed binary mask. RF-DETR stores the selected
  /// query's model-space mask logits and resizes them directly to the source.
  let detectorMask: [Float]
  let maskWidth: Int
  let maskHeight: Int
  let maskProjection: DetectionMaskProjection
  let maskThreshold: Float
  /// Set when a merged detection is split per mosaic: only this part of the
  /// mask belongs to the detection.
  var maskClip: IntBox? = nil
  /// The part of a split mask that went to the other mosaic.
  var maskExclude: IntBox? = nil

  var area: Int {
    max(0, right - left + 1) * max(0, bottom - top + 1)
  }
}

private struct DetectionCandidate {
  let x: Float
  let y: Float
  let width: Float
  let height: Float
  let confidence: Float
  let classIndex: Int
  let coefficients: [Float]
}

private protocol NativeDetecting: AnyObject {
  func detect(
    _ source: CVPixelBuffer,
    confidenceThreshold: Float,
    iouThreshold: Float
  ) async throws -> [Detection]
}

/// Temporal o2 model. All calls are made by the ordered detection lane.
private final class CelfNetCoreMLDetector: NativeDetecting {
  private let model: MLModel
  private let compiledURL: URL?
  private var previousRGB: [Float]?
  private var previousLabels = [Int](repeating: 0, count: 960 * 544)
  private var previousSourceSize: [Int]?

  init(modelURL: URL) async throws {
    let url: URL
    if modelURL.pathExtension == "mlpackage" {
      url = try await MLModel.compileModel(at: modelURL)
      compiledURL = url
    } else { url = modelURL; compiledURL = nil }
    let configuration = MLModelConfiguration()
    // FP32 o2: GPU is about 4.4ms; CPU+ANE falls back to a ~29ms path.
    configuration.computeUnits = .cpuAndGPU
    model = try MLModel(contentsOf: url, configuration: configuration)
    guard model.modelDescription.inputDescriptionsByName["image"]?
      .multiArrayConstraint?.shape.map(\.intValue) == [1, 9, 544, 960],
      model.modelDescription.outputDescriptionsByName["objects"]?
      .multiArrayConstraint?.shape.map(\.intValue) == [1, 11, 136, 240]
    else { throw NativePreviewError.detector("invalid CELF-Net model contract") }
  }

  deinit {
    if let compiledURL { try? FileManager.default.removeItem(at: compiledURL) }
  }

  private func rgb(_ source: CVPixelBuffer) throws -> [Float] {
    guard CVPixelBufferGetPixelFormatType(source) == kCVPixelFormatType_32BGRA else {
      throw NativePreviewError.pixelBuffer("CELF-Net requires BGRA decoded frames")
    }
    CVPixelBufferLockBaseAddress(source, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(source) else {
      throw NativePreviewError.pixelBuffer("CELF-Net frame base address unavailable")
    }
    let sw = CVPixelBufferGetWidth(source), sh = CVPixelBufferGetHeight(source)
    let rowBytes = CVPixelBufferGetBytesPerRow(source)
    let bytes = base.assumingMemoryBound(to: UInt8.self)
    let plane = 960 * 544
    var result = [Float](repeating: 114 / 255, count: 3 * plane)
    // INTER_AREA box averaging, including exact 2x2 sampling for 1080p.
    // Round the resized RGB to uint8 before normalization, as in training.
    let scaleX = Double(sw) / 960, scaleY = Double(sh) / 540
    for y in 0..<540 {
      let y0 = Double(y) * scaleY, y1 = Double(y + 1) * scaleY
      for x in 0..<960 {
        let x0 = Double(x) * scaleX, x1 = Double(x + 1) * scaleX
        var r: Double = 0, g: Double = 0, b: Double = 0
        for sy in Int(y0)..<min(sh, Int(ceil(y1))) {
          let wy = min(y1, Double(sy + 1)) - max(y0, Double(sy))
          for sx in Int(x0)..<min(sw, Int(ceil(x1))) {
            let weight = wy * (min(x1, Double(sx + 1)) - max(x0, Double(sx)))
            let p = sy * rowBytes + 4 * sx
            b += Double(bytes[p]) * weight
            g += Double(bytes[p + 1]) * weight
            r += Double(bytes[p + 2]) * weight
          }
        }
        let area = scaleX * scaleY, p = (y + 2) * 960 + x
        result[p] = Float((r / area).rounded()) / 255
        result[plane + p] = Float((g / area).rounded()) / 255
        result[2 * plane + p] = Float((b / area).rounded()) / 255
      }
    }
    return result
  }

  func detect(
    _ source: CVPixelBuffer, confidenceThreshold: Float, iouThreshold _: Float
  ) async throws -> [Detection] {
    let sw = CVPixelBufferGetWidth(source), sh = CVPixelBufferGetHeight(source)
    if previousSourceSize != [sw, sh] {
      previousRGB = nil
      previousLabels = [Int](repeating: 0, count: 960 * 544)
    }
    let current = try rgb(source)
    let values = current + (previousRGB ?? current) + CelfNetObjectDecoder.prior(previousLabels)
    let input = try MLMultiArray(shape: [1, 9, 544, 960], dataType: .float32)
    values.withUnsafeBufferPointer { pointer in
      input.dataPointer.assumingMemoryBound(to: Float.self).update(from: pointer.baseAddress!, count: values.count)
    }
    let prediction = try await model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": input]))
    guard let array = prediction.featureValue(for: "objects")?.multiArrayValue,
      array.dataType == .float32, array.shape.map(\.intValue) == [1, 11, 136, 240]
    else { throw NativePreviewError.detector("invalid CELF-Net output") }
    let strides = array.strides.map(\.intValue)
    let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
    var output = [Float](repeating: 0, count: 11 * 136 * 240)
    for c in 0..<11 {
      for y in 0..<136 {
        for x in 0..<240 {
          output[(c * 136 + y) * 240 + x] = pointer[c * strides[1] + y * strides[2] + x * strides[3]]
        }
      }
    }
    guard output.allSatisfy(\.isFinite) else {
      throw NativePreviewError.detector("non-finite CELF-Net output")
    }
    let objects = CelfNetObjectDecoder.decode(output, confidence: confidenceThreshold)
    previousLabels = CelfNetObjectDecoder.inputLabels(objects)
    previousRGB = current; previousSourceSize = [sw, sh]
    return objects.compactMap { object in
      var mask = [Float](repeating: 0, count: 960 * 540)
      var left = 960, top = 540, right = -1, bottom = -1
      for p in object.pixels {
        let xx = (p % 240) * 4, yy = (p / 240) * 4 - 2
        for y in max(0, yy)..<min(540, yy + 4) {
          for x in xx..<(xx + 4) { mask[y * 960 + x] = 1 }
          top = min(top, y); bottom = max(bottom, y)
          left = min(left, xx); right = max(right, xx + 3)
        }
      }
      guard right >= left, bottom >= top else { return nil }
      return Detection(
        left: max(0, min(sw - 1, Int(Float(left) * Float(sw) / 960))),
        top: max(0, min(sh - 1, Int(Float(top) * Float(sh) / 540))),
        right: max(0, min(sw - 1, Int(ceil(Float(right + 1) * Float(sw) / 960)) - 1)),
        bottom: max(0, min(sh - 1, Int(ceil(Float(bottom + 1) * Float(sh) / 540)) - 1)),
        confidence: object.score, classIndex: 0, detectorMask: mask,
        maskWidth: 960, maskHeight: 540, maskProjection: .directResize, maskThreshold: 0.5
      )
    }
  }
}

private final class CoreAIDetector: NativeDetecting {
  private let function: InferenceFunction?
  private let coreMLModel: MLModel?
  private var temporaryCompiledModelURL: URL?
  private let candidateChannels: Int
  private let classCount: Int
  private let context = makeMetalBackedCIContext()
  private let detectorPool: CVPixelBufferPool
  private var normalizationScratch = [Float](
    repeating: 0,
    count: detectorSize * detectorSize * 4
  )

  init(
    modelURL: URL,
    candidateChannels: Int,
    computeUnits: String? = nil
  ) async throws {
    guard candidateChannels == 37 || candidateChannels == 38 else {
      throw NativePreviewError.invalidConfiguration(
        "detector candidate channels must be 37 or 38"
      )
    }
    self.candidateChannels = candidateChannels
    classCount = candidateChannels - 4 - 32
    let modelExtension = modelURL.pathExtension.lowercased()
    if modelExtension == "mlmodelc" || modelExtension == "mlpackage" {
      let configuration = MLModelConfiguration()
      switch (computeUnits ?? "cpuAndGPU").lowercased() {
      case "all":
        configuration.computeUnits = .all
      case "cpuonly":
        configuration.computeUnits = .cpuOnly
      case "cpuandneuralengine", "cpuandane":
        configuration.computeUnits = .cpuAndNeuralEngine
      case "cpuandgpu":
        configuration.computeUnits = .cpuAndGPU
      default:
        throw NativePreviewError.invalidConfiguration(
          "unsupported Core ML detector compute units: \(computeUnits ?? "")"
        )
      }
      let loadURL: URL
      if modelExtension == "mlpackage" {
        loadURL = try await MLModel.compileModel(at: modelURL)
        temporaryCompiledModelURL = loadURL
      } else {
        loadURL = modelURL
      }
      coreMLModel = try MLModel(
        contentsOf: loadURL,
        configuration: configuration
      )
      function = nil
    } else {
      let model = try await MiohCoreAIModelLoader.load(modelURL)
      guard let loadedFunction = try model.loadFunction(named: "main") else {
        throw NativePreviewError.detector("main function is missing")
      }
      function = loadedFunction
      coreMLModel = nil
    }
    detectorPool = try Self.makePool(width: detectorSize, height: detectorSize)
  }

  deinit {
    if let temporaryCompiledModelURL {
      try? FileManager.default.removeItem(at: temporaryCompiledModelURL)
    }
    CVPixelBufferPoolFlush(detectorPool, .excessBuffers)
  }

  private static func makePool(width: Int, height: Int) throws
    -> CVPixelBufferPool
  {
    let attributes: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String:
        Int(kCVPixelFormatType_32BGRA),
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
      kCVPixelBufferMetalCompatibilityKey as String: true,
      kCVPixelBufferIOSurfacePropertiesKey as String: [:],
    ]
    var pool: CVPixelBufferPool?
    let result = CVPixelBufferPoolCreate(
      kCFAllocatorDefault,
      nil,
      attributes as CFDictionary,
      &pool
    )
    guard result == kCVReturnSuccess, let pool else {
      throw NativePreviewError.pixelBuffer("pool creation returned \(result)")
    }
    return pool
  }

  private func letterbox(_ source: CVPixelBuffer)
    throws -> (CVPixelBuffer, Float, Float, Float)
  {
    let sourceWidth = Float(CVPixelBufferGetWidth(source))
    let sourceHeight = Float(CVPixelBufferGetHeight(source))
    let scale = min(
      Float(detectorSize) / sourceWidth,
      Float(detectorSize) / sourceHeight
    )
    let renderedWidth = sourceWidth * scale
    let renderedHeight = sourceHeight * scale
    let padX = (Float(detectorSize) - renderedWidth) * 0.5
    let padY = (Float(detectorSize) - renderedHeight) * 0.5
    var output: CVPixelBuffer?
    let result = CVPixelBufferPoolCreatePixelBuffer(
      kCFAllocatorDefault,
      detectorPool,
      &output
    )
    guard result == kCVReturnSuccess, let output else {
      throw NativePreviewError.pixelBuffer(
        "detector pool allocation returned \(result)"
      )
    }
    let background = CIImage(
      color: CIColor(red: 114 / 255, green: 114 / 255, blue: 114 / 255)
    ).cropped(to: CGRect(x: 0, y: 0, width: detectorSize, height: detectorSize))
    let input = CIImage(cvPixelBuffer: source)
      .transformed(by: CGAffineTransform(scaleX: CGFloat(scale), y: CGFloat(scale)))
      .transformed(
        by: CGAffineTransform(translationX: CGFloat(padX), y: CGFloat(padY))
      )
    context.render(input.composited(over: background), to: output)
    return (output, scale, padX, padY)
  }

  private func normalizedNCHW(_ pixelBuffer: CVPixelBuffer) throws
    -> NDArray
  {
    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
      throw NativePreviewError.pixelBuffer("detector base address unavailable")
    }
    let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
    var array = NDArray(
      shape: [1, 3, detectorSize, detectorSize],
      scalarType: .float16
    )
    let view = array.mutableView(as: Float16.self)
    try view.withUnsafeMutablePointer { destination, _, _ in
      try normalizationScratch.withUnsafeMutableBytes { scratchBytes in
        guard let scratchBase = scratchBytes.baseAddress else {
          throw NativePreviewError.detector(
            "normalization scratch buffer is unavailable"
          )
        }
        let plane = detectorSize * detectorSize
        let planeBytes = plane * MemoryLayout<Float>.stride
        var source = vImage_Buffer(
          data: base,
          height: vImagePixelCount(detectorSize),
          width: vImagePixelCount(detectorSize),
          rowBytes: rowBytes
        )
        // vImage names the byte order ARGB. BGRA input is mapped by routing
        // its four output planes as B, G, R, A.
        var blue = vImage_Buffer(
          data: scratchBase,
          height: vImagePixelCount(detectorSize),
          width: vImagePixelCount(detectorSize),
          rowBytes: detectorSize * MemoryLayout<Float>.stride
        )
        var green = vImage_Buffer(
          data: scratchBase.advanced(by: planeBytes),
          height: vImagePixelCount(detectorSize),
          width: vImagePixelCount(detectorSize),
          rowBytes: detectorSize * MemoryLayout<Float>.stride
        )
        var red = vImage_Buffer(
          data: scratchBase.advanced(by: 2 * planeBytes),
          height: vImagePixelCount(detectorSize),
          width: vImagePixelCount(detectorSize),
          rowBytes: detectorSize * MemoryLayout<Float>.stride
        )
        var alpha = vImage_Buffer(
          data: scratchBase.advanced(by: 3 * planeBytes),
          height: vImagePixelCount(detectorSize),
          width: vImagePixelCount(detectorSize),
          rowBytes: detectorSize * MemoryLayout<Float>.stride
        )
        var maximum: [Float] = [1, 1, 1, 1]
        var minimum: [Float] = [0, 0, 0, 0]
        let conversion = vImageConvert_ARGB8888toPlanarF(
          &source,
          &blue,
          &green,
          &red,
          &alpha,
          &maximum,
          &minimum,
          vImage_Flags(kvImageNoFlags)
        )
        guard conversion == kvImageNoError else {
          throw NativePreviewError.detector(
            "BGRA normalization returned \(conversion)"
          )
        }
        for channel in 0..<3 {
          var sourcePlane = [red, green, blue][channel]
          var destinationPlane = vImage_Buffer(
            data: destination.advanced(by: channel * plane),
            height: vImagePixelCount(detectorSize),
            width: vImagePixelCount(detectorSize),
            rowBytes: detectorSize * MemoryLayout<Float16>.stride
          )
          let halfConversion = vImageConvert_PlanarFtoPlanar16F(
            &sourcePlane,
            &destinationPlane,
            vImage_Flags(kvImageNoFlags)
          )
          guard halfConversion == kvImageNoError else {
            throw NativePreviewError.detector(
              "Float16 normalization returned \(halfConversion)"
            )
          }
        }
      }
    }
    return array
  }

  func detect(
    _ source: CVPixelBuffer,
    confidenceThreshold: Float,
    iouThreshold: Float
  ) async throws -> [Detection] {
    let (letterboxed, scale, padX, padY) = try letterbox(source)
    let candidates: [Float]
    let prototypes: [Float]
    if let coreMLModel {
      let input = try MLDictionaryFeatureProvider(dictionary: [
        "image": MLFeatureValue(pixelBuffer: letterboxed)
      ])
      let prediction = try await coreMLModel.prediction(from: input)
      let arrays = prediction.featureNames.compactMap {
        prediction.featureValue(for: $0)?.multiArrayValue
      }
      guard let candidateArray = arrays.first(where: {
        Self.shape($0) == [1, candidateChannels, candidateCount]
      }), let prototypeArray = arrays.first(where: {
        Self.shape($0) == [1, 32, prototypeSize, prototypeSize]
      }) else {
        throw NativePreviewError.detector(
          "Core ML detector output shape is unexpected"
        )
      }
      candidates = try readFloat32(
        candidateArray,
        expectedShape: [1, candidateChannels, candidateCount]
      )
      prototypes = try readFloat32(
        prototypeArray,
        expectedShape: [1, 32, prototypeSize, prototypeSize]
      )
    } else {
      guard let function else {
        throw NativePreviewError.detector("detector backend is unavailable")
      }
      let input = try normalizedNCHW(letterboxed)
      var outputs = try await function.run(inputs: ["image": input])
      guard let candidateArray = outputs.remove("candidates")?.ndArray,
        let prototypeArray = outputs.remove("prototypes")?.ndArray
      else {
        throw NativePreviewError.detector("raw output is missing")
      }
      candidates = try readFloat16(
        candidateArray,
        expectedShape: [1, candidateChannels, candidateCount]
      )
      prototypes = try readFloat16(
        prototypeArray,
        expectedShape: [1, 32, prototypeSize, prototypeSize]
      )
    }
    var decoded: [DetectionCandidate] = []
    decoded.reserveCapacity(64)
    for index in 0..<candidateCount {
      var bestClass = 0
      var bestConfidence = -Float.infinity
      for classIndex in 0..<classCount {
        let value = candidates[(4 + classIndex) * candidateCount + index]
        if value > bestConfidence {
          bestConfidence = value
          bestClass = classIndex
        }
      }
      guard bestConfidence >= confidenceThreshold else { continue }
      var coefficients: [Float] = []
      coefficients.reserveCapacity(32)
      for channel in 0..<32 {
        coefficients.append(
          candidates[(4 + classCount + channel) * candidateCount + index]
        )
      }
      decoded.append(
        DetectionCandidate(
          x: candidates[index],
          y: candidates[candidateCount + index],
          width: candidates[2 * candidateCount + index],
          height: candidates[3 * candidateCount + index],
          confidence: bestConfidence,
          classIndex: bestClass,
          coefficients: coefficients
        )
      )
    }
    let retained = nonMaximumSuppression(decoded, threshold: iouThreshold)
    let sourceWidth = Float(CVPixelBufferGetWidth(source))
    let sourceHeight = Float(CVPixelBufferGetHeight(source))
    let sourceWidthInt = Int(sourceWidth)
    let sourceHeightInt = Int(sourceHeight)
    return retained.compactMap { chosen in
      let detectorLeft = chosen.x - chosen.width * 0.5
      let detectorTop = chosen.y - chosen.height * 0.5
      let detectorRight = chosen.x + chosen.width * 0.5
      let detectorBottom = chosen.y + chosen.height * 0.5
      // Python's int(torch.clip(...)) truncates toward zero.
      let left = Int(max(0, min(sourceWidth, (detectorLeft - padX) / scale)))
      let top = Int(max(0, min(sourceHeight, (detectorTop - padY) / scale)))
      let right = Int(max(0, min(sourceWidth, (detectorRight - padX) / scale)))
      let bottom = Int(max(0, min(sourceHeight, (detectorBottom - padY) / scale)))
      guard right > left, bottom > top else { return nil }
      return Detection(
        left: min(sourceWidthInt - 1, left),
        top: min(sourceHeightInt - 1, top),
        right: min(sourceWidthInt - 1, right),
        bottom: min(sourceHeightInt - 1, bottom),
        confidence: chosen.confidence,
        classIndex: chosen.classIndex,
        detectorMask: Self.makeDetectorMask(
          coefficients: chosen.coefficients,
          prototypes: prototypes,
          box: (
            detectorLeft,
            detectorTop,
            detectorRight,
            detectorBottom
          )
        ),
        maskWidth: detectorSize,
        maskHeight: detectorSize,
        maskProjection: .yoloLetterbox,
        maskThreshold: 0.5
      )
    }
  }

  private static func shape(_ array: MLMultiArray) -> [Int] {
    array.shape.map(\.intValue)
  }

  private func readFloat32(
    _ array: MLMultiArray,
    expectedShape: [Int]
  ) throws -> [Float] {
    let actualShape = Self.shape(array)
    guard actualShape == expectedShape else {
      throw NativePreviewError.detector(
        "unexpected Core ML output shape \(actualShape), expected \(expectedShape)"
      )
    }
    guard array.dataType == .float32 else {
      throw NativePreviewError.detector(
        "unexpected Core ML output type \(array.dataType.rawValue)"
      )
    }
    let expectedStrides = expectedShape.indices.map { index in
      expectedShape[(index + 1)...].reduce(1, *)
    }
    let actualStrides = array.strides.map(\.intValue)
    guard actualStrides == expectedStrides else {
      throw NativePreviewError.detector(
        "Core ML detector output is not contiguous"
      )
    }
    let count = expectedShape.reduce(1, *)
    let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: pointer, count: count))
  }

  private func readFloat16(_ array: NDArray, expectedShape: [Int]) throws
    -> [Float]
  {
    let view = array.view(as: Float16.self)
    guard view.isContiguous else {
      throw NativePreviewError.detector("output is not contiguous")
    }
    return try view.withUnsafePointer { pointer, shape, _ in
      let matchesShape = shape.count == expectedShape.count
        && (0..<shape.count).allSatisfy {
          shape[$0] == expectedShape[$0]
        }
      guard matchesShape else {
        let actualShape = (0..<shape.count).map { shape[$0] }
        throw NativePreviewError.detector(
          "unexpected output shape \(actualShape), expected \(expectedShape)"
        )
      }
      let count = expectedShape.reduce(1, *)
      var result = [Float](repeating: 0, count: count)
      let conversion = result.withUnsafeMutableBytes { destinationBytes in
        var source = vImage_Buffer(
          data: UnsafeMutableRawPointer(mutating: pointer),
          height: 1,
          width: vImagePixelCount(count),
          rowBytes: count * MemoryLayout<Float16>.stride
        )
        var destination = vImage_Buffer(
          data: destinationBytes.baseAddress!,
          height: 1,
          width: vImagePixelCount(count),
          rowBytes: count * MemoryLayout<Float>.stride
        )
        return vImageConvert_Planar16FtoPlanarF(
          &source,
          &destination,
          vImage_Flags(kvImageNoFlags)
        )
      }
      guard conversion == kvImageNoError else {
        throw NativePreviewError.detector(
          "detector output conversion returned \(conversion)"
        )
      }
      return result
    }
  }

  private func nonMaximumSuppression(
    _ candidates: [DetectionCandidate],
    threshold: Float
  ) -> [DetectionCandidate] {
    let sorted = candidates.sorted { $0.confidence > $1.confidence }
    var kept: [DetectionCandidate] = []
    for candidate in sorted {
      if kept.contains(where: {
        $0.classIndex == candidate.classIndex
          && Self.iou($0, candidate) > threshold
      }) {
        continue
      }
      kept.append(candidate)
      if kept.count >= 100 { break }
    }
    return kept
  }

  private static func iou(
    _ first: DetectionCandidate,
    _ second: DetectionCandidate
  ) -> Float {
    let firstLeft = first.x - first.width * 0.5
    let firstTop = first.y - first.height * 0.5
    let secondLeft = second.x - second.width * 0.5
    let secondTop = second.y - second.height * 0.5
    let intersectionWidth = max(
      0,
      min(firstLeft + first.width, secondLeft + second.width)
        - max(firstLeft, secondLeft)
    )
    let intersectionHeight = max(
      0,
      min(firstTop + first.height, secondTop + second.height)
        - max(firstTop, secondTop)
    )
    let intersection = intersectionWidth * intersectionHeight
    return intersection / max(
      first.width * first.height + second.width * second.height - intersection,
      1e-6
    )
  }

  private static func makeDetectorMask(
    coefficients: [Float],
    prototypes: [Float],
    box: (Float, Float, Float, Float)
  ) -> [Float] {
    var logits = [Float](repeating: 0, count: prototypeSize * prototypeSize)
    let plane = prototypeSize * prototypeSize
    guard coefficients.count == 32, prototypes.count == 32 * plane else {
      return [Float](repeating: 0, count: detectorSize * detectorSize)
    }
    coefficients.withUnsafeBufferPointer { coefficientBuffer in
      prototypes.withUnsafeBufferPointer { prototypeBuffer in
        logits.withUnsafeMutableBufferPointer { logitBuffer in
          vDSP_mmul(
            coefficientBuffer.baseAddress!, 1,
            prototypeBuffer.baseAddress!, 1,
            logitBuffer.baseAddress!, 1,
            1, vDSP_Length(plane), 32
          )
        }
      }
    }
    var mask = [Float](repeating: 0, count: detectorSize * detectorSize)
    let left = max(0, Int(floor(box.0)))
    let top = max(0, Int(floor(box.1)))
    let right = min(detectorSize, Int(ceil(box.2)))
    let bottom = min(detectorSize, Int(ceil(box.3)))
    guard left < right, top < bottom else { return mask }
    for y in top..<bottom {
      let sourceY = (Float(y) + 0.5) / 4 - 0.5
      let y0 = max(0, min(prototypeSize - 1, Int(floor(sourceY))))
      let y1 = min(prototypeSize - 1, y0 + 1)
      let fy = max(0, min(1, sourceY - Float(y0)))
      for x in left..<right {
        let sourceX = (Float(x) + 0.5) / 4 - 0.5
        let x0 = max(0, min(prototypeSize - 1, Int(floor(sourceX))))
        let x1 = min(prototypeSize - 1, x0 + 1)
        let fx = max(0, min(1, sourceX - Float(x0)))
        let upper = logits[y0 * prototypeSize + x0] * (1 - fx)
          + logits[y0 * prototypeSize + x1] * fx
        let lower = logits[y1 * prototypeSize + x0] * (1 - fx)
          + logits[y1 * prototypeSize + x1] * fx
        if upper * (1 - fy) + lower * fy > 0 {
          mask[y * detectorSize + x] = 1
        }
      }
    }
    return mask
  }
}

#if !MIOH_PORTABLE_COREAI
/// Native RF-DETR Seg adapter. The model uses a
/// direct square resize, ImageNet normalization, normalized cx/cy/w/h boxes,
/// and one low-resolution logit mask per query. This intentionally does not
/// share YOLO's letterbox or prototype-mask postprocessing.
private final class RFDETRDetector: NativeDetecting {
  private let function: InferenceFunction?
  private let coreMLModel: MLModel?
  private var temporaryCompiledModelURL: URL?
  private let resolution: Int
  private let queries: Int
  private let logitClasses: Int
  private let maxDetections: Int

  init(
    modelURL: URL,
    resolution: Int,
    queries: Int,
    logitClasses: Int,
    maxDetections: Int,
    computeUnits: String?
  ) async throws {
    guard resolution > 0, resolution % 4 == 0,
      queries > 0, logitClasses > 0, maxDetections > 0
    else {
      throw NativePreviewError.invalidConfiguration(
        "invalid RF-DETR deployment shape"
      )
    }
    let modelExtension = modelURL.pathExtension.lowercased()
    if modelExtension == "mlmodelc" || modelExtension == "mlpackage" {
      let configuration = MLModelConfiguration()
      switch (computeUnits ?? "cpuAndGPU").lowercased() {
      case "all":
        configuration.computeUnits = .all
      case "cpuonly":
        configuration.computeUnits = .cpuOnly
      case "cpuandneuralengine", "cpuandane":
        configuration.computeUnits = .cpuAndNeuralEngine
      case "cpuandgpu":
        configuration.computeUnits = .cpuAndGPU
      default:
        throw NativePreviewError.invalidConfiguration(
          "unsupported RF-DETR Core ML compute units: \(computeUnits ?? "")"
        )
      }
      let loadURL: URL
      if modelExtension == "mlpackage" {
        loadURL = try await MLModel.compileModel(at: modelURL)
        temporaryCompiledModelURL = loadURL
      } else {
        loadURL = modelURL
      }
      coreMLModel = try MLModel(
        contentsOf: loadURL,
        configuration: configuration
      )
      function = nil
    } else {
      let model = try await MiohCoreAIModelLoader.load(modelURL)
      guard let loadedFunction = try model.loadFunction(named: "main") else {
        throw NativePreviewError.detector(
          "RF-DETR main function is missing"
        )
      }
      function = loadedFunction
      coreMLModel = nil
    }
    self.resolution = resolution
    self.queries = queries
    self.logitClasses = logitClasses
    self.maxDetections = maxDetections
  }

  deinit {
    if let temporaryCompiledModelURL {
      try? FileManager.default.removeItem(at: temporaryCompiledModelURL)
    }
  }

  private func fillNormalizedNCHW(
    _ source: CVPixelBuffer,
    destination: UnsafeMutablePointer<Float>
  ) throws {
    CVPixelBufferLockBaseAddress(source, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(source) else {
      throw NativePreviewError.pixelBuffer(
        "RF-DETR source base address unavailable"
      )
    }
    let sourceWidth = CVPixelBufferGetWidth(source)
    let sourceHeight = CVPixelBufferGetHeight(source)
    let rowBytes = CVPixelBufferGetBytesPerRow(source)
    let pixels = base.assumingMemoryBound(to: UInt8.self)
    let plane = resolution * resolution
    let mean: [Float] = [0.485, 0.456, 0.406]
    let inverseStd: [Float] = [
      1 / 0.229, 1 / 0.224, 1 / 0.225,
    ]
    var x0 = [Int](repeating: 0, count: resolution)
    var x1 = [Int](repeating: 0, count: resolution)
    var xFraction = [Float](repeating: 0, count: resolution)
    for x in 0..<resolution {
      let sourceX = (Float(x) + 0.5)
        * Float(sourceWidth) / Float(resolution) - 0.5
      let clamped = max(0, min(Float(sourceWidth - 1), sourceX))
      x0[x] = Int(floor(clamped))
      x1[x] = min(sourceWidth - 1, x0[x] + 1)
      xFraction[x] = clamped - Float(x0[x])
    }
    for y in 0..<resolution {
      let sourceY = (Float(y) + 0.5)
        * Float(sourceHeight) / Float(resolution) - 0.5
      let clampedY = max(0, min(Float(sourceHeight - 1), sourceY))
      let y0 = Int(floor(clampedY))
      let y1 = min(sourceHeight - 1, y0 + 1)
      let fy = clampedY - Float(y0)
      let upperRow = y0 * rowBytes
      let lowerRow = y1 * rowBytes
      for x in 0..<resolution {
        let fx = xFraction[x]
        let upperLeft = upperRow + x0[x] * 4
        let upperRight = upperRow + x1[x] * 4
        let lowerLeft = lowerRow + x0[x] * 4
        let lowerRight = lowerRow + x1[x] * 4
        let index = y * resolution + x
        for channel in 0..<3 {
          let bgraChannel = 2 - channel
          let upper = Float(pixels[upperLeft + bgraChannel]) * (1 - fx)
            + Float(pixels[upperRight + bgraChannel]) * fx
          let lower = Float(pixels[lowerLeft + bgraChannel]) * (1 - fx)
            + Float(pixels[lowerRight + bgraChannel]) * fx
          let unit = (upper * (1 - fy) + lower * fy) / 255
          destination[channel * plane + index] =
            (unit - mean[channel]) * inverseStd[channel]
        }
      }
    }
  }

  private func normalizedCoreAINCHW(_ source: CVPixelBuffer) throws -> NDArray {
    var array = NDArray(
      shape: [1, 3, resolution, resolution],
      scalarType: .float32
    )
    let view = array.mutableView(as: Float.self)
    try view.withUnsafeMutablePointer { destination, _, _ in
      try fillNormalizedNCHW(source, destination: destination)
    }
    return array
  }

  private func normalizedCoreMLNCHW(_ source: CVPixelBuffer) throws
    -> MLMultiArray
  {
    let array = try MLMultiArray(
      shape: [1, 3, resolution, resolution].map(NSNumber.init),
      dataType: .float32
    )
    try fillNormalizedNCHW(
      source,
      destination: array.dataPointer.assumingMemoryBound(to: Float.self)
    )
    return array
  }

  private func readFloat32(_ array: NDArray, expectedShape: [Int]) throws
    -> [Float]
  {
    let view = array.view(as: Float.self)
    guard view.isContiguous else {
      throw NativePreviewError.detector(
        "RF-DETR output is not contiguous"
      )
    }
    return try view.withUnsafePointer { pointer, shape, _ in
      let actualShape = (0..<shape.count).map { shape[$0] }
      guard actualShape == expectedShape else {
        throw NativePreviewError.detector(
          "unexpected RF-DETR output shape \(actualShape), expected \(expectedShape)"
        )
      }
      return Array(
        UnsafeBufferPointer(
          start: pointer,
          count: expectedShape.reduce(1, *)
        )
      )
    }
  }

  private func readFloat32(_ array: MLMultiArray, expectedShape: [Int]) throws
    -> [Float]
  {
    let actualShape = array.shape.map(\.intValue)
    guard actualShape == expectedShape else {
      throw NativePreviewError.detector(
        "unexpected RF-DETR Core ML output shape \(actualShape), expected \(expectedShape)"
      )
    }
    let expectedStrides = expectedShape.indices.map { index in
      expectedShape[(index + 1)...].reduce(1, *)
    }
    guard array.strides.map(\.intValue) == expectedStrides else {
      throw NativePreviewError.detector(
        "RF-DETR Core ML output is not contiguous"
      )
    }
    let count = expectedShape.reduce(1, *)
    let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: pointer, count: count))
  }

  @inline(__always)
  private static func sigmoid(_ value: Float) -> Float {
    1 / (1 + exp(-max(-80, min(80, value))))
  }

  func detect(
    _ source: CVPixelBuffer,
    confidenceThreshold: Float,
    iouThreshold: Float
  ) async throws -> [Detection] {
    _ = iouThreshold
    let maskSize = resolution / 4
    let maskPlane = maskSize * maskSize
    let boxes: [Float]
    let logits: [Float]
    let masks: [Float]
    if let coreMLModel {
      let input = try normalizedCoreMLNCHW(source)
      let provider = try MLDictionaryFeatureProvider(dictionary: [
        "image": MLFeatureValue(multiArray: input)
      ])
      let prediction = try await coreMLModel.prediction(from: provider)
      guard
        let boxesArray = prediction.featureValue(for: "boxes")?.multiArrayValue,
        let logitsArray = prediction.featureValue(for: "logits")?.multiArrayValue,
        let masksArray = prediction.featureValue(for: "masks")?.multiArrayValue
      else {
        throw NativePreviewError.detector(
          "RF-DETR Core ML output is missing boxes, logits, or masks"
        )
      }
      boxes = try readFloat32(boxesArray, expectedShape: [1, queries, 4])
      logits = try readFloat32(
        logitsArray,
        expectedShape: [1, queries, logitClasses]
      )
      masks = try readFloat32(
        masksArray,
        expectedShape: [1, queries, maskSize, maskSize]
      )
    } else {
      guard let function else {
        throw NativePreviewError.detector("RF-DETR backend is unavailable")
      }
      let input = try normalizedCoreAINCHW(source)
      var outputs = try await function.run(inputs: ["image": input])
      guard let boxesArray = outputs.remove("boxes")?.ndArray,
        let logitsArray = outputs.remove("logits")?.ndArray,
        let masksArray = outputs.remove("masks")?.ndArray
      else {
        throw NativePreviewError.detector(
          "RF-DETR output is missing boxes, logits, or masks"
        )
      }
      boxes = try readFloat32(boxesArray, expectedShape: [1, queries, 4])
      logits = try readFloat32(
        logitsArray,
        expectedShape: [1, queries, logitClasses]
      )
      masks = try readFloat32(
        masksArray,
        expectedShape: [1, queries, maskSize, maskSize]
      )
    }
    let ranked = (0..<queries).map { query -> (Int, Float) in
      var best = -Float.infinity
      for classIndex in 0..<logitClasses {
        best = max(best, logits[query * logitClasses + classIndex])
      }
      return (query, best)
    }.sorted { $0.1 > $1.1 }

    let sourceWidth = CVPixelBufferGetWidth(source)
    let sourceHeight = CVPixelBufferGetHeight(source)
    var detections: [Detection] = []
    detections.reserveCapacity(maxDetections)
    for (query, bestLogit) in ranked.prefix(maxDetections) {
      let confidence = Self.sigmoid(bestLogit)
      guard confidence > confidenceThreshold else { continue }
      let boxOffset = query * 4
      let centerX = boxes[boxOffset]
      let centerY = boxes[boxOffset + 1]
      let boxWidth = boxes[boxOffset + 2]
      let boxHeight = boxes[boxOffset + 3]
      let left = Int(
        max(0, min(1, centerX - boxWidth * 0.5)
          * Float(sourceWidth))
      )
      let top = Int(
        max(0, min(1, centerY - boxHeight * 0.5)
          * Float(sourceHeight))
      )
      let right = Int(
        max(0, min(1, centerX + boxWidth * 0.5) * Float(sourceWidth))
      )
      let bottom = Int(
        max(0, min(1, centerY + boxHeight * 0.5) * Float(sourceHeight))
      )
      guard right > left, bottom > top else { continue }
      let maskOffset = query * maskPlane
      detections.append(
        Detection(
          left: min(sourceWidth - 1, left),
          top: min(sourceHeight - 1, top),
          right: min(sourceWidth - 1, right),
          bottom: min(sourceHeight - 1, bottom),
          confidence: confidence,
          classIndex: 0,
          detectorMask: Array(
            masks[maskOffset..<(maskOffset + maskPlane)]
          ),
          maskWidth: maskSize,
          maskHeight: maskSize,
          maskProjection: .directResize,
          maskThreshold: 0
        )
      )
    }
    return detections
  }
}

#endif

/// Export the detector's exact binary region, independently of scene/ROI
/// selection. Do not mistake a restoration crop rectangle for a mosaic mask.
private func detectionMaskJSONRegion(
  _ detection: Detection, width: Int, height: Int
) throws -> DetectionMaskJSONRegion {
  let left = max(0, detection.left)
  let top = max(0, detection.top)
  let right = min(width - 1, detection.right)
  let bottom = min(height - 1, detection.bottom)
  let samplingRect: [Int]
  switch detection.maskProjection {
  case .yoloLetterbox:
    let scale = min(Float(detectorSize) / Float(height), Float(detectorSize) / Float(width))
    let padX = (Float(detectorSize) - Float(width) * scale) / 2
    let padY = (Float(detectorSize) - Float(height) * scale) / 2
    let x = Int(round(padX - 0.1))
    let y = Int(round(padY - 0.1))
    samplingRect = [x, y, detectorSize - Int(round(padX + 0.1)) - x,
                    detectorSize - Int(round(padY + 0.1)) - y]
  case .directResize:
    samplingRect = [0, 0, detection.maskWidth, detection.maskHeight]
  }
  return try DetectionMaskJSONRegion.project(
    values: detection.detectorMask, maskWidth: detection.maskWidth, maskHeight: detection.maskHeight,
    sourceWidth: width, sourceHeight: height, samplingRect: samplingRect,
    bbox: [left, top, right - left + 1, bottom - top + 1],
    threshold: detection.maskThreshold, confidence: detection.confidence, classIndex: detection.classIndex)
}

/// CELF: a detector mask sampled at the centre of every 4 px cell of its box.
private func labelFieldObservation(
  _ detection: Detection, sourceWidth: Int, sourceHeight: Int
) -> LabelFieldObservation? {
  guard detection.maskWidth > 0, detection.maskHeight > 0,
    detection.detectorMask.count == detection.maskWidth * detection.maskHeight
  else { return nil }
  let startX: Float
  let countX: Float
  let startY: Float
  let countY: Float
  switch detection.maskProjection {
  case .yoloLetterbox:
    let scale = min(
      Float(detectorSize) / Float(sourceHeight),
      Float(detectorSize) / Float(sourceWidth))
    let padX = (Float(detectorSize) - Float(sourceWidth) * scale) / 2
    let padY = (Float(detectorSize) - Float(sourceHeight) * scale) / 2
    let left = Int(round(padX - 0.1))
    let top = Int(round(padY - 0.1))
    startX = Float(left)
    countX = Float(detectorSize - Int(round(padX + 0.1)) - left)
    startY = Float(top)
    countY = Float(detectorSize - Int(round(padY + 0.1)) - top)
  case .directResize:
    startX = 0
    countX = Float(detection.maskWidth)
    startY = 0
    countY = Float(detection.maskHeight)
  }
  let cellSize = MosaicLabelFieldTracker.cellSize
  let gridWidth = (sourceWidth + cellSize - 1) / cellSize
  let gridHeight = (sourceHeight + cellSize - 1) / cellSize
  let top = max(0, detection.top / cellSize)
  let bottom = min(gridHeight - 1, detection.bottom / cellSize)
  let left = max(0, detection.left / cellSize)
  let right = min(gridWidth - 1, detection.right / cellSize)
  guard top <= bottom, left <= right else { return nil }
  var cells: [Int] = []
  for cy in top...bottom {
    let py = min(sourceHeight - 1, cy * cellSize + cellSize / 2)
    let maskY = min(detection.maskHeight - 1, max(0, Int(
      (startY + (Float(py) + 0.5) * countY / Float(sourceHeight) - 0.5).rounded())))
    for cx in left...right {
      let px = min(sourceWidth - 1, cx * cellSize + cellSize / 2)
      let maskX = min(detection.maskWidth - 1, max(0, Int(
        (startX + (Float(px) + 0.5) * countX / Float(sourceWidth) - 0.5).rounded())))
      if detection.detectorMask[maskY * detection.maskWidth + maskX]
        > detection.maskThreshold
      {
        cells.append(cy * gridWidth + cx)
      }
    }
  }
  return LabelFieldObservation(
    box: LabelFieldBox(
      left: detection.left, top: detection.top,
      right: detection.right, bottom: detection.bottom),
    cells: cells)
}

/// CELF: 8-bit luma (BT.601 video range, like a decoded Y plane) of a
/// rectangle of a BGRA frame.
private func labelFieldLuma(_ buffer: CVPixelBuffer, _ box: LabelFieldBox) -> [UInt8] {
  guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA,
    CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess
  else { return [] }
  defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
  guard let base = CVPixelBufferGetBaseAddress(buffer)?
    .assumingMemoryBound(to: UInt8.self)
  else { return [] }
  let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
  var luma = [UInt8](repeating: 0, count: box.width * box.height)
  for y in 0..<box.height {
    let row = base.advanced(by: (box.top + y) * rowBytes + box.left * 4)
    for x in 0..<box.width {
      let blue = Int(row[x * 4])
      let green = Int(row[x * 4 + 1])
      let red = Int(row[x * 4 + 2])
      luma[y * box.width + x] = UInt8(min(255, ((66 * red + 129 * green + 25 * blue + 128) >> 8) + 16))
    }
  }
  return luma
}

/// CELF: a 64x36 luma thumbnail for cut detection.
private func labelFieldThumbnail(_ buffer: CVPixelBuffer) -> [UInt8]? {
  let width = CVPixelBufferGetWidth(buffer)
  let height = CVPixelBufferGetHeight(buffer)
  guard width >= 64, height >= 36,
    CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA,
    CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess
  else { return nil }
  defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
  guard let base = CVPixelBufferGetBaseAddress(buffer)?
    .assumingMemoryBound(to: UInt8.self)
  else { return nil }
  let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
  var thumbnail = [UInt8](repeating: 0, count: 64 * 36)
  for y in 0..<36 {
    let row = base.advanced(by: ((y * height) / 36 + height / 72) * rowBytes)
    for x in 0..<64 {
      let pixel = row.advanced(by: ((x * width) / 64 + width / 128) * 4)
      thumbnail[y * 64 + x] = UInt8(
        (Int(pixel[0]) * 29 + Int(pixel[1]) * 150 + Int(pixel[2]) * 77) >> 8)
    }
  }
  return thumbnail
}

/// CELF: a mosaic the detector misses for up to `maximumGap` frames keeps
/// its cells (moved along with the track) instead of flashing unrestored,
/// as long as the track is seen again after the gap inside this batch; the
/// two frames before a track appears get its first cells.
private func fillLabelFieldGaps(_ frames: inout [DetectedFrame], maximumGap: Int) {
  var presence: [Int: [Int]] = [:]
  for (index, frame) in frames.enumerated() {
    guard let boxes = frame.labelField?.boxes else { continue }
    for id in boxes.keys { presence[id, default: []].append(index) }
  }
  var additions: [Int: [Int: [(cell: Int, weight: Float)]]] = [:]
  for id in presence.keys.sorted() {
    let seen = presence[id]!
    for (before, after) in zip(seen, seen.dropFirst())
    where after - before > 1 && after - before - 1 <= maximumGap {
      guard let first = frames[before].labelField, let last = frames[after].labelField,
        let firstBox = first.boxes[id], let lastBox = last.boxes[id]
      else { continue }
      let cells = first.cells(of: id)
      let span = Double(after - before)
      for gap in (before + 1)..<after {
        let t = Double(gap - before) / span
        let dx = Int(((Double(lastBox.left + lastBox.right) - Double(firstBox.left + firstBox.right))
          / 2 * t / Double(first.cellSize)).rounded())
        let dy = Int(((Double(lastBox.top + lastBox.bottom) - Double(firstBox.top + firstBox.bottom))
          / 2 * t / Double(first.cellSize)).rounded())
        additions[gap, default: [:]][id] = cells.compactMap { entry in
          let x = entry.cell % first.gridWidth + dx
          let y = entry.cell / first.gridWidth + dy
          guard x >= 0, x < first.gridWidth, y >= 0, y < first.gridHeight else { return nil }
          return (cell: y * first.gridWidth + x, weight: entry.weight)
        }
      }
    }
  }
  // The detector also reacts a frame or two late when a mosaic comes out
  // from behind something: those frames get the cells it has once detected
  // (the tracker holds a vanishing mosaic the same way).
  let leadIn = 2
  for id in presence.keys.sorted() {
    let seen = presence[id]!
    for (offset, first) in seen.enumerated()
    where first > 0 && (offset == 0 || seen[offset - 1] < first - 1) {
      guard let field = frames[first].labelField else { continue }
      let cells = field.cells(of: id)
      for earlier in max(0, first - leadIn)..<first
      where additions[earlier]?[id] == nil
        && !(frames[earlier].labelField?.boxes.keys.contains(id) ?? false)
      {
        additions[earlier, default: [:]][id] = cells
      }
    }
  }
  // A track can also keep existing while the detector drops only part of
  // its mosaic for a few frames. A cell the same track covers before and
  // after such a gap stays covered through it.
  for id in presence.keys.sorted() {
    var lastCovered: [Int: Int] = [:]
    for index in presence[id]! {
      guard let field = frames[index].labelField else { continue }
      for entry in field.cells(of: id) where entry.weight >= 0.99 {
        if let previous = lastCovered[entry.cell], index - previous > 1,
          index - previous - 1 <= maximumGap
        {
          for gap in (previous + 1)..<index {
            additions[gap, default: [:]][id, default: []].append((cell: entry.cell, weight: 1))
          }
        }
        lastCovered[entry.cell] = index
      }
    }
  }
  for (index, filling) in additions {
    guard let field = frames[index].labelField else { continue }
    frames[index].labelField = field.filling(filling)
  }
}

private struct DetectedFrame {
  let frame: DecodedFrame
  let detections: [Detection]
  var detectionStatus: String = "model"
  var observationPTS: Int64? = nil
  /// CELF only: the owner of every mosaic cell in this frame.
  var labelField: LabelFieldFrame? = nil
}

private struct DetectedBatch {
  let frames: [DetectedFrame]
  let skipPrefix: Int
}

private enum DetectionPipelineEvent {
  case batch(DetectedBatch)
  case finished(
    decodedFrames: Int,
    detectedFrames: Int,
    detectionSeconds: Double
  )
}

private struct IntBox: Hashable {
  let left: Int
  let top: Int
  let right: Int
  let bottom: Int

  var width: Int { right - left + 1 }
  var height: Int { bottom - top + 1 }

  func overlaps(_ other: IntBox) -> Bool {
    left < other.right && other.left < right
      && top < other.bottom && other.top < bottom
  }

  func union(_ other: IntBox) -> IntBox {
    IntBox(
      left: min(left, other.left),
      top: min(top, other.top),
      right: max(right, other.right),
      bottom: max(bottom, other.bottom)
    )
  }

  /// A scene is restored at the scale of its largest crop. A track that
  /// took a box around several mosaics restored its own mosaic at half the
  /// resolution for the whole scene, and SwiftVR's smoothed view slid off
  /// the mosaic (a private sample, 142 s: the mosaic stayed unrestored). Two boxes
  /// may share a scene unless the larger one's crop would make the
  /// restoration more than 1.5x coarser; crops within the 256 px grid are
  /// restored at native resolution either way.
  func keepsRestorationScale(_ other: IntBox) -> Bool {
    func cropSide(_ box: IntBox) -> Int {
      let side = max(box.width, box.height)
      return side + 2 * max(20, Int(Float(side) * 0.06))
    }
    let larger = max(cropSide(self), cropSide(other))
    let smaller = min(cropSide(self), cropSide(other))
    return larger <= restorationSize
      || Float(larger) <= 1.5 * Float(max(smaller, restorationSize))
  }

  func intersectionOverUnion(_ other: IntBox) -> Float {
    let width = min(right, other.right) - max(left, other.left) + 1
    let height = min(bottom, other.bottom) - max(top, other.top) + 1
    guard width > 0, height > 0 else { return 0 }
    let intersection = Float(width * height)
    return intersection
      / (Float(self.width * self.height + other.width * other.height) - intersection)
  }
}

/// Swift-to-Swift transport for the validated variable BasicVSR++ runner.
/// Python is not involved; the mmap exists only because the already-validated
/// 15-asset runner is a separate Swift executable.
private protocol NativeRestoring: AnyObject, Sendable {
  func restore(_ frames: [Float16], frameCount: Int) throws -> [Float16]
  func restore(
    frameCount: Int,
    prepareInput: (UnsafeMutableBufferPointer<Float16>) throws -> Void
  ) throws -> NativePreparedRestoration
}

private struct NativePreparedRestoration {
  let restored: [Float16]
  let preparationSeconds: TimeInterval
}

private extension NativeRestoring {
  func restore(
    frameCount: Int,
    prepareInput: (UnsafeMutableBufferPointer<Float16>) throws -> Void
  ) throws -> NativePreparedRestoration {
    let frameElements = 3 * restorationSize * restorationSize
    var frames = [Float16](repeating: 0, count: frameCount * frameElements)
    let preparationStart = Date()
    try frames.withUnsafeMutableBufferPointer { buffer in
      try prepareInput(buffer)
    }
    let preparationSeconds = Date().timeIntervalSince(preparationStart)
    return NativePreparedRestoration(
      restored: try restore(frames, frameCount: frameCount),
      preparationSeconds: preparationSeconds
    )
  }
}

/// Restoration without a model: every crop comes back as it went in. mioh's mosaic-only restoration model uses it, so
/// BasicVSR++ is not run at all and the generation stage works from the original mosaic crop alone.
private let passthroughRestorationRunnerName = "passthrough"

private final class PassthroughRestorer: NativeRestoring, @unchecked Sendable {
  func restore(_ frames: [Float16], frameCount: Int) throws -> [Float16] { frames }
}

private final class VariableRestorerBridge: NativeRestoring, @unchecked Sendable {
  private let maximumFrames: Int
  private let sequenceBytes: Int
  private let descriptorURL: URL
  private let sharedURL: URL
  private let descriptorHandle: FileHandle
  private let sharedHandle: FileHandle
  private let mapping: UnsafeMutableRawPointer
  private let mappingBytes: Int
  private let process: Process
  private let input: FileHandle
  private let output: FileHandle

  init(
    runner: URL,
    models: URL,
    maximumFrames: Int
  ) throws {
    self.maximumFrames = maximumFrames
    let frameBytes = 3 * restorationSize * restorationSize
      * MemoryLayout<Float16>.stride
    sequenceBytes = maximumFrames * frameBytes
    mappingBytes = sequenceBytes * 2
    let root = FileManager.default.temporaryDirectory
      .appendingPathComponent("mioh-native-restorer-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: root,
      withIntermediateDirectories: true
    )
    descriptorURL = root.appendingPathComponent("descriptor.json")
    sharedURL = root.appendingPathComponent("frames.bin")
    let descriptor: [String: Any] = [
      "maximumFrames": maximumFrames,
      "inputOffset": 0,
      "outputOffset": sequenceBytes,
      "byteCount": mappingBytes,
    ]
    try JSONSerialization.data(withJSONObject: descriptor)
      .write(to: descriptorURL)
    FileManager.default.createFile(atPath: sharedURL.path, contents: nil)
    descriptorHandle = try FileHandle(forReadingFrom: descriptorURL)
    sharedHandle = try FileHandle(forUpdating: sharedURL)
    try sharedHandle.truncate(atOffset: UInt64(mappingBytes))
    mapping = mmap(
      nil,
      mappingBytes,
      PROT_READ | PROT_WRITE,
      MAP_SHARED,
      sharedHandle.fileDescriptor,
      0
    )
    guard mapping != MAP_FAILED else {
      throw NativePreviewError.restorer("unable to map shared buffer")
    }
    process = Process()
    let stdinPipe = Pipe()
    let stdoutPipe = Pipe()
    let stderrPipe = Pipe()
    process.executableURL = runner
    process.arguments = [
      models.path,
      descriptorURL.path,
      sharedURL.path,
    ]
    process.standardInput = stdinPipe
    process.standardOutput = stdoutPipe
    process.standardError = stderrPipe
    guard MacChildProcessPipe.prepare(stdinPipe.fileHandleForWriting) else {
      throw NativePreviewError.restorer("unable to protect runner stdin")
    }
    try process.run()
    input = stdinPipe.fileHandleForWriting
    output = stdoutPipe.fileHandleForReading
  }

  deinit {
    var stop = UInt16.max.littleEndian
    withUnsafeBytes(of: &stop) { data in
      _ = MacChildProcessPipe.write(Data(data), to: input)
    }
    input.closeFile()
    if process.isRunning {
      process.terminate()
    }
    process.waitUntilExit()
    munmap(mapping, mappingBytes)
    try? descriptorHandle.close()
    try? sharedHandle.close()
    try? FileManager.default.removeItem(
      at: descriptorURL.deletingLastPathComponent()
    )
  }

  func restore(_ frames: [Float16], frameCount: Int) throws -> [Float16] {
    guard frameCount > 0, frameCount <= maximumFrames else {
      throw NativePreviewError.restorer("invalid frame count \(frameCount)")
    }
    let expected = frameCount * 3 * restorationSize * restorationSize
    guard frames.count == expected else {
      throw NativePreviewError.restorer(
        "invalid input count \(frames.count), expected \(expected)"
      )
    }
    _ = frames.withUnsafeBytes {
      memcpy(mapping, $0.baseAddress!, $0.count)
    }
    var command = UInt16(frameCount).littleEndian
    let commandAccepted = withUnsafeBytes(of: &command) { data in
      MacChildProcessPipe.write(Data(data), to: input)
    }
    guard commandAccepted else {
      throw NativePreviewError.restorer("runner stdin is unavailable")
    }
    guard let response = try output.read(upToCount: 1),
      response == Data([0])
    else {
      throw NativePreviewError.restorer("runner returned an invalid response")
    }
    let pointer = mapping.advanced(by: sequenceBytes)
      .assumingMemoryBound(to: Float16.self)
    return Array(UnsafeBufferPointer(start: pointer, count: expected))
  }

  func restore(
    frameCount: Int,
    prepareInput: (UnsafeMutableBufferPointer<Float16>) throws -> Void
  ) throws -> NativePreparedRestoration {
    guard frameCount > 0, frameCount <= maximumFrames else {
      throw NativePreviewError.restorer("invalid frame count \(frameCount)")
    }
    let expected = frameCount * 3 * restorationSize * restorationSize
    let inputPointer = mapping.assumingMemoryBound(to: Float16.self)
    let preparationStart = Date()
    try prepareInput(
      UnsafeMutableBufferPointer(start: inputPointer, count: expected)
    )
    let preparationSeconds = Date().timeIntervalSince(preparationStart)
    var command = UInt16(frameCount).littleEndian
    let commandAccepted = withUnsafeBytes(of: &command) { data in
      MacChildProcessPipe.write(Data(data), to: input)
    }
    guard commandAccepted else {
      throw NativePreviewError.restorer("runner stdin is unavailable")
    }
    guard let response = try output.read(upToCount: 1),
      response == Data([0])
    else {
      throw NativePreviewError.restorer("runner returned an invalid response")
    }
    let pointer = mapping.advanced(by: sequenceBytes)
      .assumingMemoryBound(to: Float16.self)
    return NativePreparedRestoration(
      restored: Array(UnsafeBufferPointer(start: pointer, count: expected)),
      preparationSeconds: preparationSeconds
    )
  }
}

private final class FixedRestorerBridge: NativeRestoring, @unchecked Sendable {
  private let frameCount: Int
  private let frameElements = 3 * restorationSize * restorationSize
  private let descriptorURL: URL
  private let sharedURL: URL
  private let sharedHandle: FileHandle
  private let mapping: UnsafeMutableRawPointer
  private let mappingBytes: Int
  private let process: Process
  private let input: FileHandle
  private let output: FileHandle

  init(runner: URL, model: URL, frameCount: Int) throws {
    guard frameCount > 0 else {
      throw NativePreviewError.restorer("fixed frame count must be positive")
    }
    self.frameCount = frameCount
    let tensorBytes = frameCount * frameElements * MemoryLayout<Float16>.stride
    mappingBytes = tensorBytes * 2
    let root = FileManager.default.temporaryDirectory
      .appendingPathComponent("mioh-native-fixed-restorer-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: root,
      withIntermediateDirectories: true
    )
    descriptorURL = root.appendingPathComponent("descriptor.json")
    sharedURL = root.appendingPathComponent("frames.bin")
    let shape = [1, frameCount, 3, restorationSize, restorationSize]
    let descriptor: [String: Any] = [
      "function": "main",
      "slotCount": 1,
      "slotStride": mappingBytes,
      "inputs": [[
        "name": "frames",
        "shape": shape,
        "offset": 0,
        "byteCount": tensorBytes,
      ]],
      "outputs": [[
        "name": "restored",
        "shape": shape,
        "offset": tensorBytes,
        "byteCount": tensorBytes,
      ]],
    ]
    try JSONSerialization.data(withJSONObject: descriptor)
      .write(to: descriptorURL, options: .atomic)
    FileManager.default.createFile(atPath: sharedURL.path, contents: nil)
    sharedHandle = try FileHandle(forUpdating: sharedURL)
    try sharedHandle.truncate(atOffset: UInt64(mappingBytes))
    mapping = mmap(
      nil,
      mappingBytes,
      PROT_READ | PROT_WRITE,
      MAP_SHARED,
      sharedHandle.fileDescriptor,
      0
    )
    guard mapping != MAP_FAILED else {
      throw NativePreviewError.restorer("unable to map fixed shared buffer")
    }
    process = Process()
    let stdinPipe = Pipe()
    let stdoutPipe = Pipe()
    let stderrPipe = Pipe()
    process.executableURL = runner
    process.arguments = [model.path, descriptorURL.path, sharedURL.path]
    process.standardInput = stdinPipe
    process.standardOutput = stdoutPipe
    process.standardError = stderrPipe
    guard MacChildProcessPipe.prepare(stdinPipe.fileHandleForWriting) else {
      throw NativePreviewError.restorer("unable to protect fixed runner stdin")
    }
    try process.run()
    input = stdinPipe.fileHandleForWriting
    output = stdoutPipe.fileHandleForReading
  }

  deinit {
    _ = MacChildProcessPipe.write(Data([255]), to: input)
    try? input.close()
    if process.isRunning {
      process.terminate()
    }
    process.waitUntilExit()
    munmap(mapping, mappingBytes)
    try? sharedHandle.close()
    try? FileManager.default.removeItem(
      at: descriptorURL.deletingLastPathComponent()
    )
  }

  func restore(_ frames: [Float16], frameCount actualCount: Int) throws
    -> [Float16]
  {
    guard actualCount > 0, actualCount <= frameCount,
      frames.count == actualCount * frameElements
    else {
      throw NativePreviewError.restorer(
        "invalid fixed restoration input \(actualCount)"
      )
    }
    _ = frames.withUnsafeBytes {
      memcpy(mapping, $0.baseAddress!, $0.count)
    }
    if actualCount < frameCount {
      let last = mapping.advanced(by: (actualCount - 1) * frameElements * 2)
      for index in actualCount..<frameCount {
        memcpy(
          mapping.advanced(by: index * frameElements * 2),
          last,
          frameElements * 2
        )
      }
    }
    guard MacChildProcessPipe.write(Data([0]), to: input) else {
      throw NativePreviewError.restorer("fixed runner stdin is unavailable")
    }
    guard let response = try output.read(upToCount: 1),
      response == Data([0])
    else {
      throw NativePreviewError.restorer(
        "fixed runner returned an invalid response"
      )
    }
    let restored = mapping.advanced(by: frameCount * frameElements * 2)
      .assumingMemoryBound(to: Float16.self)
    return Array(
      UnsafeBufferPointer(
        start: restored,
        count: actualCount * frameElements
      )
    )
  }

  func restore(
    frameCount actualCount: Int,
    prepareInput: (UnsafeMutableBufferPointer<Float16>) throws -> Void
  ) throws -> NativePreparedRestoration {
    guard actualCount > 0, actualCount <= frameCount else {
      throw NativePreviewError.restorer(
        "invalid fixed restoration input \(actualCount)"
      )
    }
    let expected = actualCount * frameElements
    let inputPointer = mapping.assumingMemoryBound(to: Float16.self)
    let preparationStart = Date()
    try prepareInput(
      UnsafeMutableBufferPointer(start: inputPointer, count: expected)
    )
    let preparationSeconds = Date().timeIntervalSince(preparationStart)
    if actualCount < frameCount {
      let last = mapping.advanced(by: (actualCount - 1) * frameElements * 2)
      for index in actualCount..<frameCount {
        memcpy(
          mapping.advanced(by: index * frameElements * 2),
          last,
          frameElements * 2
        )
      }
    }
    guard MacChildProcessPipe.write(Data([0]), to: input) else {
      throw NativePreviewError.restorer("fixed runner stdin is unavailable")
    }
    guard let response = try output.read(upToCount: 1),
      response == Data([0])
    else {
      throw NativePreviewError.restorer(
        "fixed runner returned an invalid response"
      )
    }
    let restored = mapping.advanced(by: frameCount * frameElements * 2)
      .assumingMemoryBound(to: Float16.self)
    return NativePreparedRestoration(
      restored: Array(
        UnsafeBufferPointer(
          start: restored,
          count: actualCount * frameElements
        )
      ),
      preparationSeconds: preparationSeconds
      )
  }
}

private struct NativeSceneFrame: @unchecked Sendable {
  let batchIndex: Int
  let source: CVPixelBuffer
  let ptsNanoseconds: Int64
  var box: IntBox
  var detections: [Detection]
  /// CELF only: the frame's owner map, this scene's track and the tracks
  /// whose scenes are composited after this one on the same frame.
  var labelField: LabelFieldFrame? = nil
  var labelID: Int32 = 0
  var laterLabelIDs: [Int32] = []
}

private struct NativeScene: @unchecked Sendable {
  var frames: [NativeSceneFrame] = []

  var lastBox: IntBox? { frames.last?.box }
  var lastFrameIndex: Int? { frames.last?.batchIndex }

  mutating func add(
    batchIndex: Int,
    source: CVPixelBuffer,
    ptsNanoseconds: Int64,
    detection: Detection
  ) {
    let box = IntBox(
      left: detection.left,
      top: detection.top,
      right: detection.right,
      bottom: detection.bottom
    )
    // trackScenes gives a scene at most one detection per frame.
    precondition(frames.last.map { $0.batchIndex < batchIndex } ?? true)
    frames.append(
      NativeSceneFrame(
        batchIndex: batchIndex,
        source: source,
        ptsNanoseconds: ptsNanoseconds,
        box: box,
        detections: [detection]
      )
    )
  }
}

private struct NativeClipGeometry: Hashable {
  let cropBox: IntBox
  let resizedWidth: Int
  let resizedHeight: Int
  let padTop: Int
  let padLeft: Int
}

private struct NativeSamplingAxis: Sendable {
  let lower: [Int]
  let upper: [Int]
  let fraction: [Float]
}

private struct NativeMaskSamplingKey: Hashable {
  let projection: DetectionMaskProjection
  let width: Int
  let height: Int
}

private struct NativeCompositePlan: Sendable {
  let blendMask: [Float]
  let x: NativeSamplingAxis
  let y: NativeSamplingAxis
}

private struct NativeMaskOutputBuffer: @unchecked Sendable {
  let baseAddress: UnsafeMutablePointer<[Float]?>
}

private struct NativeFloat16OutputBuffer: @unchecked Sendable {
  let baseAddress: UnsafeMutablePointer<Float16>
}

private struct NativeEnhancerOutput {
  let pixels: [Float16]
  let width: Int
  let height: Int
  let legacyLowResolution: [Float16]?
}

private struct NativeEnhancerFrame {
  let output: NativeEnhancerOutput
  let lowResolution: [Float16]
  let strength: Float
  let directReplacement: Bool
  /// Width of the inward fade of the enhancer's effect, as a fraction of the
  /// crop's short side. 0 keeps the default seam taper of at most 4 px.
  var featherFraction: Float = 0
  /// The enhancer redrew past the mask (ROI Refine draws the mask grown by LTX_ROI_MASK_GROW): its output takes
  /// full weight wherever the composite blend reaches, instead of fading in from the mask edge, so the outer mosaic
  /// blocks a detection misses are replaced by it rather than by the BasicVSR++ base.
  var coversCompositeBlend = false
}

/// Optional second restoration lane used only by Expert ROI mode. Each frame
/// gets its own maximum-resolution geometry; the normal scene-wide result is
/// retained as the stable structural base.
private struct NativeExpertROIContext {
  /// Final expert result after normalized 4x temporal/detail processing and
  /// area reduction back to the restoration grid.
  let processed: [Float16]
  let geometries: [NativeClipGeometry]
}

/// Fixed-shape ROI enhancer used by the all-Swift pipeline. Core AI models
/// consume/produce planar FP16 directly. The enhancer output remains at its
/// native 2x/4x resolution until composition; only one high-resolution frame
/// is retained at a time.
private final class NativeROIEnhancer {
  /// ROI Distill: 5-frame Core ML model, 256px restoration -> 512px.
  private let distilledEnhancer: DistilledROIEnhancer
  private let scale: Int
  private let strength: Float
  let frameSmoothing: Int
  private(set) var temporalFilter: Float = 0

  init(modelURL: URL, scale: Int, strength: Float, frameSmoothing: Int = 0,
       temporalFilter: Float = 0) async throws {
    self.scale = max(1, min(8, scale))
    self.strength = max(0, min(1, strength))
    self.frameSmoothing = max(0, min(30, frameSmoothing))
    let loadURL: URL
    if modelURL.pathExtension.lowercased() == "mlpackage" {
      loadURL = try await Task.detached(priority: .userInitiated) {
        try MLModel.compileModel(at: modelURL)
      }.value
    } else {
      loadURL = modelURL
    }
    let configuration = MLModelConfiguration()
    configuration.computeUnits = DistilledROIEnhancer.computeUnits
    let loaded = try MLModel(contentsOf: loadURL, configuration: configuration)
    guard loaded.modelDescription.inputDescriptionsByName["frames"]?.type == .multiArray else {
      throw NativePreviewError.invalidConfiguration(
        "ROI enhancer must be the ROI Distill model (frames input)")
    }
    distilledEnhancer = try DistilledROIEnhancer(model: loaded, scale: self.scale)
    let requestedFilter = self.strength > 0 ? max(0, min(1, temporalFilter)) : 0
    if requestedFilter > 0, !VTTemporalNoiseFilterConfiguration.isSupported {
      FileHandle.standardError.write(Data(
        "ROI Distill: Apple temporal noise filter unavailable on this Mac; kept off\n".utf8))
    } else {
      self.temporalFilter = requestedFilter
    }
    // Model-load notice only, not one message per ROI/scene.
    FileHandle.standardError.write(Data(
      "ROI Distill: 5-frame x2 Core ML enabled (Neural Engine + CPU; GPU disabled); Apple temporal noise filter \(self.temporalFilter)\n".utf8))
  }

  func enhanceFrame(
    restored: [Float16],
    offset: Int,
    mask: [Float],
    frameIndices: [Int],
    temporalInput: [Float16]? = nil,
    mapTemporalOutput: (([Float16], Int) -> [Float16])? = nil
  ) async throws -> NativeEnhancerFrame? {
    let plane = restorationSize * restorationSize
    let frameElements = plane * 3
    guard strength > 0,
      restored.count >= offset + frameElements,
      mask.count == plane,
      mask.contains(where: { $0 > 0.5 })
    else { return nil }
    guard offset >= 0, offset.isMultiple(of: frameElements) else {
      throw NativePreviewError.restorer("ROI Distill: invalid centre frame offset")
    }
    let pixels = try distilledEnhancer.enhance(
      restored: temporalInput ?? restored, centre: offset / frameElements, frameIndices: frameIndices)
    let output = NativeEnhancerOutput(
      pixels: mapTemporalOutput?(pixels, DistilledROIEnhancer.outputSide) ?? pixels,
      width: DistilledROIEnhancer.outputSide,
      height: DistilledROIEnhancer.outputSide,
      legacyLowResolution: nil)
    return NativeEnhancerFrame(
      output: output,
      lowResolution: try Self.makeLowResolution(
        output: output, restored: restored, offset: offset, mask: mask, strength: strength),
      strength: strength,
      directReplacement: false
    )
  }

  /// Reconstruct the legacy 256px enhancer result for the existing effect
  /// chain. The high-resolution output is retained separately, and only the
  /// detail that this reduction cannot represent is added at composition.
  private static func makeLowResolution(
    output: NativeEnhancerOutput,
    restored: [Float16],
    offset: Int,
    mask: [Float],
    strength: Float
  ) throws -> [Float16] {
    let plane = restorationSize * restorationSize
    let frameElements = plane * 3
    guard output.width >= restorationSize,
      output.height >= restorationSize,
      output.width.isMultiple(of: restorationSize),
      output.height.isMultiple(of: restorationSize),
      output.pixels.count == output.width * output.height * 3,
      restored.count >= offset + frameElements,
      mask.count == plane
    else {
      throw NativePreviewError.restorer(
        "ROI enhancer output cannot be reduced to the restoration grid"
      )
    }
    let scaleX = output.width / restorationSize
    let scaleY = output.height / restorationSize
    let divisor = Float(scaleX * scaleY)
    let outputPlane = output.width * output.height
    let reduced: [Float]
    if let legacy = output.legacyLowResolution,
      legacy.count == frameElements
    {
      // Core ML historically used this exact Core Image reduction before
      // applying manual effects. Keep it while the native-size output is used
      // only for the added high-frequency residual.
      reduced = legacy.map(Float.init)
    } else {
      var areaReduced = [Float](repeating: 0, count: frameElements)
      for channel in 0..<3 {
        let sourceOffset = channel * outputPlane
        let destinationOffset = channel * plane
        for y in 0..<restorationSize {
          for x in 0..<restorationSize {
            var sum: Float = 0
            for subY in 0..<scaleY {
              let sourceY = y * scaleY + subY
              let row = sourceOffset + sourceY * output.width + x * scaleX
              for subX in 0..<scaleX {
                let value = max(
                  0,
                  min(1, Float(output.pixels[row + subX]))
                )
                // Keep the established uint8 image-model contract for the
                // low-resolution path used by existing effect settings.
                sum += Float(Int((value * 255).rounded())) / 255
              }
            }
            areaReduced[destinationOffset + y * restorationSize + x] =
              sum / divisor
          }
        }
      }
      reduced = areaReduced
    }
    var result = Array(restored[offset..<(offset + frameElements)])
    for channel in 0..<3 {
      let channelOffset = channel * plane
      for pixel in 0..<plane where mask[pixel] > 0.5 {
        let destination = channelOffset + pixel
        let base = Float(result[destination])
        result[destination] = Float16(
          max(
            0,
            min(
              1,
              base + (reduced[destination] - base) * strength
            )
          )
        )
      }
    }
    return result
  }
}

private struct NativeRestoreEffects {
  let sharpen: Float
  let detail: Float
  let texture: Float
  let smoothing: Float
  let upscale: Int

  var isEnabled: Bool {
    sharpen > 0 || detail > 0 || texture > 0 || smoothing > 0 || upscale > 1
  }
}

/// Native counterpart of Python's Scene -> Clip -> restore -> unpad ->
/// per-frame resize -> create_blend_mask -> full-frame composite path.
///
/// There is deliberately no one-square-per-window shortcut here. Each
/// tracked frame keeps its own crop while the whole scene shares only the two
/// resize scale factors, exactly like ``MosaicDetector.Clip``.
private final class NativeFrameProcessor: @unchecked Sendable {
  private let outputPool: CVPixelBufferPool
  private let outputAllocationAttributes: CFDictionary
  private let outputBufferLimit: Int
  /// Frames the next clip repeats from the one before (the export's temporal overlap).
  private let clipOverlap: Int
  private let sourceWidth: Int
  private let sourceHeight: Int
  private let restorer: any NativeRestoring
  private let roiEnhancer: NativeROIEnhancer?
  private let swiftVR: SwiftVRSceneEnhancer?
  private let roiRefiner: ROIRefineSceneEnhancer?
  private let roiExpertMode: Bool
  private let blendFeather: Float
  private let restoreMaskOnly: Bool
  private let labelFieldMode: Bool
  private let effects: NativeRestoreEffects
  private let detectionEmptyLookahead: Int
  // Crossfade frames use the same un-managed BGRA values as the rest of the
  // native pipeline. Keep this GPU context, but bound every CIImage/filter
  // lifetime with an autorelease pool in crossfade().
  private let crossfadeContext = CIContext(options: [
    .workingColorSpace: NSNull(),
    .outputColorSpace: NSNull(),
    .cacheIntermediates: false,
  ])
  private(set) var lastRestoredSceneCount = 0
  private(set) var preparationSeconds = 0.0
  private(set) var restorationSeconds = 0.0
  private(set) var compositionSeconds = 0.0
  private var maskSamplingCache:
    [NativeMaskSamplingKey: (x: NativeSamplingAxis, y: NativeSamplingAxis)] = [:]

  init(
    width: Int,
    height: Int,
    restorer: any NativeRestoring,
    roiEnhancer: NativeROIEnhancer?,
    swiftVR: SwiftVRSceneEnhancer?,
    roiRefiner: ROIRefineSceneEnhancer? = nil,
    roiExpertMode: Bool,
    blendFeather: Float,
    restoreMaskOnly: Bool,
    labelFieldMode: Bool = false,
    effects: NativeRestoreEffects,
    outputBufferLimit: Int,
    detectionEmptyLookahead: Int,
    clipOverlap: Int = 0
  ) throws {
    self.clipOverlap = max(0, clipOverlap)
    sourceWidth = width
    sourceHeight = height
    self.restorer = restorer
    self.roiEnhancer = roiEnhancer
    self.swiftVR = swiftVR
    self.roiRefiner = roiRefiner
    self.roiExpertMode = roiExpertMode
    self.blendFeather = max(0, blendFeather)
    self.restoreMaskOnly = restoreMaskOnly
    self.labelFieldMode = labelFieldMode
    self.effects = effects
    self.outputBufferLimit = max(16, outputBufferLimit)
    outputAllocationAttributes = [
      kCVPixelBufferPoolAllocationThresholdKey as String:
        max(16, outputBufferLimit)
    ] as CFDictionary
    self.detectionEmptyLookahead = max(0, detectionEmptyLookahead)
    outputPool = try Self.makePool(width: width, height: height)
  }

  deinit {
    CVPixelBufferPoolFlush(outputPool, .excessBuffers)
  }

  /// The normal path is a single CoreVideo allocation call. Waiting only
  /// begins after the pool reaches the pipeline-derived live-buffer ceiling,
  /// replacing swap-producing growth with backpressure without taxing normal
  /// throughput.
  private func allocateOutputBuffer(context: String) throws -> CVPixelBuffer {
    let deadline = Date().addingTimeInterval(60)
    while true {
      var output: CVPixelBuffer?
      let status = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
        kCFAllocatorDefault,
        outputPool,
        outputAllocationAttributes,
        &output
      )
      if status == kCVReturnSuccess, let output {
        return output
      }
      guard status == kCVReturnWouldExceedAllocationThreshold else {
        throw NativePreviewError.pixelBuffer(
          "\(context) allocation returned \(status)"
        )
      }
      // Only unused buffers are released; buffers owned by the encoder,
      // current batch or crossfade tail remain valid.
      CVPixelBufferPoolFlush(outputPool, .excessBuffers)
      guard Date() < deadline else {
        throw NativePreviewError.pixelBuffer(
          "\(context) waited 60 seconds for the \(outputBufferLimit)-buffer pool"
        )
      }
      Thread.sleep(forTimeInterval: 0.001)
    }
  }

  private static func makePool(width: Int, height: Int) throws
    -> CVPixelBufferPool
  {
    let attributes: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String:
        Int(kCVPixelFormatType_32BGRA),
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
      kCVPixelBufferMetalCompatibilityKey as String: true,
      kCVPixelBufferIOSurfacePropertiesKey as String: [:],
    ]
    var pool: CVPixelBufferPool?
    let status = CVPixelBufferPoolCreate(
      kCFAllocatorDefault,
      nil,
      attributes as CFDictionary,
      &pool
    )
    guard status == kCVReturnSuccess, let pool else {
      throw NativePreviewError.pixelBuffer("pool creation returned \(status)")
    }
    return pool
  }

  /// Mosaic blocks a scene's box must cover to be restored (MIOH_TINY_MOSAIC_BLOCKS; 0 keeps every size).
  private static let tinyMosaicBlocks: Float = {
    let value = ProcessInfo.processInfo.environment["MIOH_TINY_MOSAIC_BLOCKS"].flatMap(Float.init) ?? 3
    return max(0, min(16, value))
  }()

  /// Scenes the detector produced from something that is not a mosaic are not restored, so they neither paste a
  /// BasicVSR++ patch into a clean picture nor cost a ROI Refine scene. Measured on a 10-minute stretch without
  /// mosaics (28 false scenes) and a stretch with real ones (9 scenes), these three rules removed 87% of the false
  /// detected frames and kept 689 of 691 real ones:
  /// - one frame long, with no detection at all in the frames before and after (frames at the batch edges are
  ///   kept: their neighbour may be in the next batch);
  /// - never reaching confidence 0.5 (false scenes peaked around 0.3, real ones at 0.6-0.96);
  /// - small, in a corner and not moving: a studio logo or watermark (a real mosaic moves with its subject).
  /// A fourth rule drops what is only one or two mosaic blocks across, brief, alone and not confidently detected, the
  /// size of a false hit on a single square.
  /// A fifth drops short scenes standing alone: false ones came minutes apart at 5-43 frames, while a real mosaic came
  /// in an unbroken run. A scene reaching the batch's end is kept, since it may go on in the next batch.
  private static func droppingFalseDetectionScenes(
    _ scenes: [NativeScene], detected: [DetectedFrame], blockSize: Int?, precededByScenes: Bool, dropsLoneScenes: Bool
  ) -> [NativeScene] {
    guard let first = detected.first else { return scenes }
    let width = Float(CVPixelBufferGetWidth(first.frame.pixelBuffer))
    let height = Float(CVPixelBufferGetHeight(first.frame.pixelBuffer))
    func empty(_ index: Int) -> Bool? {
      detected.indices.contains(index) ? detected[index].detections.isEmpty : nil
    }
    /// Highest confidence among the frame's detections that overlap this scene's box.
    func confidence(_ frame: NativeSceneFrame) -> Float {
      guard detected.indices.contains(frame.batchIndex) else { return 1 }
      let box = frame.box
      return detected[frame.batchIndex].detections.filter {
        $0.left <= box.right && $0.right >= box.left && $0.top <= box.bottom && $0.bottom >= box.top
      }.map(\.confidence).max() ?? 0
    }
    func cornerLogo(_ scene: NativeScene) -> Bool {
      let boxes = scene.frames.map(\.box)
      guard let left = boxes.map(\.left).min(), let right = boxes.map(\.right).max(),
        let top = boxes.map(\.top).min(), let bottom = boxes.map(\.bottom).max()
      else { return false }
      let nearSide = Float(left) < 0.1 * width || Float(right) > 0.9 * width
      let nearEnd = Float(top) < 0.1 * height || Float(bottom) > 0.9 * height
      let sizes = boxes.map { Float(max($0.width, $0.height)) }.sorted()
      let small = sizes[sizes.count / 2] < 0.15 * height
      let xs = boxes.map { Float($0.left + $0.right) / 2 }, ys = boxes.map { Float($0.top + $0.bottom) / 2 }
      let still = max(xs.max()! - xs.min()!, ys.max()! - ys.min()!) <= 0.01 * width
      return nearSide && nearEnd && small && still
    }
    var isolated = 0, weak = 0, logos = 0, tiny = 0, loneScenes = 0
    func report(_ scene: NativeScene, _ reason: String) {
      guard let first = scene.frames.first else { return }
      let boxes = scene.frames.map { $0.box.width * $0.box.height }.sorted()
      let middle = scene.frames[scene.frames.count / 2].box
      let seconds = Double(first.ptsNanoseconds) / 1_000_000_000
      FileHandle.standardError.write(Data(String(
        format: "Detection: dropped %.2fs %d frames, box %dx%d (median area %d), confidence %.2f: %@\n",
        seconds, scene.frames.count, middle.width, middle.height, boxes[boxes.count / 2],
        scene.frames.map(confidence).max() ?? 0, reason).utf8))
    }
    let candidates = scenes.filter { scene in
      if scene.frames.count == 1, let index = scene.frames.first?.batchIndex,
        empty(index - 1) == true, empty(index + 1) == true
      {
        isolated += 1
        report(scene, "isolated")
        return false
      }
      if (scene.frames.map(confidence).max() ?? 0) < 0.5 {
        weak += 1
        report(scene, "low confidence")
        return false
      }
      if cornerLogo(scene) {
        logos += 1
        report(scene, "still corner")
        return false
      }
      return true
    }
    let lastIndex = detected.count - 1
    let kept = !dropsLoneScenes ? candidates : candidates.filter { scene in
      let alone = !precededByScenes && candidates.count == 1
      // a real mosaic can show a small box too, beside others or with a confident detection
      if alone, scene.frames.count < ROIRefineMosaicBlock.shortSceneFrames,
        (scene.frames.map(confidence).max() ?? 0) < ROIRefineMosaicBlock.confidentDetection,
        ROIRefineMosaicBlock.isTiny(
          boxAreas: scene.frames.map { $0.box.width * $0.box.height },
          block: blockSize ?? ROIRefineMosaicBlock.typicalBlock(frameHeight: Int(height)),
          blocks: tinyMosaicBlocks)
      {
        tiny += 1
        report(scene, "tiny")
        return false
      }
      let lone = alone && scene.frames.last.map { $0.batchIndex < lastIndex } == true
      guard ROIRefineMosaicBlock.isLoneShort(frames: scene.frames.count, alone: lone) else { return true }
      loneScenes += 1
      report(scene, "short lone")
      return false
    }
    if isolated + weak + logos + tiny + loneScenes > 0 {
      FileHandle.standardError.write(Data(
        "Detection: ignored \(isolated) isolated one-frame, \(weak) low-confidence (< 0.5), \(logos) still corner (logo), \(tiny) tiny (under \(tinyMosaicBlocks) blocks) and \(loneScenes) short lone scene(s)\n".utf8))
    }
    return kept
  }

  func process(_ detected: [DetectedFrame], skipPrefix: Int = 0)
    async throws -> [CVPixelBuffer] {
    guard !detected.isEmpty else { return [] }
    var outputs = detected.map { $0.frame.pixelBuffer }
    // batch index -> crop boxes ROI Refine redrew there (for the next clip's continuation)
    var roiRefinedBoxes: [Int: [IntBox]] = [:]
    defer {
      if let roiRefiner, roiRefiner.clipContinuationFrames > 0 {
        roiRefineCarry = [:]
        let start = ROIRefineSceneEnhancer.clipCarryStart(clipFrames: detected.count, overlap: clipOverlap)
        for index in start..<detected.count {
          if let boxes = roiRefinedBoxes[index] {
            roiRefineCarry[detected[index].frame.ptsNanoseconds] = (outputs[index], boxes)
          }
        }
      }
    }
    let scenes = Self.droppingFalseDetectionScenes(
      labelFieldMode ? labelFieldScenes(detected) : trackScenes(detected), detected: detected,
      blockSize: ROIRefineMosaicBlock.steadyBlock(history: &roiRefineBlockHistory, measured: nil),
      precededByScenes: previousBatchHadScenes, dropsLoneScenes: roiRefiner != nil && !labelFieldMode)
    previousBatchHadScenes = !scenes.isEmpty
    lastRestoredSceneCount = scenes.count
    // CELF scenes come in their compositing order already: each frame's
    // blend weights depend on which scenes are composited after it.
    let orderedScenes = labelFieldMode ? scenes : scenes.sorted(by: {
      ($0.frames.first?.batchIndex ?? 0) < ($1.frames.first?.batchIndex ?? 0)
    })
    for scene in orderedScenes {
      let (
        restored, originalInput, geometries, masks, compositePlans,
        expertContext, roiRefineBlock, hasNoMosaicGrid
      ) =
        try await restore(scene, outputSkipPrefix: skipPrefix)
      if hasNoMosaicGrid {
        FileHandle.standardError.write(Data(
          "Detection: ignored a \(scene.frames.count)-frame scene with no mosaic grid\n".utf8))
        continue
      }
      let restoredFrameElements =
        3 * restorationSize * restorationSize
      // SwiftVR restores the whole scene temporally. Each 512px (2x) or
      // 1024px (4x) frame is stabilized against its neighbours, then replaces
      // the BasicVSR++ ROI through the direct-replacement path:
      // base + (SwiftVR - base) * strength * mask.
      // A scene whose largest crop fits the 256px restoration grid was
      // restored at native resolution, so SwiftVR has no lost resolution to
      // rebuild (+1.4% detail measured there, the least of any size). Those
      // scenes keep the BasicVSR++ result; in one validation run they were
      // about 48% of the SwiftVR jobs.
      // A confirmed track may be truncated to one frame at a batch edge.
      // It keeps BasicVSR++ instead of starting a 28-frame padded SwiftVR job.
      let largestCropSide = geometries.map {
        max($0.cropBox.width, $0.cropBox.height)
      }.max() ?? 0
      let runsSwiftVR = swiftVR != nil && largestCropSide > restorationSize
        && scene.frames.count > 1
      if swiftVR != nil, !runsSwiftVR {
        let reason = scene.frames.count == 1
          ? "one-frame scene; keep BasicVSR++ without a padded SwiftVR job"
          : "largest crop \(largestCropSide)px <= \(restorationSize)px"
        FileHandle.standardError.write(Data(
          "SwiftVR: skipped a \(scene.frames.count)-frame scene (\(reason))\n".utf8))
      }
      let enhancementStart = Date()
      // ROI Refine redraws the whole scene's ROI at 512px (LTX-2.3 IC-LoRA in a resident server), then each
      // frame replaces the BasicVSR++ ROI through the direct-replacement path, like SwiftVR. A one-frame
      // fragment keeps BasicVSR++.
      if let roiRefiner, scene.frames.count > 1 {
        // Like SwiftVR, the model may see the scene through crop views smoothed over neighbouring frames (the
        // detector crop grows and shrinks by up to ~8% a frame); its output is mapped back to each frame's view.
        var refinerViews = roiRefiner.frameSmoothing > 1
          ? Self.smoothedSwiftVRViews(geometries, window: roiRefiner.frameSmoothing)
          : nil
        if labelFieldMode, let views = refinerViews {
          // CELF crops jump: the redraw must still cover every pixel of each frame's own crop
          refinerViews = ROIEnhancerFrameSmoothing.covering(
            views,
            content: geometries.map {
              (left: $0.padLeft, top: $0.padTop, width: $0.resizedWidth, height: $0.resizedHeight)
            })
        }
        // `directInput` is what the model restores from for the 256px packs and what the refined frames
        // composite over and match: the original crop for direct demosaic, otherwise BasicVSR++.
        let directInput = roiRefiner.usesOriginalInput ? originalInput : restored
        guard let directInput else {
          throw NativePreviewError.restorer(
            "ROI Refine direct demosaic original frame is unavailable"
          )
        }
        let sceneSources = scene.frames.map { detected[$0.batchIndex].frame.pixelBuffer }
        let refinerReframed = refinerViews.map {
          Self.reframeForSwiftVR(directInput, views: $0, geometries: geometries, sources: sceneSources)
        } ?? directInput
        // A structure-guide pack restores from the original mosaic, sampled from the source frame at the canvas
        // resolution through the same (smoothed) view, and takes the BasicVSR++ crop above as its guide.
        let refinerInputSide = roiRefiner.usesStructureGuide ? roiRefiner.structureGuideInputSide : restorationSize
        let refinerInput = roiRefiner.usesStructureGuide
          ? Self.sourceGridView(
            sources: sceneSources, geometries: geometries, views: refinerViews, side: refinerInputSide)
          : refinerReframed
        let refinerGuide = roiRefiner.usesStructureGuide ? refinerReframed : nil
        let modelMasks = geometries.indices.map {
          Self.modelMask(cropMask: masks[$0], geometry: geometries[$0])
        }
        let refinerMasks = refinerViews.map {
          ROIEnhancerFrameSmoothing.reframeMasks(modelMasks, views: $0)
        } ?? modelMasks
        // the 256px crops stretch the scene's largest crop width and height to 256 separately
        let cropWidth = geometries.map(\.cropBox.width).max() ?? 1
        let cropHeight = geometries.map(\.cropBox.height).max() ?? 1
        // The scene's first frames as the previous clip already showed them, sampled like `refinerInput`, when that
        // clip redrew the same place there (crop boxes overlapping by half): the scene carries on from them.
        let carried = roiRefineCarriedFrames(scene: scene, geometries: geometries, detected: detected,
                                             want: roiRefiner.clipContinuationFrames)
        let continuation = carried == 0 ? nil : Self.sourceGridView(
          sources: scene.frames[0..<carried].map { roiRefineCarry[detected[$0.batchIndex].frame.ptsNanoseconds]!.frame },
          geometries: Array(geometries[0..<carried]), views: refinerViews.map { Array($0[0..<carried]) },
          side: refinerInputSide)
        var refinedViews = try await roiRefiner.refine(
          restored: refinerInput, restoredSide: refinerInputSide, structureGuide: refinerGuide, masks: refinerMasks,
          frameCount: scene.frames.count,
          aspect: Double(max(cropWidth, 1)) / Double(max(cropHeight, 1)),
          cropSide: max(cropWidth, cropHeight),
          // the scene's first frame in the video, so overlapping clips draw from the same noise
          noiseOffsetFrames: Int(
            (Double(detected[scene.frames[0].batchIndex].frame.ptsNanoseconds) / 1_000_000_000
              * roiRefiner.framesPerSecond).rounded()),
          continuation: continuation, continuationFrames: carried)
        restorationSeconds += Date().timeIntervalSince(enhancementStart)
        let compositionStart = Date()
        let side = roiRefiner.outputSide(cropSide: max(cropWidth, cropHeight))
        let refinedFrameElements = 3 * side * side
        // Order: ROI Distill is layered while the frames are still in the smoothed crop views the refine saw (so
        // its input does not jump with the detector crop), then the frames go back to each frame's own view, then
        // the stabilization blends neighbours, the Distill detail included.
        // A crop shown at more than 512 px is refined at 512: ROI Distill adds its detail on top (its output minus
        // the refined frame reduced to its 256 input and brought back up).
        // Each stage replaces `refined`, so at most two copies of the scene (~270 MiB each for 180 frames at 512)
        // are alive at once, instead of one per stage until the scene ends.
        let distillCrop = max(cropWidth, cropHeight)
        var refined: [[Float16]]? = refinedViews.map { pixels in
          scene.frames.indices.map { index in
            Array(pixels[(index * refinedFrameElements)..<((index + 1) * refinedFrameElements)])
          }
        }
        refinedViews = nil
        if let frames = refined, side == DistilledROIEnhancer.outputSide,
          distillCrop > roiRefiner.distillMinimumCrop
        {
          refined = nil
          refined = try roiRefiner.layerDistill(frames, frameIndices: scene.frames.map(\.batchIndex))
        }
        if let frames = refined, let refinerViews {
          refined = nil
          refined = frames.indices.map { Self.mapSwiftVRFrameBack(frames[$0], side: side, view: refinerViews[$0]) }
        }
        if let frames = refined, roiRefiner.stabilizationRadius > 1 {
          refined = nil
          refined = frames.indices.map { index in
            let neighbours = max(0, index - roiRefiner.stabilizationRadius)
              ... min(frames.count - 1, index + roiRefiner.stabilizationRadius)
            return Self.stabilizeSwiftVRFrame(
              center: index, frames: neighbours.map { (index: $0, pixels: frames[$0]) },
              restored: directInput, side: side)
          }
        }
        // The refined ROI comes out slightly brighter/darker and shifted in colour, and its generated colour varies
        // from frame to frame. The default (boundary) shifts it toward the original picture just outside the mask,
        // for mosaic-only and BasicVSR++-guided packs alike (unless switched off).
        if let frames = refined, roiRefiner.colourMatch {
          refined = nil
          // luma follows the mosaic only past its block size, so nothing the mosaic cannot know changes. The radius is
          // half a block (a window one block wide): a whole block's radius mixed in the shift of the moving hand
          // two blocks away and shifted the colour of stationary surroundings from frame to frame.
          let blockCells = roiRefineBlock.map {
            max(3, Int((Float($0) * Float(restorationSize) / Float(max(cropWidth, cropHeight, 1)) / 2).rounded()))
          }
          // boundary also when BasicVSR++ ran: the per-place match pulled each frame's luma to the mosaic half a block
          // at a time and its chroma to BasicVSR++ 4 px at a time, so faint bands of shade followed the mosaic rows
          // and flickered with them (v15 BasicVSR++-guided pack)
          let boundaryMode = Self.roiRefineColourMode == "boundary"
          // global also when BasicVSR++ ran: the per-place match took each place's luma from the mosaic itself, whose
          // blocks sit still on the screen while the restored picture moves underneath them.
          let globalMode = Self.roiRefineColourMode == "global"
          let measured = frames.indices.map { index -> [[Float]]? in
            if globalMode {
              return ROIRefineRestorationColour.globalShift(
                frames[index], mosaic: directInput, center: index, mask: modelMasks[index],
                grid: restorationSize, side: side, fade: blockCells.map { 2 * $0 } ?? 8)
            }
            if boundaryMode {
              let geometry = geometries[index]
              let block = blockCells.map { 2 * $0 } ?? 8
              return ROIRefineRestorationColour.boundaryShift(
                frames[index],
                original: Self.sourceGridView(
                  sources: [sceneSources[index]], geometries: [geometry], views: nil, side: restorationSize),
                mask: modelMasks[index],
                valid: (geometry.padLeft, geometry.padTop, geometry.resizedWidth, geometry.resizedHeight),
                grid: restorationSize, side: side, ring: block, radius: 2 * block, gap: block / 2)
            }
            return ROIRefineRestorationColour.shift(
              frames[index], restored: directInput, center: index, grid: restorationSize, side: side,
              lumaReference: blockCells == nil ? nil : Self.sourceGridView(
                sources: [sceneSources[index]], geometries: [geometries[index]], views: nil, side: restorationSize),
              lumaReferenceRadius: blockCells ?? ROIRefineRestorationColour.lumaRadius,
              chromaBlurRadius: roiRefiner.guideIsMosaic ? (blockCells ?? ROIRefineRestorationColour.lumaRadius)
                : ROIRefineRestorationColour.chromaRadius)
          }
          // the boundary shift comes from one frame's ring: a ring that caught a moving outline gave one or two frames a
          // far larger shift, and the mosaic's area went dark for a frame
          let shifts = boundaryMode
            ? ROIRefineRestorationColour.temporalMedian(measured, radius: Self.roiRefineColourMedianFrames) : measured
          // the mosaic's block means jump from frame to frame: the shift follows their average over about a second
          var averaged = ROIRefineRestorationColour.temporallyAveraged(
            shifts, radius: roiRefiner.guideIsMosaic && !globalMode ? Self.roiRefineColourFrames : 0)
          if globalMode {
            // one value per frame: average the values over ~1 s, then lay each on its own frame's mask
            let fade = blockCells.map { 2 * $0 } ?? 8
            let values = shifts.indices.map { index -> [[Float]]? in
              guard let field = shifts[index] else { return nil }
              let reach = ROIRefineRestorationColour.maskReach(modelMasks[index], grid: restorationSize, fade: fade)
              guard let peak = reach.indices.max(by: { reach[$0] < reach[$1] }), reach[peak] > 0 else { return nil }
              return field.map { [$0[peak] / reach[peak]] }
            }
            let smoothed = ROIRefineRestorationColour.temporallyAveraged(values, radius: Self.roiRefineColourFrames)
            averaged = shifts.indices.map { index in
              guard let value = smoothed[index] else { return nil }
              let reach = ROIRefineRestorationColour.maskReach(modelMasks[index], grid: restorationSize, fade: fade)
              return value.map { channel in reach.map { $0 * channel[0] } }
            }
          }
          refined = frames.indices.map { index in
            averaged[index].map {
              ROIRefineRestorationColour.apply($0, to: frames[index], grid: restorationSize, side: side)
            } ?? frames[index]
          }
        }
        // The generated detail varies a little from frame to frame. Like ROI Distill, the Apple temporal noise
        // filter runs on the composited frames (native coordinates, one session per contiguous run) and is
        // written back only inside the enhancer mask.
        let filterRuns = refined != nil && roiRefiner.temporalFilter > 0
          ? try ROIEnhancerTemporalWindow.contiguousRuns(frameIndices: scene.frames.map(\.batchIndex))
          : []
        var filters: [(run: Range<Int>, filter: SwiftVRTemporalNoiseFilter, region: IntBox)] = []
        for run in filterRuns where run.count > 1 {
          if let region = Self.roiDistillFilterRegion(
            Array(geometries[run]), frame: outputs[scene.frames[run.lowerBound].batchIndex])
          {
            filters.append((run, try SwiftVRTemporalNoiseFilter(
              width: region.width, height: region.height, strength: roiRefiner.temporalFilter), region))
          }
        }
        func applyFilter(_ entry: (run: Range<Int>, filter: SwiftVRTemporalNoiseFilter, region: IntBox), _ ready: Int)
          async throws
        {
          try await applySwiftVRFilter(
            entry.filter, index: ready, region: entry.region,
            into: outputs[scene.frames[ready].batchIndex],
            geometry: geometries[ready], hardMask: masks[ready],
            exclusiveWeights: compositePlans[ready].blendMask,
            featherFraction: 0, restrictToEnhancerMask: true)
        }
        for index in scene.frames.indices {
          let offset = index * restoredFrameElements
          let restoredBase = Array(restored[offset..<(offset + restoredFrameElements)])
          let directBase = Array(directInput[offset..<(offset + restoredFrameElements)])
          let base = roiRefiner.usesOriginalInput ? directBase : restoredBase
          let enhancedFrame = refined.map { pixels in
            NativeEnhancerFrame(
              output: NativeEnhancerOutput(
                pixels: pixels[index],
                width: side,
                height: side,
                legacyLowResolution: nil
              ),
              lowResolution: base,
              strength: roiRefiner.strength,
              directReplacement: true,
              featherFraction: 0.10,  // wider than the 0.04 default: hides what remains of the edge step
              coversCompositeBlend: Self.roiRefineCoversCompositeBlend
            )
          }
          let frameIndex = scene.frames[index].batchIndex
          outputs[frameIndex] = try composite(
            source: outputs[frameIndex],
            restored: base,
            enhancerBase: enhancedFrame == nil ? nil : base,
            restorationBase: enhancedFrame == nil ? nil : base,
            restoredOffset: 0,
            geometry: geometries[index],
            hardMask: masks[index],
            plan: compositePlans[index],
            enhancedFrame: enhancedFrame,
            expertContext: expertContext,
            expertFrameIndex: index
          )
          if let entry = filters.first(where: { $0.run.contains(index) }) {
            try entry.filter.add(
              index, from: outputs[frameIndex], left: entry.region.left, top: entry.region.top,
              presentationTimeStamp: CMTime(
                value: detected[frameIndex].frame.ptsNanoseconds, timescale: 1_000_000_000))
            let ready = index - entry.filter.nextCount
            if ready >= entry.run.lowerBound { try await applyFilter(entry, ready) }
            if index == entry.run.upperBound - 1 {
              for tail in max(entry.run.lowerBound, index - entry.filter.nextCount + 1)...index {
                try await applyFilter(entry, tail)
              }
            }
          }
        }
        // The redraw can come out a few levels darker than the picture around the mosaic. After everything else has
        // been written, the error measured on the paste's outer block (real picture) is taken off the paste
        // (MIOH_ROI_REFINE_RIM_COLOUR=0 to compare).
        if refined != nil, roiRefiner.guideIsMosaic, Self.roiRefineRimColour, Self.roiRefineMaskGrowthBlocks > 0,
          let block = roiRefineBlock
        {
          for index in scene.frames.indices {
            Self.correctPasteColour(
              outputs[scene.frames[index].batchIndex], source: sceneSources[index], crop: geometries[index].cropBox,
              mask: masks[index], alpha: compositePlans[index].blendMask, rim: block)
          }
        }
        if refined != nil {
          for index in scene.frames.indices {
            roiRefinedBoxes[scene.frames[index].batchIndex, default: []].append(geometries[index].cropBox)
          }
        }
        compositionSeconds += Date().timeIntervalSince(compositionStart)
        continue
      }
      // SwiftVR sees each frame through a view that moves with the detector
      // crop, which grows and shrinks by up to ~8% a frame. SwiftVR redraws
      // its added outlines at every shift, so they looked thicker and
      // thinner from frame to frame. With frame smoothing, SwiftVR gets the
      // same BasicVSR++ result through a view whose placement is averaged
      // over the surrounding frames, and its output is mapped back to each
      // frame's own view before compositing.
      let swiftVRViews = runsSwiftVR && (swiftVR?.frameSmoothing ?? 0) > 1
        ? Self.smoothedSwiftVRViews(geometries, window: swiftVR?.frameSmoothing ?? 0)
        : nil
      if runsSwiftVR, let swiftVR, let sceneOutput = try await swiftVR.enhance(
        restored: swiftVRViews.map {
          Self.reframeForSwiftVR(
            restored, views: $0, geometries: geometries,
            sources: scene.frames.map { detected[$0.batchIndex].frame.pixelBuffer })
        } ?? restored,
        frameCount: scene.frames.count)
      {
        // SwiftVR keeps producing frames while earlier ones are composited.
        // A frame is composited once the frames within the stabilization
        // radius after it exist, and only the frames within that radius are
        // held.
        defer { sceneOutput.cancel() }
        // The temporal noise filter runs on the composited frames, within
        // one rectangle around every crop of the scene, and is written back
        // only where SwiftVR was blended in. Filtering SwiftVR's own 512 or
        // 1024 px frames instead cut the 4x flicker increase only from
        // +19.5% to +13.9%: composition resamples them into a crop whose
        // size and position change every frame.
        let filterRegion = swiftVR.temporalFilter > 0
          ? Self.swiftVRFilterRegion(geometries, frame: outputs[scene.frames[0].batchIndex])
          : nil
        let filter = try filterRegion.map {
          try SwiftVRTemporalNoiseFilter(
            width: $0.width, height: $0.height, strength: swiftVR.temporalFilter)
        }
        if swiftVR.temporalFilter > 0 {
          FileHandle.standardError.write(Data((filterRegion.map {
            "SwiftVR: temporal noise filter over \($0.width)x\($0.height) for \(scene.frames.count) frames\n"
          } ?? "SwiftVR: no temporal noise filter region for \(scene.frames.count) frames\n").utf8))
        }
        let lookahead = filter?.nextCount ?? 0
        var filterInputs = Set<Int>()
        var waitingSeconds = 0.0
        let compositionStart = Date()
        var window: [Int: [Float16]] = [:]
        for index in scene.frames.indices {
          let offset = index * restoredFrameElements
          let base = Array(restored[offset..<(offset + restoredFrameElements)])
          let radius = swiftVR.stabilizationRadius
          let neighbours = max(0, index - radius)...min(scene.frames.count - 1, index + radius)
          window = window.filter { neighbours.contains($0.key) }
          sceneOutput.discard(before: neighbours.lowerBound)
          let waitStart = Date()
          for neighbour in neighbours where window[neighbour] == nil {
            window[neighbour] = try await sceneOutput.frame(neighbour).map { pixels in
              swiftVRViews.map {
                Self.mapSwiftVRFrameBack(pixels, side: sceneOutput.side, view: $0[neighbour])
              } ?? pixels
            }
          }
          waitingSeconds += Date().timeIntervalSince(waitStart)
          // Frames SwiftVR did not produce because the export is stopping
          // keep the BasicVSR++ result.
          let enhancedFrame: NativeEnhancerFrame?
          if window[index] != nil {
            let available = neighbours.filter { window[$0] != nil }
            let stabilized = Self.matchSwiftVRColour(
              Self.stabilizeSwiftVRFrame(
                center: index,
                frames: available.map { (index: $0, pixels: window[$0]!) },
                restored: restored,
                side: sceneOutput.side
              ),
              restored: restored,
              center: index,
              side: sceneOutput.side
            )
            enhancedFrame = NativeEnhancerFrame(
              output: NativeEnhancerOutput(
                pixels: stabilized,
                width: sceneOutput.side,
                height: sceneOutput.side,
                legacyLowResolution: nil
              ),
              lowResolution: base,
              strength: swiftVR.strength,
              directReplacement: true,
              featherFraction: 0.04
            )
          } else {
            enhancedFrame = nil
          }
          let frameIndex = scene.frames[index].batchIndex
          outputs[frameIndex] = try composite(
            source: outputs[frameIndex],
            restored: base,
            enhancerBase: enhancedFrame == nil ? nil : base,
            restorationBase: enhancedFrame == nil ? nil : base,
            restoredOffset: 0,
            geometry: geometries[index],
            hardMask: masks[index],
            plan: compositePlans[index],
            enhancedFrame: enhancedFrame,
            expertContext: expertContext,
            expertFrameIndex: index
          )
          if let filter, let filterRegion {
            if enhancedFrame != nil {
              try filter.add(
                index, from: outputs[frameIndex],
                left: filterRegion.left, top: filterRegion.top)
              filterInputs.insert(index)
            }
            let ready = index - lookahead
            if ready >= 0, filterInputs.contains(ready) {
              try await applySwiftVRFilter(
                filter, index: ready, region: filterRegion,
                into: outputs[scene.frames[ready].batchIndex],
                geometry: geometries[ready], hardMask: masks[ready],
                exclusiveWeights: labelFieldMode ? compositePlans[ready].blendMask : nil)
            }
          }
        }
        if let filter, let filterRegion {
          for ready in max(0, scene.frames.count - lookahead)..<scene.frames.count
          where filterInputs.contains(ready) {
            try await applySwiftVRFilter(
              filter, index: ready, region: filterRegion,
              into: outputs[scene.frames[ready].batchIndex],
              geometry: geometries[ready], hardMask: masks[ready],
              exclusiveWeights: labelFieldMode ? compositePlans[ready].blendMask : nil)
          }
        }
        // Time spent waiting for SwiftVR counts as restoration.
        restorationSeconds += compositionStart.timeIntervalSince(enhancementStart)
          + waitingSeconds
        compositionSeconds += Date().timeIntervalSince(compositionStart) - waitingSeconds
        continue
      }
      if let roiEnhancer {
        guard let originalInput else {
          throw NativePreviewError.restorer(
            "ROI enhancer original frame is unavailable"
          )
        }
        // Keep only one 512/1024 enhancer frame alive at a time. The final
        // compositor samples only native ROI pixels, so there is no full-size
        // high-resolution residual pass and memory does not scale with scene
        // length.
        let enhancerFrameIndices = scene.frames.map(\.batchIndex)
        let enhancerViews = roiEnhancer.frameSmoothing > 1
          ? Self.smoothedSwiftVRViews(
              geometries, window: roiEnhancer.frameSmoothing, frameIndices: enhancerFrameIndices)
          : nil
        let smoothedInput = enhancerViews.map {
          Self.reframeForSwiftVR(
            restored, views: $0, geometries: geometries,
            sources: scene.frames.map { detected[$0.batchIndex].frame.pixelBuffer },
            preserveIdentity: true)
        }
        // Filter native composited coordinates, not the moving 512px model
        // grid. One session per contiguous run/object; no fabricated context
        // or bridging detection gaps. The filter retains only its neighbours.
        let filterRuns = try ROIEnhancerTemporalWindow.contiguousRuns(
          frameIndices: enhancerFrameIndices)
        for filterRun in filterRuns {
          let filterRegion = roiEnhancer.temporalFilter > 0 && filterRun.count > 1
            ? Self.roiDistillFilterRegion(
                Array(geometries[filterRun]), frame: outputs[scene.frames[filterRun.lowerBound].batchIndex])
            : nil
          let filter = try filterRegion.map {
            try SwiftVRTemporalNoiseFilter(
              width: $0.width, height: $0.height, strength: roiEnhancer.temporalFilter)
          }
          let lookahead = filter?.nextCount ?? 0
          var filterInputs = Set<Int>()
          for index in filterRun {
            let offset = index * restoredFrameElements
            let restorationBase = Array(
              restored[offset..<(offset + restoredFrameElements)]
            )
            let originalFrame = Array(
              originalInput[offset..<(offset + restoredFrameElements)]
            )
            let enhancementStart = Date()
            let modelMask = Self.modelMask(
              cropMask: masks[index],
              geometry: geometries[index]
            )
            let enhancedFrame = try await roiEnhancer.enhanceFrame(
              restored: restored,
              offset: offset,
              mask: modelMask,
              frameIndices: enhancerFrameIndices,
              temporalInput: smoothedInput,
              mapTemporalOutput: enhancerViews.map { views in
                { pixels, side in
                  ROIEnhancerFrameSmoothing.mapResidualBack(
                    pixels, side: side, original: restored, smoothed: smoothedInput!,
                    offset: offset, view: views[index], mask: nil)
                }
              }
            )
            restorationSeconds += Date().timeIntervalSince(enhancementStart)
            let lowEnhanced = enhancedFrame?.lowResolution ?? restorationBase
            let lowOutput = effects.isEnabled
              ? Self.applyRestoreEffects(
                restored: lowEnhanced,
                original: originalFrame,
                geometries: [geometries[index]],
                cropMasks: [masks[index]],
                effects: effects
              )
              : lowEnhanced

            let compositionStart = Date()
            let frameIndex = scene.frames[index].batchIndex
            outputs[frameIndex] = try composite(
              source: outputs[frameIndex],
              restored: lowOutput,
              enhancerBase: enhancedFrame?.lowResolution,
              restorationBase: enhancedFrame == nil ? nil : restorationBase,
              restoredOffset: 0,
              geometry: geometries[index],
              hardMask: masks[index],
              plan: compositePlans[index],
              enhancedFrame: enhancedFrame,
              expertContext: expertContext,
              expertFrameIndex: index
            )
            if let filter, let filterRegion {
              if enhancedFrame != nil {
                try filter.add(index, from: outputs[frameIndex],
                  left: filterRegion.left, top: filterRegion.top,
                  presentationTimeStamp: CMTime(
                    value: detected[frameIndex].frame.ptsNanoseconds, timescale: 1_000_000_000))
                filterInputs.insert(index)
              }
              let ready = index - lookahead
              if ready >= filterRun.lowerBound, filterInputs.contains(ready) {
                try await applySwiftVRFilter(
                  filter, index: ready, region: filterRegion,
                  into: outputs[scene.frames[ready].batchIndex],
                  geometry: geometries[ready], hardMask: masks[ready],
                  exclusiveWeights: compositePlans[ready].blendMask,
                  featherFraction: 0, restrictToEnhancerMask: true)
              }
            }
            compositionSeconds += Date().timeIntervalSince(compositionStart)
          }
          if let filter, let filterRegion {
            let flushStart = Date()
            for ready in max(filterRun.lowerBound, filterRun.upperBound - lookahead)..<filterRun.upperBound
            where filterInputs.contains(ready) {
              try await applySwiftVRFilter(
                filter, index: ready, region: filterRegion,
                into: outputs[scene.frames[ready].batchIndex],
                geometry: geometries[ready], hardMask: masks[ready],
                exclusiveWeights: compositePlans[ready].blendMask,
                featherFraction: 0, restrictToEnhancerMask: true)
            }
            compositionSeconds += Date().timeIntervalSince(flushStart)
          }
        }
        continue
      }

      let compositionStart = Date()
      var composed = Array<CVPixelBuffer?>(
        repeating: nil,
        count: scene.frames.count
      )
      // CVPixelBufferPoolCreatePixelBufferWithAuxAttributes initializes
      // IOSurface tracking internally. Running that path from many
      // dispatch_apply workers can trip libdispatch's inactive-object guard
      // under long 1080p cluster jobs, so keep final pixel-buffer allocation
      // and composition serialized.
      for index in scene.frames.indices {
        composed[index] = try composite(
          source: outputs[scene.frames[index].batchIndex],
          restored: restored,
          enhancerBase: nil,
          restorationBase: nil,
          restoredOffset: index * restoredFrameElements,
          geometry: geometries[index],
          hardMask: masks[index],
          plan: compositePlans[index],
          enhancedFrame: nil,
          expertContext: expertContext,
          expertFrameIndex: index
        )
      }
      for index in scene.frames.indices {
        let frameIndex = scene.frames[index].batchIndex
        guard let frame = composed[index] else {
          throw NativePreviewError.pixelBuffer(
            "composition produced no frame at index \(index)"
          )
        }
        outputs[frameIndex] = frame
      }
      compositionSeconds += Date().timeIntervalSince(compositionStart)
    }
    return outputs
  }

  func crossfade(
    earlier: CVPixelBuffer,
    later: CVPixelBuffer,
    laterWeight: Float
  ) throws -> CVPixelBuffer {
    guard CVPixelBufferGetWidth(earlier) == CVPixelBufferGetWidth(later),
      CVPixelBufferGetHeight(earlier) == CVPixelBufferGetHeight(later)
    else {
      throw NativePreviewError.pixelBuffer(
        "crossfade input dimensions do not match"
      )
    }
    // Overlap frames that no scene touched in either batch are literally the
    // same decoded buffer. Blending one with itself can only lose fidelity,
    // so hand it straight back.
    if earlier === later {
      return earlier
    }
    let output = try allocateOutputBuffer(context: "crossfade")
    try autoreleasepool {
      guard let filter = CIFilter(name: "CIDissolveTransition") else {
        throw NativePreviewError.pixelBuffer(
          "CIDissolveTransition is unavailable"
        )
      }
      let extent = CGRect(
        x: 0,
        y: 0,
        width: CVPixelBufferGetWidth(earlier),
        height: CVPixelBufferGetHeight(earlier)
      )
      let earlierImage = CIImage(cvPixelBuffer: earlier)
      let laterImage = CIImage(cvPixelBuffer: later)
      filter.setValue(earlierImage, forKey: kCIInputImageKey)
      filter.setValue(laterImage, forKey: kCIInputTargetImageKey)
      filter.setValue(
        max(0, min(1, laterWeight)),
        forKey: kCIInputTimeKey
      )
      guard let image = filter.outputImage?.cropped(to: extent) else {
        throw NativePreviewError.pixelBuffer(
          "crossfade filter produced no image"
        )
      }
      crossfadeContext.render(image, to: output)
    }
    CVBufferPropagateAttachments(earlier, output)
    return output
  }

  /// Tracks every detection as its own scene and restores each separately.
  /// A scene takes at most one detection per frame, so mosaics that touch or
  /// overlap (several meeting in one place) are no longer merged into one
  /// union crop restored at a coarser scale. Each detection joins the scene,
  /// not yet taken in this frame, whose last box it overlaps most (IoU)
  /// within the empty-lookahead gap; the rest start new scenes.
  /// Where mosaics overlap, the detector sometimes adds one large box around
  /// mosaics that smaller detections already cover, on some frames only.
  /// Restored separately, that coarse scene painted over the fine ones on
  /// those frames and the detail level wobbled (0% of isolated frames,
  /// 13.5% where an overlapping box came and went in one validation). A detection
  /// whose mosaic lies mostly inside the other detections' boxes adds
  /// nothing, so it is dropped. Larger detections are judged first, against
  /// the ones still kept, so one of two duplicates always survives.
  private func droppingCoveredDetections(_ detections: [Detection]) -> [Detection] {
    guard detections.count > 1 else { return detections }
    func box(_ detection: Detection) -> IntBox {
      IntBox(
        left: detection.left,
        top: detection.top,
        right: detection.right,
        bottom: detection.bottom
      )
    }
    var kept = Array(repeating: true, count: detections.count)
    for index in detections.indices.sorted(by: {
      detections[$0].area > detections[$1].area
    }) {
      // A much larger box around it is a merge, not a duplicate: the small
      // detection stays, so its mosaic keeps its own scale.
      let others = detections.indices
        .filter {
          $0 != index && kept[$0]
            && Float(detections[$0].area) <= 1.5 * Float(detections[index].area)
        }
        .map { box(detections[$0]) }
      if isCovered(detections[index], by: others) {
        kept[index] = false
      }
    }
    return detections.indices.filter { kept[$0] }.map { detections[$0] }
  }

  /// Whether a detection's mosaic lies mostly (85%) inside the given boxes.
  private func isCovered(_ detection: Detection, by others: [IntBox]) -> Bool {
    guard !others.isEmpty, detection.maskWidth > 0, detection.maskHeight > 0,
      detection.detectorMask.count == detection.maskWidth * detection.maskHeight
    else { return false }
    let axes = maskSamplingAxes(for: detection)
    var mosaic = 0
    var covered = 0
    let step = 4
    for y in stride(
      from: max(0, detection.top), through: min(sourceHeight - 1, detection.bottom),
      by: step)
    {
      let row = axes.y.lower[y] * detection.maskWidth
      for x in stride(
        from: max(0, detection.left), through: min(sourceWidth - 1, detection.right),
        by: step)
      where detection.detectorMask[row + axes.x.lower[x]] > detection.maskThreshold {
        mosaic += 1
        if others.contains(where: {
          x >= $0.left && x <= $0.right && y >= $0.top && y <= $0.bottom
        }) {
          covered += 1
        }
      }
    }
    return mosaic > 0 && Float(covered) >= 0.85 * Float(mosaic)
  }

  /// Sampled share of a box that the detection's mask marks as mosaic.
  private func mosaicFraction(_ detection: Detection, within box: IntBox) -> Float {
    guard detection.maskWidth > 0, detection.maskHeight > 0,
      detection.detectorMask.count == detection.maskWidth * detection.maskHeight
    else { return 0 }
    let axes = maskSamplingAxes(for: detection)
    var samples = 0
    var mosaic = 0
    for y in stride(
      from: max(0, box.top), through: min(sourceHeight - 1, box.bottom), by: 4)
    {
      let row = axes.y.lower[y] * detection.maskWidth
      for x in stride(
        from: max(0, box.left), through: min(sourceWidth - 1, box.right), by: 4)
      {
        samples += 1
        if let clip = detection.maskClip,
          x < clip.left || x > clip.right || y < clip.top || y > clip.bottom
        {
          continue
        }
        if let exclude = detection.maskExclude,
          x >= exclude.left && x <= exclude.right && y >= exclude.top
            && y <= exclude.bottom
        {
          continue
        }
        if detection.detectorMask[row + axes.x.lower[x]] > detection.maskThreshold {
          mosaic += 1
        }
      }
    }
    return samples == 0 ? 0 : Float(mosaic) / Float(samples)
  }

  /// Bounds of the detection's mosaic pixels inside a box, leaving out one
  /// region.
  private func mosaicBounds(
    _ detection: Detection, within box: IntBox, excluding exclude: IntBox
  ) -> IntBox? {
    guard detection.maskWidth > 0, detection.maskHeight > 0,
      detection.detectorMask.count == detection.maskWidth * detection.maskHeight
    else { return nil }
    let axes = maskSamplingAxes(for: detection)
    var bounds: IntBox?
    for y in stride(
      from: max(0, box.top), through: min(sourceHeight - 1, box.bottom), by: 4)
    {
      let row = axes.y.lower[y] * detection.maskWidth
      for x in stride(
        from: max(0, box.left), through: min(sourceWidth - 1, box.right), by: 4)
      where !(x >= exclude.left && x <= exclude.right && y >= exclude.top
        && y <= exclude.bottom)
        && detection.detectorMask[row + axes.x.lower[x]] > detection.maskThreshold
      {
        let point = IntBox(
          left: max(box.left, x - 4), top: max(box.top, y - 4),
          right: min(box.right, x + 4), bottom: min(box.bottom, y + 4))
        bounds = bounds.map { $0.union(point) } ?? point
      }
    }
    return bounds
  }

  /// The detector sometimes boxes two neighbouring mosaics together for
  /// seconds, then separates them again, so the ROI count changes and each
  /// mosaic's restoration scale jumps. When a track ends (or starts) where a
  /// neighbouring track's box grows to take it in, the merged box is split
  /// back into the two mosaics for as long as the merge lasts: each keeps its
  /// position relative to the merged box and the part of its mask inside
  /// that position. A track found again at the split position continues the
  /// same scene.
  private func splittingMergedTracks(
    _ scenes: [NativeScene],
    detected: [DetectedFrame]
  ) -> [NativeScene] {
    guard scenes.count > 1 else { return scenes }
    var tracks: [[Int: NativeSceneFrame]] = scenes.map { scene in
      Dictionary(uniqueKeysWithValues: scene.frames.map { ($0.batchIndex, $0) })
    }
    func area(_ box: IntBox) -> Float { Float(box.width * box.height) }
    func inside(_ box: IntBox, _ container: IntBox) -> Float {
      let width = min(box.right, container.right) - max(box.left, container.left) + 1
      let height = min(box.bottom, container.bottom) - max(box.top, container.top) + 1
      guard width > 0, height > 0 else { return 0 }
      return Float(width * height) / area(box)
    }
    func relative(_ box: IntBox, in container: IntBox) -> [Float] {
      let width = Float(container.width)
      let height = Float(container.height)
      return [
        Float(box.left - container.left) / width,
        Float(box.top - container.top) / height,
        Float(box.right - container.left) / width,
        Float(box.bottom - container.top) / height,
      ]
    }
    func absolute(_ position: [Float], in container: IntBox) -> IntBox {
      let width = Float(container.width)
      let height = Float(container.height)
      return IntBox(
        left: container.left + Int((position[0] * width).rounded()),
        top: container.top + Int((position[1] * height).rounded()),
        right: container.left + Int((position[2] * width).rounded()),
        bottom: container.top + Int((position[3] * height).rounded())
      )
    }
    func part(
      _ frame: NativeSceneFrame, _ box: IntBox, excluding exclude: IntBox? = nil
    ) -> NativeSceneFrame {
      var detection = frame.detections[0]
      detection.maskClip = box
      detection.maskExclude = exclude
      return NativeSceneFrame(
        batchIndex: frame.batchIndex,
        source: frame.source,
        ptsNanoseconds: frame.ptsNanoseconds,
        box: box,
        detections: [detection]
      )
    }
    // One split at a time; each one changes the tracks the next looks at.
    var splits = 0
    search: while splits < 4 * scenes.count {
      for split in tracks.indices where !tracks[split].isEmpty {
        for host in tracks.indices where host != split && !tracks[host].isEmpty {
          for step in [1, -1] {
            let edge = step > 0 ? tracks[split].keys.max()! : tracks[split].keys.min()!
            guard let splitFrame = tracks[split][edge] else { continue }
            // The merged box takes over right away from a neighbouring track,
            // or, being too large for the small track to take, comes in as a
            // track of its own within the empty-detection lookahead.
            guard
              let next = stride(
                from: edge + step, through: edge + step * (detectionEmptyLookahead + 1),
                by: step
              ).first(where: {
                $0 >= 0 && $0 < detected.count && tracks[host][$0] != nil
              }),
              let hostMerged = tracks[host][next],
              hostMerged.detections[0].maskClip == nil,
              inside(splitFrame.box, hostMerged.box) >= 0.7
            else { continue }
            let hostBefore = tracks[host][edge]
            if let hostBefore {
              guard next == edge + step, hostBefore.detections[0].maskClip == nil,
                area(hostMerged.box) >= 1.2 * area(hostBefore.box)
              else { continue }
            } else {
              guard area(hostMerged.box) >= 1.5 * area(splitFrame.box) else { continue }
            }
            let splitMosaic = mosaicFraction(
              splitFrame.detections[0], within: splitFrame.box)
            let splitPosition = relative(splitFrame.box, in: hostMerged.box)
            let hostPosition = hostBefore.map { relative($0.box, in: hostMerged.box) }
              ?? [0, 0, 1, 1]
            // The host has let go of the other mosaic once its box is back
            // near the size it had on its own.
            let hostArea = hostBefore.map { area($0.box) }
              ?? max(1, area(hostMerged.box) - area(splitFrame.box))
            var index = next
            var extended = 0
            // Frames the mosaic went undetected before the merged box took
            // over keep its last detection.
            for gap in stride(from: edge + step, to: next, by: step) {
              let item = detected[gap]
              tracks[split][gap] = NativeSceneFrame(
                batchIndex: gap,
                source: item.frame.pixelBuffer,
                ptsNanoseconds: item.frame.ptsNanoseconds,
                box: splitFrame.box,
                detections: splitFrame.detections
              )
              extended += 1
            }
            while index >= 0, index < detected.count,
              tracks[split][index] == nil,
              let merged = tracks[host][index],
              merged.detections[0].maskClip == nil,
              area(merged.box) >= 1.1 * hostArea
            {
              // A host box that pulls away from the last split position has
              // let go of the other mosaic.
              if let previous = tracks[split][index - step],
                inside(previous.box, merged.box) < 0.7
              {
                break
              }
              let splitBox = absolute(splitPosition, in: merged.box)
              guard
                mosaicFraction(merged.detections[0], within: splitBox)
                  >= 0.4 * splitMosaic
              else { break }
              // The mosaic is detected on its own again: that track
              // continues this one.
              if let rejoin = tracks.indices.first(where: {
                $0 != split && $0 != host
                  && tracks[$0][index].map {
                    $0.box.intersectionOverUnion(splitBox) >= 0.3
                      && $0.box.keepsRestorationScale(splitBox)
                  } ?? false
              }) {
                for (frameIndex, frame) in tracks[rejoin] where tracks[split][frameIndex] == nil {
                  tracks[split][frameIndex] = frame
                }
                tracks[rejoin] = [:]
                extended += 1
                break
              }
              tracks[split][index] = part(merged, splitBox)
              // Every mosaic pixel outside the split part stays with the
              // host, so nothing is left unrestored.
              tracks[host][index] = part(
                merged,
                mosaicBounds(merged.detections[0], within: merged.box, excluding: splitBox)
                  ?? absolute(hostPosition, in: merged.box),
                excluding: splitBox
              )
              extended += 1
              index += step
            }
            // A track that starts right where the split ended continues it.
            if index >= 0, index < detected.count, tracks[split][index] == nil,
              let last = tracks[split][index - step],
              let rejoin = tracks.indices.first(where: {
                $0 != split && $0 != host && tracks[$0][index - step] == nil
                  && tracks[$0][index].map {
                    $0.box.intersectionOverUnion(last.box) >= 0.3
                      && $0.box.keepsRestorationScale(last.box)
                  } ?? false
              })
            {
              for (frameIndex, frame) in tracks[rejoin] where tracks[split][frameIndex] == nil {
                tracks[split][frameIndex] = frame
              }
              tracks[rejoin] = [:]
              extended += 1
            }
            if extended > 0 {
              splits += 1
              continue search
            }
          }
        }
      }
      break
    }
    // A split part can lose its mosaic for a frame or two and come back as
    // a new track at the same place; that track continues it, and the gap
    // takes the nearer neighbour's detection as in trackScenes.
    var linked = true
    while linked {
      linked = false
      for first in tracks.indices where !tracks[first].isEmpty {
        let end = tracks[first].keys.max()!
        guard let ending = tracks[first][end],
          let second = tracks.indices.first(where: { index in
            guard index != first, let start = tracks[index].keys.min(),
              start > end + 1, start - end <= detectionEmptyLookahead + 1
            else { return false }
            let box = tracks[index][start]!.box
            return box.intersectionOverUnion(ending.box) >= 0.3
              && box.keepsRestorationScale(ending.box)
          })
        else { continue }
        let start = tracks[second].keys.min()!
        let starting = tracks[second][start]!
        for gap in (end + 1)..<start {
          let nearest = gap - end <= start - gap ? ending : starting
          let item = detected[gap]
          tracks[first][gap] = NativeSceneFrame(
            batchIndex: gap,
            source: item.frame.pixelBuffer,
            ptsNanoseconds: item.frame.ptsNanoseconds,
            box: nearest.box,
            detections: nearest.detections
          )
        }
        for (frameIndex, frame) in tracks[second] {
          tracks[first][frameIndex] = frame
        }
        tracks[second] = [:]
        linked = true
        break
      }
    }
    // Tracks now hold each mosaic on every frame, so a merged box that came
    // in as a track of its own can be covered by them where the single
    // detections alone were not; those frames are dropped by the same rule.
    for frameIndex in 0..<detected.count {
      let present = tracks.indices
        .filter { tracks[$0][frameIndex] != nil }
        .sorted { area(tracks[$0][frameIndex]!.box) > area(tracks[$1][frameIndex]!.box) }
      guard present.count > 1 else { continue }
      var kept = Set(present)
      for index in present {
        let frame = tracks[index][frameIndex]!
        guard frame.detections[0].maskClip == nil else { continue }
        let others = kept
          .filter {
            $0 != index
              && area(tracks[$0][frameIndex]!.box) <= 1.5 * area(frame.box)
          }
          .map { tracks[$0][frameIndex]!.box }
        if isCovered(frame.detections[0], by: others) {
          kept.remove(index)
          tracks[index][frameIndex] = nil
        }
      }
    }
    return tracks.filter { !$0.isEmpty }.map { track in
      var scene = NativeScene()
      scene.frames = track.keys.sorted().map { track[$0]! }
      return scene
    }
  }

  /// CELF: one scene per tracked mosaic, cropped around its own cells only.
  private func labelFieldScenes(_ detected: [DetectedFrame]) -> [NativeScene] {
    var framesByID: [Int32: [NativeSceneFrame]] = [:]
    for (index, item) in detected.enumerated() {
      guard let field = item.labelField else { continue }
      for (id, box) in field.boxes {
        framesByID[Int32(id), default: []].append(
          NativeSceneFrame(
            batchIndex: index,
            source: item.frame.pixelBuffer,
            ptsNanoseconds: item.frame.ptsNanoseconds,
            box: IntBox(left: box.left, top: box.top, right: box.right, bottom: box.bottom),
            detections: [],
            labelField: field,
            labelID: Int32(id)
          )
        )
      }
    }
    let order = framesByID.keys.sorted { lhs, rhs in
      let left = framesByID[lhs]![0].batchIndex
      let right = framesByID[rhs]![0].batchIndex
      return left != right ? left < right : lhs < rhs
    }
    let rank = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($1, $0) })
    return order.map { id in
      var frames = framesByID[id]!.sorted { $0.batchIndex < $1.batchIndex }
      for index in frames.indices {
        frames[index].laterLabelIDs = frames[index].labelField!.boxes.keys
          .map { Int32($0) }
          .filter { rank[$0].map { $0 > rank[id]! } ?? false }
      }
      var scene = NativeScene()
      scene.frames = frames
      return scene
    }
  }

  private func trackScenes(_ detected: [DetectedFrame]) -> [NativeScene] {
    var scenes: [NativeScene] = []
    for (frameIndex, item) in detected.enumerated() {
      let detections = droppingCoveredDetections(item.detections)
      let boxes = detections.map {
        IntBox(left: $0.left, top: $0.top, right: $0.right, bottom: $0.bottom)
      }
      var candidates: [(overlap: Float, detection: Int, scene: Int)] = []
      for (detectionIndex, box) in boxes.enumerated() {
        for index in scenes.indices {
          guard let lastBox = scenes[index].lastBox,
            let lastFrame = scenes[index].lastFrameIndex,
            lastFrame < frameIndex,
            frameIndex - lastFrame <= detectionEmptyLookahead + 1,
            lastBox.overlaps(box),
            lastBox.keepsRestorationScale(box)
          else {
            continue
          }
          candidates.append(
            (lastBox.intersectionOverUnion(box), detectionIndex, index))
        }
      }
      // Greedy one-to-one assignment, best overlap first; ties keep the
      // earlier detection and scene.
      candidates.sort {
        ($0.overlap, -$0.detection, -$0.scene) > ($1.overlap, -$1.detection, -$1.scene)
      }
      var sceneForDetection: [Int: Int] = [:]
      var takenScenes = Set<Int>()
      for candidate in candidates
      where sceneForDetection[candidate.detection] == nil
        && !takenScenes.contains(candidate.scene)
      {
        sceneForDetection[candidate.detection] = candidate.scene
        takenScenes.insert(candidate.scene)
      }
      for (detectionIndex, detection) in detections.enumerated() {
        if let index = sceneForDetection[detectionIndex] {
          scenes[index].add(
            batchIndex: frameIndex,
            source: item.frame.pixelBuffer,
            ptsNanoseconds: item.frame.ptsNanoseconds,
            detection: detection
          )
        } else {
          var scene = NativeScene()
          scene.add(
            batchIndex: frameIndex,
            source: item.frame.pixelBuffer,
            ptsNanoseconds: item.frame.ptsNanoseconds,
            detection: detection
          )
          scenes.append(scene)
        }
      }
    }
    // A track that misses a few frames would leave its mosaic unrestored
    // there and change the ROI count. Its gaps take the nearer neighbour's
    // detection (the earlier one on a tie), so the count stays fixed.
    let filledScenes = scenes.filter { !$0.frames.isEmpty }.map { scene in
      var filled = NativeScene()
      for (previous, next) in zip(scene.frames, scene.frames.dropFirst()) {
        filled.frames.append(previous)
        for gap in (previous.batchIndex + 1)..<next.batchIndex {
          let nearest =
            gap - previous.batchIndex <= next.batchIndex - gap ? previous : next
          let item = detected[gap]
          filled.frames.append(
            NativeSceneFrame(
              batchIndex: gap,
              source: item.frame.pixelBuffer,
              ptsNanoseconds: item.frame.ptsNanoseconds,
              box: nearest.box,
              detections: nearest.detections
            )
          )
        }
      }
      filled.frames.append(scene.frames[scene.frames.count - 1])
      return filled
    }
    return splittingMergedTracks(filledScenes, detected: detected)
  }

  /// Blocks of the mosaic this far beyond the detection mask (MIOH_ROI_REFINE_MASK_BLOCKS; 0 turns the growth off).
  private static let roiRefineMaskGrowthBlocks: Float = {
    let value = ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_MASK_BLOCKS"].flatMap(Float.init) ?? 2
    return max(0, min(4, value))
  }()

  /// What the mosaic-only colour match follows (MIOH_ROI_REFINE_COLOUR_MODE): "boundary" (default) the real picture on a
  /// ring just outside the mask, matched frame by frame (tinted squares inside large masks); "global" one offset per
  /// frame, the mean over the mask against the mosaic's, averaged over ~1 s (in fast motion the average lags and the
  /// mask shows as a stair-edged lighter or darker patch on plain skin); "mosaic" the mosaic's
  /// block means cell by cell (made the restored area sway).
  private static let roiRefineColourMode: String = {
    let value = ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_COLOUR_MODE"] ?? "boundary"
    return ["mosaic", "boundary", "global"].contains(value) ? value : "boundary"
  }()

  /// Frames on each side whose colour shift a frame's mosaic colour match averages (MIOH_ROI_REFINE_COLOUR_FRAMES; 0
  /// matches each frame alone, which carried the mosaic's frame-to-frame block jumps into the picture).
  private static let roiRefineColourFrames: Int = {
    let value = ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_COLOUR_FRAMES"].flatMap(Int.init)
      ?? (roiRefineColourMode == "boundary" ? 0 : 15)   // global: one value per frame, averaged over ~1 s
    return max(0, min(60, value))
  }()

  /// Frames on each side whose boundary colour shifts a frame takes the median of (MIOH_ROI_REFINE_COLOUR_MEDIAN; 0 off).
  /// Two outvote a spike of up to two frames.
  private static let roiRefineColourMedianFrames: Int = {
    max(0, min(15, ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_COLOUR_MEDIAN"].flatMap(Int.init) ?? 2))
  }()

  private static let roiRefineRimColour = ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_RIM_COLOUR"] != "0"

  /// Frames on each side that vote on a ROI Refine mask pixel (MIOH_ROI_REFINE_MASK_STABILITY; off by default).
  private static let roiRefineMaskStabilityRadius: Int = {
    let value = ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_MASK_STABILITY"].flatMap(Int.init) ?? 0
    return max(0, min(8, value))
  }()

  /// Grows a ROI Refine scene's masks by the mosaic's block size, measured on a few of its frames. The masks are what
  /// the refine server's reference and drawn tokens and the paste all follow, so the outer blocks leave all three. A
  /// scene without a clear grid uses the block size of the scenes before it; with none yet it keeps its masks and the
  /// composite's fixed margin. Returns the block size the masks grew by, and whether a short scene showed no grid.
  private var previousBatchHadScenes = false
  /// ROI Refine across clips: the last output frames of the previous batch this processor made (by PTS), each with
  /// the crop boxes ROI Refine redrew on it. The next clip overlaps them, so a scene that carries on there starts from
  /// what was already shown instead of drawing new detail at every clip boundary.
  private var roiRefineCarry: [Int64: (frame: CVPixelBuffer, refined: [IntBox])] = [:]
  /// Recent scenes' block sizes: one mosaic keeps its block size, while a single measurement can be far off.
  private var roiRefineBlockHistory: [Int] = []

  /// How many of the scene's first frames (`want`: 1, 9 or 17; else 1, else 0) the previous clip already redrew at
  /// the same place: each frame's crop box overlaps one ROI Refine redrew there by half (IoU). The scene keeps at
  /// least one frame of its own to draw.
  private func roiRefineCarriedFrames(
    scene: NativeScene, geometries: [NativeClipGeometry], detected: [DetectedFrame], want: Int
  ) -> Int {
    guard want > 0, !roiRefineCarry.isEmpty else { return 0 }
    func iou(_ a: IntBox, _ b: IntBox) -> Double {
      let w = min(a.right, b.right) - max(a.left, b.left) + 1, h = min(a.bottom, b.bottom) - max(a.top, b.top) + 1
      guard w > 0, h > 0 else { return 0 }
      let inter = Double(w * h)
      return inter / (Double(a.width * a.height) + Double(b.width * b.height) - inter)
    }
    var available = 0
    for (index, frame) in scene.frames.enumerated() {
      guard index < want, index + 1 < scene.frames.count,
        index == 0 || frame.batchIndex == scene.frames[index - 1].batchIndex + 1,
        let carry = roiRefineCarry[detected[frame.batchIndex].frame.ptsNanoseconds],
        carry.refined.contains(where: { iou($0, geometries[index].cropBox) >= 0.5 })
      else { break }
      available += 1
    }
    return available >= want ? want : available >= 1 ? 1 : 0
  }

  private func growROIRefineMasksByMosaicBlock(
    _ masks: inout [[Float]], scene: NativeScene, cropBoxes: [IntBox]
  ) -> (block: Int?, hasNoGrid: Bool)? {
    guard roiRefiner != nil, labelFieldMode || Self.roiRefineMaskGrowthBlocks > 0, !masks.isEmpty else { return nil }
    let every = max(1, masks.count / 8)
    let blocks: [Int?] = stride(from: 0, to: masks.count, by: every).map { index in
      let box = cropBoxes[index]
      let luma = labelFieldLuma(
        scene.frames[index].source,
        LabelFieldBox(left: box.left, top: box.top, right: box.right, bottom: box.bottom))
      return ROIRefineMosaicBlock.blockSize(
        luma: luma.map { Float($0) }, mask: masks[index], width: box.width, height: box.height)
    }
    let measured = ROIRefineMosaicBlock.sceneBlock(blocks)
    let isShort = masks.count < ROIRefineMosaicBlock.shortSceneFrames
    // CELF owner maps are not grown, and its scenes are not dropped here, but the colour match still needs the block
    // size: without it the shift was blurred over 32 grid cells and the moving hand's shift changed the shade of the
    // stationary surroundings from frame to frame.
    if labelFieldMode {
      let block = ROIRefineMosaicBlock.steadyBlock(history: &roiRefineBlockHistory, measured: isShort ? nil : measured)
        ?? measured
      FileHandle.standardError.write(Data(
        "ROI Refine: mosaic block \(block.map(String.init) ?? "none") px (measured \(measured.map(String.init) ?? "none")); CELF owners \(block == nil || Self.roiRefineMaskGrowthBlocks <= 0 ? "kept" : "grown") for a \(masks.count)-frame scene\n".utf8))
      return (block, false)
    }
    // a short scene may be a false detection: it neither teaches the block size nor gets restored without a grid
    let steady = ROIRefineMosaicBlock.steadyBlock(history: &roiRefineBlockHistory, measured: isShort ? nil : measured)
    if isShort, measured == nil { return (nil, true) }
    guard let block = steady ?? measured else {
      FileHandle.standardError.write(Data(
        "ROI Refine: no mosaic block size measured for a \(masks.count)-frame scene; masks kept\n".utf8))
      return (nil, false)
    }
    let radius = Int((Float(block) * Self.roiRefineMaskGrowthBlocks).rounded())
    for index in masks.indices {
      masks[index] = ROIRefineMosaicBlock.grown(
        masks[index], width: cropBoxes[index].width, height: cropBoxes[index].height, radius: radius)
    }
    FileHandle.standardError.write(Data(
      "ROI Refine: mosaic block \(block) px (measured \(measured.map(String.init) ?? "none")); masks grown \(radius) px for a \(masks.count)-frame scene\n".utf8))
    return (block, false)
  }

  private func restore(
    _ scene: NativeScene,
    outputSkipPrefix: Int
  ) async throws -> (
    [Float16], [Float16]?, [NativeClipGeometry], [[Float]],
    [NativeCompositePlan], NativeExpertROIContext?, Int?, Bool
  ) {
    let preparationStart = Date()
    let width = CVPixelBufferGetWidth(scene.frames[0].source)
    let height = CVPixelBufferGetHeight(scene.frames[0].source)
    let cropBoxes = scene.frames.map {
      Self.cropToBox(
        $0.box,
        imageWidth: width,
        imageHeight: height
      )
    }
    let maxWidth = cropBoxes.map(\.width).max() ?? 1
    let maxHeight = cropBoxes.map(\.height).max() ?? 1
    let scaleWidth = Float(restorationSize) / Float(maxWidth)
    let scaleHeight = Float(restorationSize) / Float(maxHeight)
    var geometries: [NativeClipGeometry] = []
    geometries.reserveCapacity(scene.frames.count)
    for index in scene.frames.indices {
      let cropBox = cropBoxes[index]
      let resizedWidth = max(1, Int(Float(cropBox.width) * scaleWidth))
      let resizedHeight = max(1, Int(Float(cropBox.height) * scaleHeight))
      let padTop = Int(ceil(Double(restorationSize - resizedHeight) / 2))
      let padLeft = Int(ceil(Double(restorationSize - resizedWidth) / 2))
      let geometry = NativeClipGeometry(
        cropBox: cropBox,
        resizedWidth: resizedWidth,
        resizedHeight: resizedHeight,
        padTop: padTop,
        padLeft: padLeft
      )
      geometries.append(geometry)
    }
    var inputAxisCache:
      [NativeClipGeometry: (x: NativeSamplingAxis, y: NativeSamplingAxis)] = [:]
    let inputAxes = geometries.map { geometry in
      if let cached = inputAxisCache[geometry] { return cached }
      let created = Self.makeModelInputAxes(
        geometry: geometry,
        sourceWidth: width,
        sourceHeight: height
      )
      inputAxisCache[geometry] = created
      return created
    }
    let maskAxes = scene.frames.map { frame in
      frame.detections.map { maskSamplingAxes(for: $0) }
    }
    let frameMasks = UnsafeMutablePointer<[Float]?>.allocate(
      capacity: scene.frames.count
    )
    let maskOutput = NativeMaskOutputBuffer(baseAddress: frameMasks)
    frameMasks.initialize(repeating: nil, count: scene.frames.count)
    defer {
      frameMasks.deinitialize(count: scene.frames.count)
      frameMasks.deallocate()
    }
    let frameElements = 3 * restorationSize * restorationSize
    let prepareModelInput:
      (UnsafeMutableBufferPointer<Float16>) throws -> Void = { destination in
      guard let baseAddress = destination.baseAddress else { return }
      let inputOutput = NativeFloat16OutputBuffer(baseAddress: baseAddress)
      let errorLock = NSLock()
      var preparationError: Error?
      DispatchQueue.concurrentPerform(iterations: scene.frames.count) {
        index in
        do {
          maskOutput.baseAddress[index] = scene.frames[index].labelField != nil
            ? Self.makeLabelFieldCropMask(scene.frames[index], cropBox: cropBoxes[index])
            : Self.makeCropMask(
              scene.frames[index],
              cropBox: cropBoxes[index],
              samplingAxes: maskAxes[index]
            )
          try Self.writeModelInput(
            source: scene.frames[index].source,
            axes: inputAxes[index],
            destination: UnsafeMutableBufferPointer(
              start: inputOutput.baseAddress.advanced(
                by: index * frameElements
              ),
              count: frameElements
            )
          )
        } catch {
          errorLock.lock()
          if preparationError == nil {
            preparationError = error
          }
          errorLock.unlock()
        }
      }
      if let preparationError {
        throw preparationError
      }
    }
    let exposesOriginalInput = roiEnhancer != nil || roiRefiner?.usesOriginalInput == true
    let needsOriginalInput = exposesOriginalInput || effects.isEnabled
      || roiExpertMode
    let modelInput: [Float16]?
    let restorationBase: [Float16]
    let restorationElapsed: TimeInterval
    if needsOriginalInput {
      var preparedInput = [Float16](
        repeating: 0,
        count: scene.frames.count * frameElements
      )
      try preparedInput.withUnsafeMutableBufferPointer { buffer in
        try prepareModelInput(buffer)
      }
      let restorationStart = Date()
      restorationBase = try restorer.restore(
        preparedInput,
        frameCount: scene.frames.count
      )
      restorationElapsed = Date().timeIntervalSince(restorationStart)
      modelInput = preparedInput
    } else {
      let restorationStart = Date()
      let preparedRestoration = try restorer.restore(
        frameCount: scene.frames.count,
        prepareInput: prepareModelInput
      )
      restorationBase = preparedRestoration.restored
      restorationElapsed = max(
        0,
        Date().timeIntervalSince(restorationStart)
          - preparedRestoration.preparationSeconds
      )
      modelInput = nil
    }
    restorationSeconds += restorationElapsed
    let expertContext: NativeExpertROIContext?
    if roiExpertMode {
      // Normalize every crop independently so a distant/small ROI no longer
      // inherits the scale of the largest zoomed-in box in the scene.
      let detailGeometries = cropBoxes.map { cropBox in
        let scale = min(
          Float(restorationSize) / Float(max(1, cropBox.width)),
          Float(restorationSize) / Float(max(1, cropBox.height))
        )
        let resizedWidth = max(1, min(
          restorationSize, Int((Float(cropBox.width) * scale).rounded())
        ))
        let resizedHeight = max(1, min(
          restorationSize, Int((Float(cropBox.height) * scale).rounded())
        ))
        return NativeClipGeometry(
          cropBox: cropBox,
          resizedWidth: resizedWidth,
          resizedHeight: resizedHeight,
          padTop: max(0, (restorationSize - resizedHeight) / 2),
          padLeft: max(0, (restorationSize - resizedWidth) / 2)
        )
      }
      let detailAxes = detailGeometries.map {
        Self.makeModelInputAxes(
          geometry: $0,
          sourceWidth: width,
          sourceHeight: height
        )
      }
      var detailInput = [Float16](
        repeating: 0,
        count: scene.frames.count * frameElements
      )
      try detailInput.withUnsafeMutableBufferPointer { destination in
        guard let base = destination.baseAddress else { return }
        for index in scene.frames.indices {
          try Self.writeModelInput(
            source: scene.frames[index].source,
            axes: detailAxes[index],
            destination: UnsafeMutableBufferPointer(
              start: base.advanced(by: index * frameElements),
              count: frameElements
            )
          )
        }
      }
      let detailRestored = try restorer.restore(
        detailInput,
        frameCount: scene.frames.count
      )
      let expertProcessed = Self.processExpertFourX(
        restored: detailRestored,
        original: detailInput,
        geometries: detailGeometries,
        cropMasks: scene.frames.indices.map { index in
          frameMasks[index] ?? [Float](
            repeating: 0,
            count: cropBoxes[index].width * cropBoxes[index].height
          )
        }
      )
      expertContext = NativeExpertROIContext(
        processed: expertProcessed,
        geometries: detailGeometries
      )
    } else {
      expertContext = nil
    }
    var hardMasks: [[Float]] = []
    hardMasks.reserveCapacity(scene.frames.count)
    for index in scene.frames.indices {
      guard let mask = frameMasks[index] else {
        throw NativePreviewError.pixelBuffer(
          "parallel preparation produced no frame at index \(index)"
        )
      }
      hardMasks.append(mask)
      frameMasks[index] = nil
    }
    let roiRefineBlock = growROIRefineMasksByMosaicBlock(&hardMasks, scene: scene, cropBoxes: cropBoxes)
    // CELF: the same growth and inside fade, applied to the owner map so that the masks the redraw follows and the
    // paste weights stay one thing. Without a block size the tracker's own paste zone is used.
    var labelFrames = scene.frames
    var grownLabelFields = false
    if labelFieldMode, Self.roiRefineMaskGrowthBlocks > 0, let block = roiRefineBlock?.block {
      for index in labelFrames.indices {
        guard let field = labelFrames[index].labelField else { continue }
        let cell = Float(field.cellSize)
        labelFrames[index].labelField = field.grown(
          radius: Int((Float(block) * Self.roiRefineMaskGrowthBlocks / cell).rounded()),
          fade: Float(max(3, block)) / cell)
        hardMasks[index] = Self.makeLabelFieldCropMask(labelFrames[index], cropBox: cropBoxes[index])
        grownLabelFields = true
      }
    }
    if roiRefiner != nil, !labelFieldMode {
      hardMasks = ROIRefineMaskStabilizer.stabilized(
        hardMasks,
        crops: cropBoxes.map { .init(left: $0.left, top: $0.top, width: $0.width, height: $0.height) },
        radius: Self.roiRefineMaskStabilityRadius)
    }
    // the masks reach 2 blocks past the detection and the mosaic up to one block, so a whole block is free to fade in.
    // Half a block left the redraw's small shade difference as a visible staircase along the mask's block-shaped edge.
    let insideFade = roiRefineBlock?.block.map { max(3, $0) }
    var compositeAxisCache:
      [NativeClipGeometry: (x: NativeSamplingAxis, y: NativeSamplingAxis)] = [:]
    var compositePlans: [NativeCompositePlan] = []
    compositePlans.reserveCapacity(scene.frames.count)
    var previousGeometry: NativeClipGeometry?
    var previousHardMask: [Float]?
    var previousBlendMask: [Float]?
    for index in geometries.indices {
      let geometry = geometries[index]
      let axes: (x: NativeSamplingAxis, y: NativeSamplingAxis)
      if let cached = compositeAxisCache[geometry] {
        axes = cached
      } else {
        axes = Self.makeCompositeAxes(geometry: geometry)
        compositeAxisCache[geometry] = axes
      }
      let blendMask: [Float]
      if scene.frames[index].labelField != nil {
        // CELF: exclusive weights from the owner map (never cached: the
        // owners change from frame to frame even when the crop does not).
        var weights = Self.createLabelFieldBlend(
          labelFrames[index], cropBox: geometry.cropBox)
        if grownLabelFields, let insideFade {
          // a grown owner map can reach past the crop: fade out at the crop sides inside the frame
          let crop = geometry.cropBox
          let ramp = ROIRefineMaskStabilizer.insideBlend(
            [Float](repeating: 1, count: crop.width * crop.height),
            width: crop.width, height: crop.height, fade: insideFade,
            fadesLeft: crop.left > 0, fadesTop: crop.top > 0,
            fadesRight: crop.right < width - 1, fadesBottom: crop.bottom < height - 1)
          for i in weights.indices { weights[i] *= ramp[i] }
        }
        blendMask = weights
      } else if previousGeometry == geometry,
        previousHardMask == hardMasks[index],
        let previousBlendMask
      {
        blendMask = previousBlendMask
      } else if restoreMaskOnly, let insideFade {
        blendMask = ROIRefineMaskStabilizer.insideBlend(
          hardMasks[index], width: geometry.cropBox.width, height: geometry.cropBox.height, fade: insideFade,
          fadesLeft: geometry.cropBox.left > 0, fadesTop: geometry.cropBox.top > 0,
          fadesRight: geometry.cropBox.right < width - 1, fadesBottom: geometry.cropBox.bottom < height - 1)
        previousGeometry = geometry
        previousHardMask = hardMasks[index]
        previousBlendMask = blendMask
      } else {
        blendMask = restoreMaskOnly
          ? Self.createMaskOnlyBlend(
            hardMasks[index],
            cropBox: geometry.cropBox,
            frameWidth: width,
            frameHeight: height,
            feather: blendFeather,
            marginFraction: roiRefiner != nil && roiRefineBlock?.block == nil ? Self.roiRefineCompositeMarginFraction : 0.015
          )
          : Self.createBlendMask(
            hardMasks[index],
            width: geometry.cropBox.width,
            height: geometry.cropBox.height,
            feather: blendFeather
          )
        previousGeometry = geometry
        previousHardMask = hardMasks[index]
        previousBlendMask = blendMask
      }
      compositePlans.append(
        NativeCompositePlan(
          blendMask: blendMask,
          x: axes.x,
          y: axes.y
        )
      )
    }
    preparationSeconds += max(
      0,
      Date().timeIntervalSince(preparationStart) - restorationElapsed
    )
    var restored = restorationBase
    if roiEnhancer == nil, effects.isEnabled, let originalInput = modelInput {
      restored = Self.applyRestoreEffects(
        restored: restored,
        original: originalInput,
        geometries: geometries,
        cropMasks: hardMasks,
        effects: effects
      )
    }
    return (
      restored,
      exposesOriginalInput ? modelInput : nil,
      geometries,
      hardMasks,
      compositePlans,
      expertContext,
      roiRefineBlock?.block,
      roiRefineBlock?.hasNoGrid ?? false
    )
  }

  private static func cropToBox(
    _ input: IntBox,
    imageWidth: Int,
    imageHeight: Int
  ) -> IntBox {
    var top = input.top
    var left = input.left
    var bottom = input.bottom
    var right = input.right
    var width = right - left + 1
    var height = bottom - top + 1
    let border = max(20, Int(Float(max(width, height)) * 0.06))
    top = max(0, top - border)
    left = max(0, left - border)
    bottom = min(imageHeight - 1, bottom + border)
    right = min(imageWidth - 1, right + border)
    width = right - left + 1
    height = bottom - top + 1
    let downScale = min(
      1,
      min(
        Float(restorationSize) / Float(width),
        Float(restorationSize) / Float(height)
      )
    )
    let missingWidth = Int(
      (Float(restorationSize) - Float(width) * downScale) / downScale
    )
    let missingHeight = Int(
      (Float(restorationSize) - Float(height) * downScale) / downScale
    )
    let availableLeft = left
    let availableRight = imageWidth - 1 - right
    let availableTop = top
    let availableBottom = imageHeight - 1 - bottom
    let budgetWidth = width
    let budgetHeight = height

    let expandWidthLR = min(
      availableLeft,
      availableRight,
      missingWidth / 2,
      budgetWidth
    )
    let expandWidthLeft = min(
      availableLeft - expandWidthLR,
      missingWidth - expandWidthLR * 2,
      budgetWidth - expandWidthLR
    )
    let expandWidthRight = min(
      availableRight - expandWidthLR,
      missingWidth - expandWidthLR * 2 - expandWidthLeft,
      budgetWidth - expandWidthLR - expandWidthLeft
    )
    let expandHeightTB = min(
      availableTop,
      availableBottom,
      missingHeight / 2,
      budgetHeight
    )
    let expandHeightTop = min(
      availableTop - expandHeightTB,
      missingHeight - expandHeightTB * 2,
      budgetHeight - expandHeightTB
    )
    let expandHeightBottom = min(
      availableBottom - expandHeightTB,
      missingHeight - expandHeightTB * 2 - expandHeightTop,
      budgetHeight - expandHeightTB - expandHeightTop
    )
    left -= Int(floor(Double(expandWidthLR) / 2)) + expandWidthLeft
    right += Int(ceil(Double(expandWidthLR) / 2)) + expandWidthRight
    top -= Int(floor(Double(expandHeightTB) / 2)) + expandHeightTop
    bottom += Int(ceil(Double(expandHeightTB) / 2)) + expandHeightBottom
    return IntBox(
      left: max(0, left),
      top: max(0, top),
      right: min(imageWidth - 1, right),
      bottom: min(imageHeight - 1, bottom)
    )
  }

  @inline(__always)
  private static func reflected(_ value: Int, count: Int) -> Int {
    guard count > 1 else { return 0 }
    var result = value
    while result < 0 || result >= count {
      if result < 0 {
        result = -result
      }
      if result >= count {
        result = 2 * count - 2 - result
      }
    }
    return result
  }

  private static func makeModelInputAxes(
    geometry: NativeClipGeometry,
    sourceWidth: Int,
    sourceHeight: Int
  ) -> (x: NativeSamplingAxis, y: NativeSamplingAxis) {
    func axis(
      count: Int,
      pad: Int,
      resizedCount: Int,
      cropStart: Int,
      cropCount: Int,
      sourceCount: Int
    ) -> NativeSamplingAxis {
      var lower = [Int](repeating: 0, count: count)
      var upper = lower
      var fraction = [Float](repeating: 0, count: count)
      for index in 0..<count {
        let resized = reflected(index - pad, count: resizedCount)
        let source =
          Float(cropStart)
          + (Float(resized) + 0.5) * Float(cropCount)
          / Float(resizedCount) - 0.5
        let clamped = max(0, min(Float(sourceCount - 1), source))
        lower[index] = Int(floor(clamped))
        upper[index] = min(sourceCount - 1, lower[index] + 1)
        fraction[index] = clamped - Float(lower[index])
      }
      return NativeSamplingAxis(
        lower: lower,
        upper: upper,
        fraction: fraction
      )
    }
    return (
      x: axis(
        count: restorationSize,
        pad: geometry.padLeft,
        resizedCount: geometry.resizedWidth,
        cropStart: geometry.cropBox.left,
        cropCount: geometry.cropBox.width,
        sourceCount: sourceWidth
      ),
      y: axis(
        count: restorationSize,
        pad: geometry.padTop,
        resizedCount: geometry.resizedHeight,
        cropStart: geometry.cropBox.top,
        cropCount: geometry.cropBox.height,
        sourceCount: sourceHeight
      )
    )
  }

  private static func writeModelInput(
    source: CVPixelBuffer,
    axes: (x: NativeSamplingAxis, y: NativeSamplingAxis),
    destination output: UnsafeMutableBufferPointer<Float16>
  ) throws {
    CVPixelBufferLockBaseAddress(source, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(source) else {
      throw NativePreviewError.pixelBuffer("crop base address unavailable")
    }
    let rowBytes = CVPixelBufferGetBytesPerRow(source)
    let pixels = base.assumingMemoryBound(to: UInt8.self)
    let plane = restorationSize * restorationSize
    guard output.count >= plane * 3 else {
      throw NativePreviewError.pixelBuffer(
        "restoration input tensor is too small"
      )
    }
    for y in 0..<restorationSize {
      let upperRow = axes.y.lower[y] * rowBytes
      let lowerRow = axes.y.upper[y] * rowBytes
      let fy = axes.y.fraction[y]
      for x in 0..<restorationSize {
        let leftOffset = axes.x.lower[x] * 4
        let rightOffset = axes.x.upper[x] * 4
        let fx = axes.x.fraction[x]
        @inline(__always)
        func channel(_ channel: Int) -> Float {
          let p00 = Float(pixels[upperRow + leftOffset + channel])
          let p01 = Float(pixels[upperRow + rightOffset + channel])
          let p10 = Float(pixels[lowerRow + leftOffset + channel])
          let p11 = Float(pixels[lowerRow + rightOffset + channel])
          return (p00 * (1 - fx) + p01 * fx) * (1 - fy)
            + (p10 * (1 - fx) + p11 * fx) * fy
        }
        let index = y * restorationSize + x
        output[index] = Float16(channel(2) / 255)
        output[plane + index] = Float16(channel(1) / 255)
        output[2 * plane + index] = Float16(channel(0) / 255)
      }
    }
  }

  private func maskSamplingAxes(
    for detection: Detection
  ) -> (x: NativeSamplingAxis, y: NativeSamplingAxis) {
    let key = NativeMaskSamplingKey(
      projection: detection.maskProjection,
      width: detection.maskWidth,
      height: detection.maskHeight
    )
    if let cached = maskSamplingCache[key] { return cached }

    func axis(
      sourceCount: Int,
      maskCount: Int,
      detectorStart: Int,
      detectorCount: Int
    ) -> NativeSamplingAxis {
      var lower = [Int](repeating: 0, count: sourceCount)
      var upper = lower
      var fraction = [Float](repeating: 0, count: sourceCount)
      for source in 0..<sourceCount {
        let detector =
          Float(detectorStart)
          + (Float(source) + 0.5) * Float(detectorCount)
          / Float(sourceCount) - 0.5
        let clamped = max(0, min(Float(maskCount - 1), detector))
        lower[source] = Int(floor(clamped))
        upper[source] = min(maskCount - 1, lower[source] + 1)
        fraction[source] = clamped - Float(lower[source])
      }
      return NativeSamplingAxis(
        lower: lower,
        upper: upper,
        fraction: fraction
      )
    }

    let created: (x: NativeSamplingAxis, y: NativeSamplingAxis)
    switch detection.maskProjection {
    case .yoloLetterbox:
      let scale = min(
        Float(detectorSize) / Float(sourceHeight),
        Float(detectorSize) / Float(sourceWidth)
      )
      let padX = (Float(detectorSize) - Float(sourceWidth) * scale) / 2
      let padY = (Float(detectorSize) - Float(sourceHeight) * scale) / 2
      let left = Int(round(padX - 0.1))
      let top = Int(round(padY - 0.1))
      let right = detectorSize - Int(round(padX + 0.1))
      let bottom = detectorSize - Int(round(padY + 0.1))
      created = (
        x: axis(
          sourceCount: sourceWidth,
          maskCount: detection.maskWidth,
          detectorStart: left,
          detectorCount: right - left
        ),
        y: axis(
          sourceCount: sourceHeight,
          maskCount: detection.maskHeight,
          detectorStart: top,
          detectorCount: bottom - top
        )
      )
    case .directResize:
      created = (
        x: axis(
          sourceCount: sourceWidth,
          maskCount: detection.maskWidth,
          detectorStart: 0,
          detectorCount: detection.maskWidth
        ),
        y: axis(
          sourceCount: sourceHeight,
          maskCount: detection.maskHeight,
          detectorStart: 0,
          detectorCount: detection.maskHeight
        )
      )
    }
    maskSamplingCache[key] = created
    return created
  }

  /// CELF: 1 where this scene's track owns the cell (paste zone included).
  private static func makeLabelFieldCropMask(
    _ frame: NativeSceneFrame, cropBox: IntBox
  ) -> [Float] {
    guard let field = frame.labelField else {
      return [Float](repeating: 0, count: cropBox.width * cropBox.height)
    }
    var mask = [Float](repeating: 0, count: cropBox.width * cropBox.height)
    for y in 0..<cropBox.height {
      for x in 0..<cropBox.width
      where field.pasteOwner(x: cropBox.left + x, y: cropBox.top + y) == frame.labelID {
        mask[y * cropBox.width + x] = 1
      }
    }
    return mask
  }

  /// CELF: blend weights that paste every pixel exactly once. Bilinear
  /// interpolation of the owners at cell centres gives each track a weight
  /// w and the weights of all tracks plus the untouched source sum to 1.
  /// Composition is chained (each scene blends over the result so far), so
  /// a scene uses w / (1 - sum of the weights of the scenes composited
  /// after it): the final pixel is then sum(w_k R_k) + w_source * source
  /// whatever the scene order, and no mosaic shows through a seam.
  private static func createLabelFieldBlend(
    _ frame: NativeSceneFrame, cropBox: IntBox
  ) -> [Float] {
    var blend = [Float](repeating: 0, count: cropBox.width * cropBox.height)
    guard let field = frame.labelField else { return blend }
    let own = frame.labelID
    let later = frame.laterLabelIDs
    let cell = Float(field.cellSize)
    func axis(_ start: Int, _ count: Int, _ cells: Int)
      -> (lower: [Int], upper: [Int], fraction: [Float])
    {
      var lower = [Int](repeating: 0, count: count)
      var upper = lower
      var fraction = [Float](repeating: 0, count: count)
      for index in 0..<count {
        let position = (Float(start + index) + 0.5) / cell - 0.5
        let base = floor(position)
        lower[index] = min(cells - 1, max(0, Int(base)))
        upper[index] = min(cells - 1, max(0, Int(base) + 1))
        fraction[index] = position - base
      }
      return (lower, upper, fraction)
    }
    let xs = axis(cropBox.left, cropBox.width, field.gridWidth)
    let ys = axis(cropBox.top, cropBox.height, field.gridHeight)
    do {
      for y in 0..<cropBox.height {
        let top = ys.lower[y]
        let bottom = ys.upper[y]
        let fy = ys.fraction[y]
        for x in 0..<cropBox.width {
          let fx = xs.fraction[x]
          let corners = (
            (field.ownerAndWeight(cellX: xs.lower[x], cellY: top), (1 - fx) * (1 - fy)),
            (field.ownerAndWeight(cellX: xs.upper[x], cellY: top), fx * (1 - fy)),
            (field.ownerAndWeight(cellX: xs.lower[x], cellY: bottom), (1 - fx) * fy),
            (field.ownerAndWeight(cellX: xs.upper[x], cellY: bottom), fx * fy)
          )
          var mine: Float = 0
          var after: Float = 0
          for ((owner, coverage), weight) in [corners.0, corners.1, corners.2, corners.3] {
            if owner == own {
              mine += weight * coverage
            } else if owner != 0 && later.contains(owner) {
              after += weight * coverage
            }
          }
          if mine > 0 {
            blend[y * cropBox.width + x] = min(1, mine / max(mine, 1 - after))
          }
        }
      }
    }
    return blend
  }

  private static func makeCropMask(
    _ frame: NativeSceneFrame,
    cropBox: IntBox,
    samplingAxes: [(x: NativeSamplingAxis, y: NativeSamplingAxis)]
  ) -> [Float] {
    var mask = [Float](repeating: 0, count: cropBox.width * cropBox.height)
    for y in 0..<cropBox.height {
      let sourceY = cropBox.top + y
      for x in 0..<cropBox.width {
        let sourceX = cropBox.left + x
        for (detection, axes) in zip(frame.detections, samplingAxes) {
          guard detection.maskWidth > 0, detection.maskHeight > 0,
            detection.detectorMask.count
              == detection.maskWidth * detection.maskHeight,
            detection.maskClip.map({
              sourceX >= $0.left && sourceX <= $0.right
                && sourceY >= $0.top && sourceY <= $0.bottom
            }) ?? true,
            !(detection.maskExclude.map({
              sourceX >= $0.left && sourceX <= $0.right
                && sourceY >= $0.top && sourceY <= $0.bottom
            }) ?? false)
          else { continue }
          let upperRow = axes.y.lower[sourceY] * detection.maskWidth
          let lowerRow = axes.y.upper[sourceY] * detection.maskWidth
          let leftX = axes.x.lower[sourceX]
          let rightX = axes.x.upper[sourceX]
          let fx = axes.x.fraction[sourceX]
          let fy = axes.y.fraction[sourceY]
          let upper =
            detection.detectorMask[upperRow + leftX] * (1 - fx)
            + detection.detectorMask[upperRow + rightX] * fx
          let lower =
            detection.detectorMask[lowerRow + leftX] * (1 - fx)
            + detection.detectorMask[lowerRow + rightX] * fx
          if upper * (1 - fy) + lower * fy > detection.maskThreshold {
            mask[y * cropBox.width + x] = 1
            break
          }
        }
      }
    }
    return mask
  }

  private static func applyRestoreEffects(
    restored: [Float16],
    original: [Float16],
    geometries: [NativeClipGeometry],
    cropMasks: [[Float]],
    effects: NativeRestoreEffects
  ) -> [Float16] {
    let frameElements = 3 * restorationSize * restorationSize
    guard effects.isEnabled,
      restored.count == geometries.count * frameElements,
      original.count == restored.count,
      cropMasks.count == geometries.count
    else {
      return restored
    }
    var output = restored
    for frameIndex in geometries.indices {
      let offset = frameIndex * frameElements
      let restoredFrame = restored[offset..<(offset + frameElements)].map {
        Float($0)
      }
      let originalFrame = original[offset..<(offset + frameElements)].map {
        Float($0)
      }
      let mask = modelMask(
        cropMask: cropMasks[frameIndex],
        geometry: geometries[frameIndex]
      )
      let processed = processEffects(
        restored: restoredFrame,
        original: originalFrame,
        mask: mask,
        width: restorationSize,
        height: restorationSize,
        effects: effects
      )
      for index in 0..<frameElements {
        output[offset + index] = Float16(processed[index])
      }
    }
    return output
  }

  private static func modelMask(
    cropMask: [Float],
    geometry: NativeClipGeometry
  ) -> [Float] {
    let cropWidth = geometry.cropBox.width
    let cropHeight = geometry.cropBox.height
    guard cropMask.count == cropWidth * cropHeight else {
      return [Float](repeating: 0, count: restorationSize * restorationSize)
    }
    var result = [Float](
      repeating: 0,
      count: restorationSize * restorationSize
    )
    for modelY in 0..<restorationSize {
      let resizedY = modelY - geometry.padTop
      guard resizedY >= 0, resizedY < geometry.resizedHeight else { continue }
      let cropY = min(
        cropHeight - 1,
        max(
          0,
          Int(
            (Float(resizedY) + 0.5) * Float(cropHeight)
              / Float(geometry.resizedHeight)
          )
        )
      )
      for modelX in 0..<restorationSize {
        let resizedX = modelX - geometry.padLeft
        guard resizedX >= 0, resizedX < geometry.resizedWidth else { continue }
        let cropX = min(
          cropWidth - 1,
          max(
            0,
            Int(
              (Float(resizedX) + 0.5) * Float(cropWidth)
                / Float(geometry.resizedWidth)
            )
          )
        )
        result[modelY * restorationSize + modelX] =
          cropMask[cropY * cropWidth + cropX] > 0.5 ? 1 : 0
      }
    }
    return result
  }

  private static func processEffects(
    restored: [Float],
    original: [Float],
    mask: [Float],
    width: Int,
    height: Int,
    effects: NativeRestoreEffects
  ) -> [Float] {
    guard mask.contains(where: { $0 > 0.5 }) else { return restored }
    let scale = max(1, min(4, effects.upscale))
    let workWidth = width * scale
    let workHeight = height * scale
    let base: [Float]
    let source: [Float]
    let workMask: [Float]
    if scale == 1 {
      base = restored
      source = original
      workMask = mask
    } else {
      base = resizePlanarBilinear(
        restored,
        sourceWidth: width,
        sourceHeight: height,
        destinationWidth: workWidth,
        destinationHeight: workHeight
      )
      source = resizePlanarBilinear(
        original,
        sourceWidth: width,
        sourceHeight: height,
        destinationWidth: workWidth,
        destinationHeight: workHeight
      )
      workMask = resizeMaskNearest(
        mask,
        sourceWidth: width,
        sourceHeight: height,
        destinationWidth: workWidth,
        destinationHeight: workHeight
      )
    }
    var processed = base
    if effects.texture > 0 {
      let small = maskedGaussianPlanar(
        source,
        mask: workMask,
        width: workWidth,
        height: workHeight,
        sigma: 0.7
      )
      let large = maskedGaussianPlanar(
        source,
        mask: workMask,
        width: workWidth,
        height: workHeight,
        sigma: 2
      )
      var candidate = processed
      for index in candidate.indices {
        candidate[index] = clamp01(
          processed[index] + (small[index] - large[index]) * effects.texture
        )
      }
      processed = maskedMix(
        base: processed,
        processed: candidate,
        mask: workMask
      )
    }
    if effects.detail > 0 {
      let candidate = adaptiveLumaContrast(
        processed,
        width: workWidth,
        height: workHeight,
        strength: effects.detail
      )
      processed = maskedMix(
        base: processed,
        processed: candidate,
        mask: workMask
      )
    }
    if effects.sharpen > 0 {
      let blurred = gaussianPlanar(
        processed,
        width: workWidth,
        height: workHeight,
        sigma: 1
      )
      var candidate = processed
      for index in candidate.indices {
        candidate[index] = clamp01(
          processed[index] * (1 + effects.sharpen)
            - blurred[index] * effects.sharpen
        )
      }
      processed = maskedMix(
        base: processed,
        processed: candidate,
        mask: workMask
      )
    }
    if effects.smoothing > 0 {
      let amount = min(1, effects.smoothing)
      let blurred = gaussianPlanar(
        processed,
        width: workWidth,
        height: workHeight,
        sigma: 1
      )
      var candidate = processed
      for index in candidate.indices {
        candidate[index] =
          processed[index] * (1 - amount) + blurred[index] * amount
      }
      processed = maskedMix(
        base: processed,
        processed: candidate,
        mask: workMask
      )
    }
    guard scale > 1 else { return processed }
    let reduced = downsamplePlanarArea(
      processed,
      sourceWidth: workWidth,
      sourceHeight: workHeight,
      scale: scale
    )
    return maskedMix(base: restored, processed: reduced, mask: mask)
  }

  /// Expert lane order:
  /// second 256px restoration -> normalized 4x enlargement -> temporal
  /// fusion -> bounded source-frequency recovery -> detail/sharpen -> area
  /// reduction. The caller blends this reduced result with the normal lane.
  private static func processExpertFourX(
    restored: [Float16],
    original: [Float16],
    geometries: [NativeClipGeometry],
    cropMasks: [[Float]]
  ) -> [Float16] {
    let frameCount = geometries.count
    let sourcePlane = restorationSize * restorationSize
    let sourceFrameElements = sourcePlane * 3
    guard frameCount > 0,
      restored.count == frameCount * sourceFrameElements,
      original.count == restored.count,
      cropMasks.count == frameCount
    else { return restored }

    let scale = 4
    let width = restorationSize * scale
    let height = restorationSize * scale
    let plane = width * height
    let frameElements = plane * 3

    // Resample only the valid independently-normalized crop, not its padding.
    // Every frame then occupies the same 4x coordinate system, which makes
    // neighbouring-frame fusion meaningful even while ROI size changes.
    func normalizedFrame(
      _ values: [Float16], frame: Int
    ) -> [Float] {
      let geometry = geometries[frame]
      let frameOffset = frame * sourceFrameElements
      var output = [Float](repeating: 0, count: frameElements)
      for y in 0..<height {
        let ny = (Float(y) + 0.5) / Float(height)
        let modelY = Float(geometry.padTop)
          + ny * Float(geometry.resizedHeight) - 0.5
        let clampedY = max(0, min(Float(restorationSize - 1), modelY))
        let y0 = Int(floor(clampedY))
        let y1 = min(restorationSize - 1, y0 + 1)
        let fy = clampedY - Float(y0)
        for x in 0..<width {
          let nx = (Float(x) + 0.5) / Float(width)
          let modelX = Float(geometry.padLeft)
            + nx * Float(geometry.resizedWidth) - 0.5
          let clampedX = max(0, min(Float(restorationSize - 1), modelX))
          let x0 = Int(floor(clampedX))
          let x1 = min(restorationSize - 1, x0 + 1)
          let fx = clampedX - Float(x0)
          let destination = y * width + x
          for channel in 0..<3 {
            let sourceOffset = frameOffset + channel * sourcePlane
            let upper = Float(values[sourceOffset + y0 * restorationSize + x0])
              * (1 - fx)
              + Float(values[sourceOffset + y0 * restorationSize + x1]) * fx
            let lower = Float(values[sourceOffset + y1 * restorationSize + x0])
              * (1 - fx)
              + Float(values[sourceOffset + y1 * restorationSize + x1]) * fx
            output[channel * plane + destination] = upper * (1 - fy) + lower * fy
          }
        }
      }
      return output
    }

    var result = [Float16]()
    result.reserveCapacity(restored.count)
    var restoredCache: [Int: [Float]] = [:]
    for frame in 0..<frameCount {
      for needed in [frame - 1, frame, frame + 1]
        where needed >= 0 && needed < frameCount
      {
        if restoredCache[needed] == nil {
          restoredCache[needed] = normalizedFrame(restored, frame: needed)
        }
      }
      let center = restoredCache[frame]!
      var fused = center
      var weights = [Float](repeating: 1, count: frameElements)
      for neighbour in [frame - 1, frame + 1]
        where neighbour >= 0 && neighbour < frameCount
      {
        guard let candidate = restoredCache[neighbour] else { continue }
        for index in 0..<frameElements {
          let delta = abs(candidate[index] - center[index])
          if delta < 0.05 {
            let weight: Float = 0.10 * (1 - delta / 0.05)
            fused[index] += candidate[index] * weight
            weights[index] += weight
          }
        }
      }
      for index in fused.indices {
        fused[index] /= weights[index]
      }

      // Build a reference frequency profile from the unmasked surroundings.
      // The source residual itself is never copied into the ROI: doing so can
      // restore the mosaic grid. Only the amount missing from the restored
      // image is inferred from the surrounding video's two frequency bands.
      let source = normalizedFrame(original, frame: frame)
      let geometry = geometries[frame]
      let cropMask = cropMasks[frame]
      let sourceMask = resizeMaskNearest(
        cropMask,
        sourceWidth: geometry.cropBox.width,
        sourceHeight: geometry.cropBox.height,
        destinationWidth: width,
        destinationHeight: height
      ).map { $0 > 0.5 ? Float(1) : Float(0) }
      let softMask = gaussianSingle(
        sourceMask,
        width: width,
        height: height,
        sigma: 8
      )
      let sourceFineLow = gaussianPlanar(
        source, width: width, height: height, sigma: 2
      )
      let sourceMidLow = gaussianPlanar(
        sourceFineLow, width: width, height: height, sigma: 6
      )
      let restoredFineLow = gaussianPlanar(
        fused, width: width, height: height, sigma: 2
      )
      let restoredMidLow = gaussianPlanar(
        restoredFineLow, width: width, height: height, sigma: 6
      )
      var corrected = fused
      let tileSize = 64
      let tilesX = (width + tileSize - 1) / tileSize
      let tilesY = (height + tileSize - 1) / tileSize
      let tileCount = tilesX * tilesY
      for channel in 0..<3 {
        let offset = channel * plane
        var sourceFineEnergy = [Float](repeating: 0, count: tileCount)
        var sourceMidEnergy = [Float](repeating: 0, count: tileCount)
        var restoredFineEnergy = [Float](repeating: 0, count: tileCount)
        var restoredMidEnergy = [Float](repeating: 0, count: tileCount)
        var outsideCount = [Float](repeating: 0, count: tileCount)
        var insideCount = [Float](repeating: 0, count: tileCount)
        for y in 0..<height {
          let tileY = min(tilesY - 1, y / tileSize)
          for x in 0..<width {
            let pixel = y * width + x
            let tile = tileY * tilesX + min(tilesX - 1, x / tileSize)
            let index = offset + pixel
            let sourceFine = source[index] - sourceFineLow[index]
            let sourceMid = sourceFineLow[index] - sourceMidLow[index]
            let restoredFine = fused[index] - restoredFineLow[index]
            let restoredMid = restoredFineLow[index] - restoredMidLow[index]
            if sourceMask[pixel] < 0.5 {
              sourceFineEnergy[tile] += sourceFine * sourceFine
              sourceMidEnergy[tile] += sourceMid * sourceMid
              outsideCount[tile] += 1
            } else {
              restoredFineEnergy[tile] += restoredFine * restoredFine
              restoredMidEnergy[tile] += restoredMid * restoredMid
              insideCount[tile] += 1
            }
          }
        }

        var fineGains = [Float](repeating: 1, count: tileCount)
        var midGains = [Float](repeating: 1, count: tileCount)
        for tileY in 0..<tilesY {
          for tileX in 0..<tilesX {
            let tile = tileY * tilesX + tileX
            guard insideCount[tile] >= 64 else { continue }
            var reference: Int?
            var bestDistance = Int.max
            for candidateY in 0..<tilesY {
              for candidateX in 0..<tilesX {
                let candidate = candidateY * tilesX + candidateX
                guard outsideCount[candidate] >= 64 else { continue }
                let dx = candidateX - tileX
                let dy = candidateY - tileY
                let distance = dx * dx + dy * dy
                if distance < bestDistance {
                  bestDistance = distance
                  reference = candidate
                }
              }
            }
            guard let reference else { continue }
            let sourceFineRMS = sqrt(
              sourceFineEnergy[reference] / outsideCount[reference]
            )
            let sourceMidRMS = sqrt(
              sourceMidEnergy[reference] / outsideCount[reference]
            )
            let restoredFineRMS = sqrt(
              restoredFineEnergy[tile] / insideCount[tile]
            )
            let restoredMidRMS = sqrt(
              restoredMidEnergy[tile] / insideCount[tile]
            )
            fineGains[tile] = max(
              1, min(1.8, sourceFineRMS / max(0.002, restoredFineRMS))
            )
            midGains[tile] = max(
              1, min(1.5, sourceMidRMS / max(0.002, restoredMidRMS))
            )
          }
        }

        // Bilinear interpolation of the tile gains prevents visible 64px
        // boundaries while still adapting to local lighting and texture.
        for y in 0..<height {
          let gridY = Float(y) / Float(tileSize) - 0.5
          let y0 = max(0, min(tilesY - 1, Int(floor(gridY))))
          let y1 = min(tilesY - 1, y0 + 1)
          let fy = max(0, min(1, gridY - Float(y0)))
          for x in 0..<width {
            let pixel = y * width + x
            guard sourceMask[pixel] > 0.5 else { continue }
            let gridX = Float(x) / Float(tileSize) - 0.5
            let x0 = max(0, min(tilesX - 1, Int(floor(gridX))))
            let x1 = min(tilesX - 1, x0 + 1)
            let fx = max(0, min(1, gridX - Float(x0)))
            func interpolated(_ gains: [Float]) -> Float {
              let upper = gains[y0 * tilesX + x0] * (1 - fx)
                + gains[y0 * tilesX + x1] * fx
              let lower = gains[y1 * tilesX + x0] * (1 - fx)
                + gains[y1 * tilesX + x1] * fx
              return upper * (1 - fy) + lower * fy
            }
            let index = offset + pixel
            let fine = fused[index] - restoredFineLow[index]
            let mid = restoredFineLow[index] - restoredMidLow[index]
            let amount = max(0, min(1, softMask[pixel]))
            corrected[index] = clamp01(
              fused[index]
                + fine * (interpolated(fineGains) - 1) * amount
                + mid * (interpolated(midGains) - 1) * amount
            )
          }
        }
      }

      // Retain the Expert lane's local detail treatment, but fixed
      // sharpness is deliberately absent; the adaptive band correction above
      // supplies only the energy missing relative to the surrounding video.
      let detailed = adaptiveLumaContrast(
        corrected,
        width: width,
        height: height,
        strength: 0.30
      )
      let reduced = downsamplePlanarArea(
        detailed,
        sourceWidth: width,
        sourceHeight: height,
        scale: scale
      )
      result.append(contentsOf: reduced.map(Float16.init))

      restoredCache = restoredCache.filter { key, _ in
        key >= frame && key <= frame + 2
      }
    }
    return result
  }

  private static func maskedMix(
    base: [Float],
    processed: [Float],
    mask: [Float]
  ) -> [Float] {
    let plane = mask.count
    guard base.count == processed.count, base.count == plane * 3 else {
      return base
    }
    var result = base
    for channel in 0..<3 {
      let offset = channel * plane
      for index in 0..<plane {
        let amount = max(0, min(1, mask[index]))
        result[offset + index] =
          base[offset + index] * (1 - amount)
          + processed[offset + index] * amount
      }
    }
    return result
  }

  private static func gaussianKernel(sigma: Float) -> [Float] {
    let radius = max(1, Int(ceil(Double(sigma * 3))))
    let denominator = 2 * sigma * sigma
    var kernel = (-radius...radius).map {
      exp(-Float($0 * $0) / denominator)
    }
    let total = kernel.reduce(0, +)
    for index in kernel.indices {
      kernel[index] /= total
    }
    return kernel
  }

  private static func gaussianSingle(
    _ input: [Float],
    width: Int,
    height: Int,
    sigma: Float
  ) -> [Float] {
    let kernel = gaussianKernel(sigma: sigma)
    let radius = kernel.count / 2
    guard input.count == width * height, width > 0, height > 0 else {
      return input
    }

    // Preserve the exact reflected-border separable Gaussian used before,
    // but hand the multiply/accumulate loops to Accelerate. Transposition
    // turns the vertical pass into the same contiguous row convolution and
    // avoids the cache-hostile scalar column loop that dominated Expert ROI.
    func convolveRows(
      _ source: [Float], rowWidth: Int, rowCount: Int
    ) -> [Float] {
      let paddedWidth = rowWidth + radius * 2
      var padded = [Float](
        repeating: 0,
        count: paddedWidth * rowCount
      )
      for row in 0..<rowCount {
        let sourceOffset = row * rowWidth
        let paddedOffset = row * paddedWidth
        for x in 0..<paddedWidth {
          let sourceX = reflected(x - radius, count: rowWidth)
          padded[paddedOffset + x] = source[sourceOffset + sourceX]
        }
      }
      var result = [Float](repeating: 0, count: rowWidth * rowCount)
      padded.withUnsafeBufferPointer { paddedBuffer in
        kernel.withUnsafeBufferPointer { kernelBuffer in
          result.withUnsafeMutableBufferPointer { resultBuffer in
            guard let paddedBase = paddedBuffer.baseAddress,
              let kernelBase = kernelBuffer.baseAddress,
              let resultBase = resultBuffer.baseAddress
            else { return }
            for row in 0..<rowCount {
              vDSP_conv(
                paddedBase.advanced(by: row * paddedWidth),
                1,
                kernelBase,
                1,
                resultBase.advanced(by: row * rowWidth),
                1,
                vDSP_Length(rowWidth),
                vDSP_Length(kernel.count)
              )
            }
          }
        }
      }
      return result
    }

    let horizontal = convolveRows(input, rowWidth: width, rowCount: height)
    var transposed = [Float](repeating: 0, count: input.count)
    vDSP_mtrans(
      horizontal, 1, &transposed, 1,
      vDSP_Length(height), vDSP_Length(width)
    )
    let verticalTransposed = convolveRows(
      transposed,
      rowWidth: height,
      rowCount: width
    )
    var output = [Float](repeating: 0, count: input.count)
    vDSP_mtrans(
      verticalTransposed, 1, &output, 1,
      vDSP_Length(width), vDSP_Length(height)
    )
    return output
  }

  private static func gaussianPlanar(
    _ input: [Float],
    width: Int,
    height: Int,
    sigma: Float
  ) -> [Float] {
    let plane = width * height
    var result = [Float](repeating: 0, count: plane * 3)
    for channel in 0..<3 {
      let offset = channel * plane
      let blurred = gaussianSingle(
        Array(input[offset..<(offset + plane)]),
        width: width,
        height: height,
        sigma: sigma
      )
      result.replaceSubrange(offset..<(offset + plane), with: blurred)
    }
    return result
  }

  private static func maskedGaussianPlanar(
    _ input: [Float],
    mask: [Float],
    width: Int,
    height: Int,
    sigma: Float
  ) -> [Float] {
    let plane = width * height
    let blurredMask = gaussianSingle(
      mask,
      width: width,
      height: height,
      sigma: sigma
    )
    var result = [Float](repeating: 0, count: plane * 3)
    for channel in 0..<3 {
      let offset = channel * plane
      var weighted = [Float](repeating: 0, count: plane)
      for index in 0..<plane {
        weighted[index] = input[offset + index] * mask[index]
      }
      let blurred = gaussianSingle(
        weighted,
        width: width,
        height: height,
        sigma: sigma
      )
      for index in 0..<plane {
        result[offset + index] =
          blurred[index] / max(blurredMask[index], 1e-6)
      }
    }
    return result
  }

  /// CLAHE-style 8x8 luminance equalization. Keeping the operation on luma
  /// preserves chroma while matching the Python detail control's local
  /// contrast semantics.
  private static func adaptiveLumaContrast(
    _ input: [Float],
    width: Int,
    height: Int,
    strength: Float
  ) -> [Float] {
    let plane = width * height
    guard input.count == plane * 3 else { return input }
    var luma = [Float](repeating: 0, count: plane)
    for index in 0..<plane {
      luma[index] =
        input[index] * 0.2126
        + input[plane + index] * 0.7152
        + input[2 * plane + index] * 0.0722
    }
    let columns = 8
    let rows = 8
    var tables = [Float](
      repeating: 0,
      count: columns * rows * 256
    )
    let clipLimit = 1 + min(1, max(0, strength)) * 2
    for tileY in 0..<rows {
      let top = tileY * height / rows
      let bottom = (tileY + 1) * height / rows
      for tileX in 0..<columns {
        let left = tileX * width / columns
        let right = (tileX + 1) * width / columns
        let pixelCount = max(1, (right - left) * (bottom - top))
        let limit = max(1, Int(clipLimit * Float(pixelCount) / 256))
        var histogram = [Int](repeating: 0, count: 256)
        for y in top..<bottom {
          for x in left..<right {
            let bin = min(255, max(0, Int(luma[y * width + x] * 255)))
            histogram[bin] += 1
          }
        }
        var excess = 0
        for bin in histogram.indices where histogram[bin] > limit {
          excess += histogram[bin] - limit
          histogram[bin] = limit
        }
        let uniform = excess / 256
        let remainder = excess % 256
        for bin in histogram.indices {
          histogram[bin] += uniform + (bin < remainder ? 1 : 0)
        }
        let tableOffset = (tileY * columns + tileX) * 256
        var cumulative = 0
        for bin in histogram.indices {
          cumulative += histogram[bin]
          tables[tableOffset + bin] =
            min(1, Float(cumulative) / Float(pixelCount))
        }
      }
    }
    var result = input
    let tileWidth = Float(width) / Float(columns)
    let tileHeight = Float(height) / Float(rows)
    for y in 0..<height {
      let tileY = (Float(y) + 0.5) / tileHeight - 0.5
      let y0 = max(0, min(rows - 1, Int(floor(tileY))))
      let y1 = min(rows - 1, y0 + 1)
      let fy = max(0, min(1, tileY - Float(y0)))
      for x in 0..<width {
        let tileX = (Float(x) + 0.5) / tileWidth - 0.5
        let x0 = max(0, min(columns - 1, Int(floor(tileX))))
        let x1 = min(columns - 1, x0 + 1)
        let fx = max(0, min(1, tileX - Float(x0)))
        let index = y * width + x
        let bin = min(255, max(0, Int(luma[index] * 255)))
        func table(_ tx: Int, _ ty: Int) -> Float {
          tables[(ty * columns + tx) * 256 + bin]
        }
        let upper = table(x0, y0) * (1 - fx) + table(x1, y0) * fx
        let lower = table(x0, y1) * (1 - fx) + table(x1, y1) * fx
        let equalized = upper * (1 - fy) + lower * fy
        let mixed = luma[index] * (1 - strength) + equalized * strength
        let delta = mixed - luma[index]
        result[index] = clamp01(input[index] + delta)
        result[plane + index] = clamp01(input[plane + index] + delta)
        result[2 * plane + index] =
          clamp01(input[2 * plane + index] + delta)
      }
    }
    return result
  }

  private static func resizePlanarBilinear(
    _ input: [Float],
    sourceWidth: Int,
    sourceHeight: Int,
    destinationWidth: Int,
    destinationHeight: Int
  ) -> [Float] {
    let sourcePlane = sourceWidth * sourceHeight
    let destinationPlane = destinationWidth * destinationHeight
    var output = [Float](repeating: 0, count: destinationPlane * 3)
    for y in 0..<destinationHeight {
      let sourceY =
        (Float(y) + 0.5) * Float(sourceHeight) / Float(destinationHeight)
        - 0.5
      let y0 = max(0, min(sourceHeight - 1, Int(floor(sourceY))))
      let y1 = min(sourceHeight - 1, y0 + 1)
      let fy = max(0, min(1, sourceY - Float(y0)))
      for x in 0..<destinationWidth {
        let sourceX =
          (Float(x) + 0.5) * Float(sourceWidth) / Float(destinationWidth)
          - 0.5
        let x0 = max(0, min(sourceWidth - 1, Int(floor(sourceX))))
        let x1 = min(sourceWidth - 1, x0 + 1)
        let fx = max(0, min(1, sourceX - Float(x0)))
        let destinationIndex = y * destinationWidth + x
        for channel in 0..<3 {
          let offset = channel * sourcePlane
          let upper =
            input[offset + y0 * sourceWidth + x0] * (1 - fx)
            + input[offset + y0 * sourceWidth + x1] * fx
          let lower =
            input[offset + y1 * sourceWidth + x0] * (1 - fx)
            + input[offset + y1 * sourceWidth + x1] * fx
          output[channel * destinationPlane + destinationIndex] =
            upper * (1 - fy) + lower * fy
        }
      }
    }
    return output
  }

  private static func resizeMaskNearest(
    _ input: [Float],
    sourceWidth: Int,
    sourceHeight: Int,
    destinationWidth: Int,
    destinationHeight: Int
  ) -> [Float] {
    var output = [Float](
      repeating: 0,
      count: destinationWidth * destinationHeight
    )
    for y in 0..<destinationHeight {
      let sourceY = min(
        sourceHeight - 1,
        y * sourceHeight / destinationHeight
      )
      for x in 0..<destinationWidth {
        let sourceX = min(
          sourceWidth - 1,
          x * sourceWidth / destinationWidth
        )
        output[y * destinationWidth + x] =
          input[sourceY * sourceWidth + sourceX]
      }
    }
    return output
  }

  private static func downsamplePlanarArea(
    _ input: [Float],
    sourceWidth: Int,
    sourceHeight: Int,
    scale: Int
  ) -> [Float] {
    let width = sourceWidth / scale
    let height = sourceHeight / scale
    let sourcePlane = sourceWidth * sourceHeight
    let destinationPlane = width * height
    var output = [Float](repeating: 0, count: destinationPlane * 3)
    let divisor = Float(scale * scale)
    for channel in 0..<3 {
      let sourceOffset = channel * sourcePlane
      let destinationOffset = channel * destinationPlane
      for y in 0..<height {
        for x in 0..<width {
          var sum: Float = 0
          for innerY in 0..<scale {
            let row = (y * scale + innerY) * sourceWidth
            for innerX in 0..<scale {
              sum += input[
                sourceOffset + row + x * scale + innerX
              ]
            }
          }
          output[destinationOffset + y * width + x] = sum / divisor
        }
      }
    }
    return output
  }

  @inline(__always)
  private static func clamp01(_ value: Float) -> Float {
    max(0, min(1, value))
  }

  private static func makeCompositeAxes(
    geometry: NativeClipGeometry
  ) -> (x: NativeSamplingAxis, y: NativeSamplingAxis) {
    func axis(
      count: Int,
      pad: Int,
      resizedCount: Int
    ) -> NativeSamplingAxis {
      var lower = [Int](repeating: 0, count: count)
      var upper = lower
      var fraction = [Float](repeating: 0, count: count)
      for index in 0..<count {
        let restored =
          Float(pad)
          + (Float(index) + 0.5) * Float(resizedCount) / Float(count)
          - 0.5
        let clamped = max(0, min(Float(restorationSize - 1), restored))
        lower[index] = Int(floor(clamped))
        upper[index] = min(restorationSize - 1, lower[index] + 1)
        fraction[index] = clamped - Float(lower[index])
      }
      return NativeSamplingAxis(
        lower: lower,
        upper: upper,
        fraction: fraction
      )
    }
    return (
      x: axis(
        count: geometry.cropBox.width,
        pad: geometry.padLeft,
        resizedCount: geometry.resizedWidth
      ),
      y: axis(
        count: geometry.cropBox.height,
        pad: geometry.padTop,
        resizedCount: geometry.resizedHeight
      )
    )
  }

  private static func correctPasteColour(
    _ output: CVPixelBuffer, source: CVPixelBuffer, crop: IntBox, mask: [Float], alpha: [Float], rim: Int
  ) {
    guard output !== source, CVPixelBufferGetWidth(output) == CVPixelBufferGetWidth(source),
      CVPixelBufferGetHeight(output) == CVPixelBufferGetHeight(source), crop.left >= 0, crop.top >= 0,
      crop.right < CVPixelBufferGetWidth(output), crop.bottom < CVPixelBufferGetHeight(output)
    else { return }
    CVPixelBufferLockBaseAddress(source, .readOnly)
    CVPixelBufferLockBaseAddress(output, [])
    defer {
      CVPixelBufferUnlockBaseAddress(output, [])
      CVPixelBufferUnlockBaseAddress(source, .readOnly)
    }
    guard let sourceBase = CVPixelBufferGetBaseAddress(source), let outputBase = CVPixelBufferGetBaseAddress(output)
    else { return }
    ROIRefineRestorationColour.correctPaste(
      outputBase.assumingMemoryBound(to: UInt8.self), outputRowBytes: CVPixelBufferGetBytesPerRow(output),
      source: sourceBase.assumingMemoryBound(to: UInt8.self), sourceRowBytes: CVPixelBufferGetBytesPerRow(source),
      left: crop.left, top: crop.top, width: crop.width, height: crop.height, mask: mask, alpha: alpha, rim: rim)
  }

  private func composite(
    source: CVPixelBuffer,
    restored: [Float16],
    enhancerBase: [Float16]?,
    restorationBase: [Float16]?,
    restoredOffset: Int,
    geometry: NativeClipGeometry,
    hardMask: [Float],
    plan: NativeCompositePlan,
    enhancedFrame: NativeEnhancerFrame?,
    expertContext: NativeExpertROIContext?,
    expertFrameIndex: Int
  ) throws -> CVPixelBuffer {
    let output = try allocateOutputBuffer(context: "composite")
    CVPixelBufferLockBaseAddress(source, .readOnly)
    CVPixelBufferLockBaseAddress(output, [])
    defer {
      CVPixelBufferUnlockBaseAddress(output, [])
      CVPixelBufferUnlockBaseAddress(source, .readOnly)
    }
    guard let sourceBase = CVPixelBufferGetBaseAddress(source),
      let outputBase = CVPixelBufferGetBaseAddress(output)
    else {
      throw NativePreviewError.pixelBuffer("composite base address unavailable")
    }
    let width = CVPixelBufferGetWidth(source)
    let height = CVPixelBufferGetHeight(source)
    let sourceRowBytes = CVPixelBufferGetBytesPerRow(source)
    let outputRowBytes = CVPixelBufferGetBytesPerRow(output)
    for y in 0..<height {
      memcpy(
        outputBase.advanced(by: y * outputRowBytes),
        sourceBase.advanced(by: y * sourceRowBytes),
        min(sourceRowBytes, outputRowBytes)
      )
    }
    let plane = restorationSize * restorationSize
    let destination = outputBase.assumingMemoryBound(to: UInt8.self)
    let cropWidth = geometry.cropBox.width
    let cropHeight = geometry.cropBox.height
    let validEnhancer: NativeEnhancerFrame?
    if let enhancedFrame,
      let enhancerBase,
      let restorationBase,
      enhancedFrame.output.width > 0,
      enhancedFrame.output.height > 0,
      enhancedFrame.output.pixels.count
        == enhancedFrame.output.width * enhancedFrame.output.height * 3,
      enhancerBase.count >= restoredOffset + plane * 3,
      restorationBase.count >= restoredOffset + plane * 3
    {
      validEnhancer = enhancedFrame
    } else {
      validEnhancer = nil
    }
    var enhancerX0 = [Int](
      repeating: 0,
      count: validEnhancer == nil ? 0 : cropWidth
    )
    var enhancerX1 = enhancerX0
    var enhancerXFraction = [Float](
      repeating: 0,
      count: validEnhancer == nil ? 0 : cropWidth
    )
    var enhancerY0 = [Int](
      repeating: 0,
      count: validEnhancer == nil ? 0 : cropHeight
    )
    var enhancerY1 = enhancerY0
    var enhancerYFraction = [Float](
      repeating: 0,
      count: validEnhancer == nil ? 0 : cropHeight
    )
    if let validEnhancer {
      for cropX in 0..<cropWidth {
        let restoredX = Float(plan.x.lower[cropX]) + plan.x.fraction[cropX]
        let enhancerX = (restoredX + 0.5)
          * Float(validEnhancer.output.width)
          / Float(restorationSize) - 0.5
        let clampedX = max(
          0,
          min(Float(validEnhancer.output.width - 1), enhancerX)
        )
        let lowerX = Int(floor(clampedX))
        enhancerX0[cropX] = lowerX
        enhancerX1[cropX] = min(
          validEnhancer.output.width - 1,
          lowerX + 1
        )
        enhancerXFraction[cropX] = clampedX - Float(lowerX)
      }
      for cropY in 0..<cropHeight {
        let restoredY = Float(plan.y.lower[cropY]) + plan.y.fraction[cropY]
        let enhancerY = (restoredY + 0.5)
          * Float(validEnhancer.output.height)
          / Float(restorationSize) - 0.5
        let clampedY = max(
          0,
          min(Float(validEnhancer.output.height - 1), enhancerY)
        )
        let lowerY = Int(floor(clampedY))
        enhancerY0[cropY] = lowerY
        enhancerY1[cropY] = min(
          validEnhancer.output.height - 1,
          lowerY + 1
        )
        enhancerYFraction[cropY] = clampedY - Float(lowerY)
      }
    }
    let enhancerBlendMask = validEnhancer == nil
      ? (expertContext == nil ? [] : Self.createEnhancerBlendMask(
          hardMask,
          width: cropWidth,
          height: cropHeight
        ))
      : Self.createEnhancerBlendMask(
        hardMask,
        width: cropWidth,
        height: cropHeight,
        featherFraction: validEnhancer?.featherFraction ?? 0
      )
    for cropY in 0..<geometry.cropBox.height {
      let sourceY = geometry.cropBox.top + cropY
      let upperRow = plan.y.lower[cropY] * restorationSize
      let lowerRow = plan.y.upper[cropY] * restorationSize
      let fy = plan.y.fraction[cropY]
      for cropX in 0..<geometry.cropBox.width {
        let alpha = plan.blendMask[
          cropY * geometry.cropBox.width + cropX
        ]
        guard alpha > 1e-4 else { continue }
        let sourceX = geometry.cropBox.left + cropX
        guard sourceX >= 0, sourceX < width, sourceY >= 0, sourceY < height
        else { continue }
        let pixel = destination.advanced(
          by: sourceY * outputRowBytes + sourceX * 4
        )
        let leftX = plan.x.lower[cropX]
        let rightX = plan.x.upper[cropX]
        let fx = plan.x.fraction[cropX]
        @inline(__always)
        func sample(_ values: [Float16], _ offset: Int) -> Float {
          let upper =
            Float(values[restoredOffset + offset + upperRow + leftX])
              * (1 - fx)
            + Float(values[
              restoredOffset + offset + upperRow + rightX
            ]) * fx
          let lower =
            Float(values[restoredOffset + offset + lowerRow + leftX])
              * (1 - fx)
            + Float(values[
              restoredOffset + offset + lowerRow + rightX
            ]) * fx
          return upper * (1 - fy) + lower * fy
        }
        @inline(__always)
        func sampleEnhanced(_ channel: Int) -> Float {
          guard let validEnhancer else { return 0 }
          let output = validEnhancer.output
          let enhancerPlane = output.width * output.height
          let upperRow = enhancerY0[cropY] * output.width
          let lowerRow = enhancerY1[cropY] * output.width
          let leftX = enhancerX0[cropX]
          let rightX = enhancerX1[cropX]
          let fx = enhancerXFraction[cropX]
          let fy = enhancerYFraction[cropY]
          let offset = channel * enhancerPlane
          let upper =
            Float(output.pixels[offset + upperRow + leftX]) * (1 - fx)
            + Float(output.pixels[offset + upperRow + rightX]) * fx
          let lower =
            Float(output.pixels[offset + lowerRow + leftX]) * (1 - fx)
            + Float(output.pixels[offset + lowerRow + rightX]) * fx
          return upper * (1 - fy) + lower * fy
        }
        let enhancerAmount = validEnhancer == nil
          ? 0
          : validEnhancer!.coversCompositeBlend ? 1 : enhancerBlendMask[cropY * cropWidth + cropX]
        @inline(__always)
        func outputValue(_ channel: Int) -> Float {
          let channelOffset = channel * plane
          var base = sample(restored, channelOffset)
          if let expertContext,
            expertContext.geometries.indices.contains(expertFrameIndex)
          {
            let frameElements = plane * 3
            let nx = (Float(cropX) + 0.5) / Float(max(1, cropWidth))
            let ny = (Float(cropY) + 0.5) / Float(max(1, cropHeight))
            @inline(__always) func expertSample(_ x: Float, _ y: Float) -> Float {
              let modelX = x * Float(restorationSize) - 0.5
              let modelY = y * Float(restorationSize) - 0.5
              let clampedX = max(0, min(Float(restorationSize - 1), modelX))
              let clampedY = max(0, min(Float(restorationSize - 1), modelY))
              let x0 = Int(floor(clampedX))
              let y0 = Int(floor(clampedY))
              let x1 = min(restorationSize - 1, x0 + 1)
              let y1 = min(restorationSize - 1, y0 + 1)
              let fx = clampedX - Float(x0)
              let fy = clampedY - Float(y0)
              let offset = expertFrameIndex * frameElements + channelOffset
              let upper = Float(expertContext.processed[offset + y0 * restorationSize + x0])
                * (1 - fx)
                + Float(expertContext.processed[offset + y0 * restorationSize + x1]) * fx
              let lower = Float(expertContext.processed[offset + y1 * restorationSize + x0])
                * (1 - fx)
                + Float(expertContext.processed[offset + y1 * restorationSize + x1]) * fx
              return upper * (1 - fy) + lower * fy
            }
            let expert = expertSample(nx, ny)
            let expertAmount = enhancerBlendMask.isEmpty
              ? 1
              : enhancerBlendMask[cropY * cropWidth + cropX]
            base += (expert - base) * 0.75 * expertAmount
          }
          guard enhancerAmount > 0,
            let validEnhancer,
            let enhancerBase,
            let restorationBase
          else { return base }
          if validEnhancer.directReplacement {
            return max(
              0,
              min(
                1,
                base + (sampleEnhanced(channel) - base)
                  * validEnhancer.strength * enhancerAmount
              )
            )
          }
          let lowEnhanced = sample(enhancerBase, channelOffset)
          let unenhanced = sample(restorationBase, channelOffset)
          let highEnhanced = unenhanced
            + (sampleEnhanced(channel) - unenhanced) * validEnhancer.strength
          return max(
            0,
            min(
              1,
              base + (highEnhanced - lowEnhanced) * enhancerAmount
            )
          )
        }
        let restoredBlue = outputValue(2) * 255
        let restoredGreen = outputValue(1) * 255
        let restoredRed = outputValue(0) * 255
        pixel[0] = UInt8(max(0, min(255, Int(Float(pixel[0]) * (1 - alpha) + restoredBlue * alpha))))
        pixel[1] = UInt8(max(0, min(255, Int(Float(pixel[1]) * (1 - alpha) + restoredGreen * alpha))))
        pixel[2] = UInt8(max(0, min(255, Int(Float(pixel[2]) * (1 - alpha) + restoredRed * alpha))))
        pixel[3] = 255
      }
    }
    // Pool buffers start untagged. Without the decoder's colour attachments
    // the writer would treat composited frames differently from the
    // untouched frames around them and shift their levels.
    CVBufferPropagateAttachments(source, output)
    return output
  }

  /// Inward-only feather for the high-resolution residual. Values outside the
  /// detector mask stay exactly zero; only the inner few pixels are tapered,
  /// preventing a one-pixel enhancer seam from flickering with mask motion.
  /// SwiftVR re-synthesizes texture for every frame, and inside the ROI that
  /// added about 13% to frame-to-frame jitter (a boiling texture, not seams).
  /// Each output pixel is averaged with the same pixel of the neighbouring
  /// frames where the BasicVSR++ base barely changed there, carrying the base
  /// difference along. Where the base moved, the weight falls to zero and the
  /// pixel keeps its own frame. On a real export this removed about 98% of
  /// the added jitter and kept about 87% of SwiftVR's change.
  /// The rectangle around every crop of a scene, inside the frame, where the
  /// SwiftVR temporal noise filter runs.
  private static func swiftVRFilterRegion(
    _ geometries: [NativeClipGeometry], frame: CVPixelBuffer,
    minimumWidth: Int = 160, minimumHeight: Int = 64
  ) -> IntBox? {
    guard let first = geometries.first else { return nil }
    let frameWidth = CVPixelBufferGetWidth(frame)
    let frameHeight = CVPixelBufferGetHeight(frame)
    var left = first.cropBox.left, top = first.cropBox.top
    var right = first.cropBox.right, bottom = first.cropBox.bottom
    for geometry in geometries.dropFirst() {
      left = min(left, geometry.cropBox.left)
      top = min(top, geometry.cropBox.top)
      right = max(right, geometry.cropBox.right)
      bottom = max(bottom, geometry.cropBox.bottom)
    }
    left = max(0, left)
    top = max(0, top)
    right = min(frameWidth - 1, right)
    bottom = min(frameHeight - 1, bottom)
    // The filter's 4:2:0 frames need an even size of at least 160x64.
    func fit(_ lower: inout Int, _ upper: inout Int, minimum: Int, limit: Int) {
      while upper - lower + 1 < minimum || !(upper - lower + 1).isMultiple(of: 2) {
        if upper < limit - 1 {
          upper += 1
        } else if lower > 0 {
          lower -= 1
        } else {
          return
        }
      }
    }
    fit(&left, &right, minimum: minimumWidth, limit: frameWidth)
    fit(&top, &bottom, minimum: minimumHeight, limit: frameHeight)
    let box = IntBox(left: left, top: top, right: right, bottom: bottom)
    guard box.width >= minimumWidth, box.height >= minimumHeight,
      box.width.isMultiple(of: 2), box.height.isMultiple(of: 2)
    else { return nil }
    return box
  }

  private static func roiDistillFilterRegion(
    _ geometries: [NativeClipGeometry], frame: CVPixelBuffer
  ) -> IntBox? {
    guard let minimum = VTTemporalNoiseFilterConfiguration.minimumDimensions,
      let region = swiftVRFilterRegion(geometries, frame: frame,
      minimumWidth: max(160, Int(minimum.width)), minimumHeight: max(64, Int(minimum.height))),
      SwiftVRTemporalNoiseFilter.supports(width: region.width, height: region.height)
    else { return nil }
    return region
  }

  /// Blends the filtered rectangle back into a composited frame with the
  /// weights SwiftVR itself was blended in with.
  private func applySwiftVRFilter(
    _ filter: SwiftVRTemporalNoiseFilter, index: Int, region: IntBox,
    into frame: CVPixelBuffer, geometry: NativeClipGeometry, hardMask: [Float],
    exclusiveWeights: [Float]? = nil, featherFraction: Float = 0.04,
    restrictToEnhancerMask: Bool = false
  ) async throws {
    let filtered = try await filter.filtered(index)
    let crop = geometry.cropBox
    // CELF: the scene's own exclusive weights, so the filtered pixels never
    // spill onto a neighbouring mosaic's restoration.
    let enhancerMask = Self.createEnhancerBlendMask(
      hardMask, width: crop.width, height: crop.height, featherFraction: featherFraction)
    let weights: [Float]
    if restrictToEnhancerMask, let exclusiveWeights {
      weights = SwiftVRTemporalNoiseFilter.blendWeights(enhancer: enhancerMask, ownership: exclusiveWeights)
    } else {
      weights = exclusiveWeights ?? enhancerMask
    }
    Self.blend(filtered, region: region, into: frame, crop: crop, weights: weights)
  }

  private static func blend(
    _ filtered: CVPixelBuffer, region: IntBox, into frame: CVPixelBuffer,
    crop: IntBox, weights: [Float]
  ) {
    SwiftVRTemporalNoiseFilter.blend(filtered, left: region.left, top: region.top,
      into: frame, cropLeft: crop.left, cropTop: crop.top,
      cropWidth: crop.width, cropHeight: crop.height, weights: weights)
  }

  /// How one frame's restoration grid and SwiftVR's smoothed view both see
  /// the frame, per axis: grid = scale * frame + offset (pixel centres).
  private typealias SwiftVRView = ROIEnhancerSmoothedView

  /// Averages each frame's grid placement over `window` frames of the scene.
  private static func smoothedSwiftVRViews(
    _ geometries: [NativeClipGeometry], window: Int, frameIndices: [Int]? = nil
  ) -> [SwiftVRView] {
    // Matches makeModelInputAxes: grid centre g samples frame
    // cropStart + (g - pad + 0.5) * crop / resized - 0.5.
    let placements = geometries.map { geometry -> ROIEnhancerGridPlacement in
      let scaleX = Float(geometry.resizedWidth) / Float(geometry.cropBox.width)
      let scaleY = Float(geometry.resizedHeight) / Float(geometry.cropBox.height)
      return ROIEnhancerGridPlacement(
        scaleX: scaleX,
        offsetX: Float(geometry.padLeft) - 0.5 - (Float(geometry.cropBox.left) - 0.5) * scaleX,
        scaleY: scaleY,
        offsetY: Float(geometry.padTop) - 0.5 - (Float(geometry.cropBox.top) - 0.5) * scaleY
      )
    }
    return ROIEnhancerFrameSmoothing.views(
      placements: placements, window: window, frameIndices: frameIndices)
  }

  /// Planar RGB `side`px crops sampled straight from the source frames, each showing what that frame's 256px
  /// restoration grid shows (its smoothed view when `views` is given; grid = scale * frame + offset), so the
  /// crop keeps the source's own resolution instead of the 256 grid's. Unlike the grid there is no mirrored
  /// padding: outside the crop box the frame itself is sampled, clamped at its edges. Each output pixel averages
  /// up to 3x3 bilinear taps over its footprint, so a crop larger than `side` is reduced without aliasing.
  private static func sourceGridView(
    sources: [CVPixelBuffer], geometries: [NativeClipGeometry], views: [SwiftVRView]?, side: Int
  ) -> [Float16] {
    let plane = side * side
    var output = [Float16](repeating: 0, count: sources.count * 3 * plane)
    let gridPerPixel = Float(restorationSize) / Float(side)
    for (frame, source) in sources.enumerated() {
      let geometry = geometries[frame]
      let scaleX: Float, offsetX: Float, scaleY: Float, offsetY: Float
      if let view = views?[frame] {
        (scaleX, offsetX, scaleY, offsetY) = (view.smoothScaleX, view.smoothOffsetX, view.smoothScaleY, view.smoothOffsetY)
      } else {   // as smoothedSwiftVRViews' placements
        scaleX = Float(geometry.resizedWidth) / Float(geometry.cropBox.width)
        scaleY = Float(geometry.resizedHeight) / Float(geometry.cropBox.height)
        offsetX = Float(geometry.padLeft) - 0.5 - (Float(geometry.cropBox.left) - 0.5) * scaleX
        offsetY = Float(geometry.padTop) - 0.5 - (Float(geometry.cropBox.top) - 0.5) * scaleY
      }
      // output pixel centre -> grid position -> frame position; footprint in frame pixels per output pixel
      let frameXs = (0..<side).map { ((Float($0) + 0.5) * gridPerPixel - 0.5 - offsetX) / scaleX }
      let frameYs = (0..<side).map { ((Float($0) + 0.5) * gridPerPixel - 0.5 - offsetY) / scaleY }
      let footprintX = gridPerPixel / scaleX, footprintY = gridPerPixel / scaleY
      let tapsX = min(3, max(1, Int(footprintX.rounded(.up)))), tapsY = min(3, max(1, Int(footprintY.rounded(.up))))
      CVPixelBufferLockBaseAddress(source, .readOnly)
      defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
      let width = CVPixelBufferGetWidth(source)
      let height = CVPixelBufferGetHeight(source)
      let row = CVPixelBufferGetBytesPerRow(source)
      let pixels = CVPixelBufferGetBaseAddress(source)!.assumingMemoryBound(to: UInt8.self)
      let base = frame * 3 * plane
      output.withUnsafeMutableBufferPointer { target in
        DispatchQueue.concurrentPerform(iterations: side) { y in
          for x in 0..<side {
            var sum: (Float, Float, Float) = (0, 0, 0)
            for ty in 0..<tapsY {
              let fy = max(0, min(Float(height - 1),
                frameYs[y] + (Float(ty) + 0.5) / Float(tapsY) * footprintY - footprintY / 2))
              let y0 = Int(fy), y1 = min(height - 1, y0 + 1), wy = fy - Float(y0)
              for tx in 0..<tapsX {
                let fx = max(0, min(Float(width - 1),
                  frameXs[x] + (Float(tx) + 0.5) / Float(tapsX) * footprintX - footprintX / 2))
                let x0 = Int(fx), x1 = min(width - 1, x0 + 1), wx = fx - Float(x0)
                @inline(__always)
                func sample(_ byte: Int) -> Float {
                  let top = Float(pixels[y0 * row + x0 * 4 + byte]) * (1 - wx)
                    + Float(pixels[y0 * row + x1 * 4 + byte]) * wx
                  let bottom = Float(pixels[y1 * row + x0 * 4 + byte]) * (1 - wx)
                    + Float(pixels[y1 * row + x1 * 4 + byte]) * wx
                  return top * (1 - wy) + bottom * wy
                }
                // BGRA: red is byte 2, blue byte 0.
                sum = (sum.0 + sample(2), sum.1 + sample(1), sum.2 + sample(0))
              }
            }
            let scale = 1 / (255 * Float(tapsX * tapsY))
            let index = base + y * side + x
            target[index] = Float16(sum.0 * scale)
            target[plane + index] = Float16(sum.1 * scale)
            target[2 * plane + index] = Float16(sum.2 * scale)
          }
        }
      }
    }
    return output
  }

  /// Resamples each 256px restoration grid into its smoothed view. Outside
  /// the crop, the grid holds a mirror image of the crop whose seams move
  /// with the crop; the view shows the source frame there instead, blended
  /// in over 4 grid pixels at the crop edge.
  private static func reframeForSwiftVR(
    _ restored: [Float16], views: [SwiftVRView], geometries: [NativeClipGeometry],
    sources: [CVPixelBuffer], preserveIdentity: Bool = false
  ) -> [Float16] {
    let side = restorationSize
    let plane = side * side
    var output = restored
    for (frame, view) in views.enumerated() {
      if preserveIdentity,
        view.scaleX == view.smoothScaleX, view.offsetX == view.smoothOffsetX,
        view.scaleY == view.smoothScaleY, view.offsetY == view.smoothOffsetY {
        continue
      }
      let geometry = geometries[frame]
      // Smoothed grid -> frame (pixel centres) -> this frame's grid.
      let frameXs = (0..<side).map { (Float($0) - view.smoothOffsetX) / view.smoothScaleX }
      let frameYs = (0..<side).map { (Float($0) - view.smoothOffsetY) / view.smoothScaleY }
      let xs = frameXs.map { $0 * view.scaleX + view.offsetX }
      let ys = frameYs.map { $0 * view.scaleY + view.offsetY }
      let base = frame * 3 * plane
      resample(restored, sourceOffset: base, sourceSide: side, xs: xs, ys: ys,
        into: &output, targetOffset: base, targetSide: side)
      // Weight of the restoration: 1 inside the crop, 0 outside.
      func inside(_ grid: [Float], pad: Int, count: Int) -> [Float] {
        grid.map { position in
          let distance = min(position - Float(pad), Float(pad + count - 1) - position)
          return max(0, min(1, (distance + 0.5) / 4))
        }
      }
      let weightX = inside(xs, pad: geometry.padLeft, count: geometry.resizedWidth)
      let weightY = inside(ys, pad: geometry.padTop, count: geometry.resizedHeight)
      blendSource(
        sources[frame], frameXs: frameXs, frameYs: frameYs,
        weightX: weightX, weightY: weightY, into: &output, offset: base)
    }
    return output
  }

  /// Blends bilinear source-frame samples (BGRA) into a planar RGB view
  /// wherever the restoration weight is below 1.
  private static func blendSource(
    _ source: CVPixelBuffer, frameXs: [Float], frameYs: [Float],
    weightX: [Float], weightY: [Float], into output: inout [Float16], offset: Int
  ) {
    let side = restorationSize
    let plane = side * side
    CVPixelBufferLockBaseAddress(source, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
    let width = CVPixelBufferGetWidth(source)
    let height = CVPixelBufferGetHeight(source)
    let row = CVPixelBufferGetBytesPerRow(source)
    let pixels = CVPixelBufferGetBaseAddress(source)!.assumingMemoryBound(to: UInt8.self)
    output.withUnsafeMutableBufferPointer { target in
      DispatchQueue.concurrentPerform(iterations: side) { y in
        let fy = max(0, min(Float(height - 1), frameYs[y]))
        let y0 = Int(fy)
        let y1 = min(height - 1, y0 + 1)
        let wy = fy - Float(y0)
        for x in 0..<side {
          let weight = weightX[x] * weightY[y]
          guard weight < 1 else { continue }
          let fx = max(0, min(Float(width - 1), frameXs[x]))
          let x0 = Int(fx)
          let x1 = min(width - 1, x0 + 1)
          let wx = fx - Float(x0)
          for channel in 0..<3 {
            // BGRA: red is byte 2, blue byte 0.
            let byte = 2 - channel
            let top = Float(pixels[y0 * row + x0 * 4 + byte]) * (1 - wx)
              + Float(pixels[y0 * row + x1 * 4 + byte]) * wx
            let bottom = Float(pixels[y1 * row + x0 * 4 + byte]) * (1 - wx)
              + Float(pixels[y1 * row + x1 * 4 + byte]) * wx
            let value = (top * (1 - wy) + bottom * wy) / 255
            let index = offset + channel * plane + y * side + x
            target[index] = Float16(Float(target[index]) * weight + value * (1 - weight))
          }
        }
      }
    }
  }

  /// Maps a SwiftVR frame from its smoothed view back to the frame's own
  /// grid at SwiftVR's output size.
  private static func mapSwiftVRFrameBack(
    _ pixels: [Float16], side: Int, view: SwiftVRView
  ) -> [Float16] {
    ROIEnhancerFrameSmoothing.mapBack(pixels, side: side, view: view)
  }

  /// Bilinear resampling of a planar RGB square at the given source
  /// coordinates (clamped at the edges).
  private static func resample(
    _ source: [Float16], sourceOffset: Int, sourceSide: Int, xs: [Float], ys: [Float],
    into output: inout [Float16], targetOffset: Int, targetSide: Int
  ) {
    ROIEnhancerFrameSmoothing.resample(
      source, sourceOffset: sourceOffset, sourceSide: sourceSide, xs: xs, ys: ys,
      into: &output, targetOffset: targetOffset, targetSide: targetSide)
  }

  private static func stabilizeSwiftVRFrame(
    center: Int,
    frames: [(index: Int, pixels: [Float16])],
    restored: [Float16],
    side: Int
  ) -> [Float16] {
    let plane = side * side
    let basePlane = restorationSize * restorationSize
    let baseFrame = 3 * basePlane
    let factor = max(1, side / restorationSize)
    // 8 levels of the 8-bit base; neighbours count 0.8 of the centre.
    let sigma: Float = 8 / 255
    let weights = frames.map { frame -> [Float] in
      let temporal: Float = frame.index == center ? 1 : 0.8
      return (0..<basePlane).map { pixel in
        var difference: Float = 0
        for channel in 0..<3 {
          difference += abs(
            Float(restored[frame.index * baseFrame + channel * basePlane + pixel])
              - Float(restored[center * baseFrame + channel * basePlane + pixel]))
        }
        let normalized = difference / 3 / sigma
        return temporal * exp(-normalized * normalized)
      }
    }
    var output = [Float16](repeating: 0, count: 3 * plane)
    output.withUnsafeMutableBufferPointer { target in
      DispatchQueue.concurrentPerform(iterations: side) { y in
        let baseRow = min(restorationSize - 1, y / factor) * restorationSize
        for x in 0..<side {
          let basePixel = baseRow + min(restorationSize - 1, x / factor)
          for channel in 0..<3 {
            let outputIndex = channel * plane + y * side + x
            let centerBase = Float(
              restored[center * baseFrame + channel * basePlane + basePixel])
            var sum: Float = 0
            var weightSum: Float = 0
            for (slot, frame) in frames.enumerated() {
              let weight = weights[slot][basePixel]
              let neighbourBase = Float(
                restored[frame.index * baseFrame + channel * basePlane + basePixel])
              sum += weight
                * (Float(frame.pixels[outputIndex]) - neighbourBase + centerBase)
              weightSum += weight
            }
            target[outputIndex] = Float16(sum / max(weightSum, 1e-6))
          }
        }
      }
    }
    return output
  }

  /// SwiftVR shifts the whole ROI brighter and bluer than its input (about
  /// +2, +4 and +5 levels in R, G and B at 4x; the upstream pipeline has no
  /// colour correction either), which showed as a colour step at the ROI edge
  /// and as colour drift between scenes. SwiftVR keeps its detail and takes
  /// the coarse colour of the BasicVSR++ restoration: its output reduced to
  /// the 256px grid minus the restoration, box-blurred over 9 px there, is
  /// interpolated back up and subtracted.
  private static func matchSwiftVRColour(
    _ pixels: [Float16],
    restored: [Float16],
    center: Int,
    side: Int
  ) -> [Float16] {
    let grid = restorationSize
    let factor = max(1, side / grid)
    let plane = side * side
    let gridPlane = grid * grid
    let base = center * 3 * gridPlane
    let radius = 4
    var output = pixels
    for channel in 0..<3 {
      // Reduce SwiftVR to the restoration grid and take the difference.
      var difference = [Float](repeating: 0, count: gridPlane)
      let scale = 1 / Float(factor * factor)
      for y in 0..<grid {
        for x in 0..<grid {
          var sum: Float = 0
          for dy in 0..<factor {
            let row = channel * plane + (y * factor + dy) * side + x * factor
            for dx in 0..<factor { sum += Float(pixels[row + dx]) }
          }
          difference[y * grid + x] = sum * scale
            - Float(restored[base + channel * gridPlane + y * grid + x])
        }
      }
      // Separable box blur with clamped edges keeps only the coarse shift.
      var horizontal = [Float](repeating: 0, count: gridPlane)
      for y in 0..<grid {
        for x in 0..<grid {
          var sum: Float = 0
          for k in -radius...radius {
            sum += difference[y * grid + min(grid - 1, max(0, x + k))]
          }
          horizontal[y * grid + x] = sum / Float(2 * radius + 1)
        }
      }
      var coarse = [Float](repeating: 0, count: gridPlane)
      for y in 0..<grid {
        for x in 0..<grid {
          var sum: Float = 0
          for k in -radius...radius {
            sum += horizontal[min(grid - 1, max(0, y + k)) * grid + x]
          }
          coarse[y * grid + x] = sum / Float(2 * radius + 1)
        }
      }
      // Remove the bilinearly upsampled shift at full resolution.
      output.withUnsafeMutableBufferPointer { target in
        DispatchQueue.concurrentPerform(iterations: side) { y in
          let gy = max(0, min(Float(grid - 1), (Float(y) + 0.5) / Float(factor) - 0.5))
          let y0 = Int(gy)
          let y1 = min(grid - 1, y0 + 1)
          let fy = gy - Float(y0)
          for x in 0..<side {
            let gx = max(0, min(Float(grid - 1), (Float(x) + 0.5) / Float(factor) - 0.5))
            let x0 = Int(gx)
            let x1 = min(grid - 1, x0 + 1)
            let fx = gx - Float(x0)
            let shift = (coarse[y0 * grid + x0] * (1 - fx) + coarse[y0 * grid + x1] * fx)
              * (1 - fy)
              + (coarse[y1 * grid + x0] * (1 - fx) + coarse[y1 * grid + x1] * fx) * fy
            let index = channel * plane + y * side + x
            target[index] = Float16(max(0, min(1, Float(target[index]) - shift)))
          }
        }
      }
    }
    return output
  }

  /// A positive `featherFraction` widens the taper to that fraction of the
  /// crop's short side with a smoothstep ramp, so a generative enhancer that
  /// changes colour or texture fades into the restoration instead of ending
  /// at a visible edge.
  private static func createEnhancerBlendMask(
    _ mask: [Float],
    width: Int,
    height: Int,
    featherFraction: Float = 0
  ) -> [Float] {
    guard width > 0, height > 0, mask.count == width * height else {
      return [Float](repeating: 0, count: max(0, width * height))
    }
    let wide = featherFraction > 0
    let radius = wide
      ? max(4, Int(Float(min(width, height)) * featherFraction))
      : max(1, min(4, min(width, height) / 64))
    let maximumDistance = radius + 1
    var distance = mask.map { $0 > 0.5 ? maximumDistance : 0 }
    // Treat the crop exterior as mask=0 so an ROI touching the crop edge also
    // reaches zero before high-resolution detail is composited.
    for y in 0..<height {
      for x in 0..<width {
        let index = y * width + x
        guard distance[index] > 0 else { continue }
        if x == 0 || y == 0 || x == width - 1 || y == height - 1 {
          distance[index] = 1
          continue
        }
        var nearest = distance[index]
        nearest = min(nearest, distance[index - 1] + 1)
        nearest = min(nearest, distance[index - width] + 1)
        nearest = min(nearest, distance[index - width - 1] + 1)
        nearest = min(nearest, distance[index - width + 1] + 1)
        distance[index] = min(maximumDistance, nearest)
      }
    }
    for y in stride(from: height - 1, through: 0, by: -1) {
      for x in stride(from: width - 1, through: 0, by: -1) {
        let index = y * width + x
        guard distance[index] > 0 else { continue }
        var nearest = distance[index]
        if x + 1 < width {
          nearest = min(nearest, distance[index + 1] + 1)
        }
        if y + 1 < height {
          nearest = min(nearest, distance[index + width] + 1)
          if x > 0 {
            nearest = min(nearest, distance[index + width - 1] + 1)
          }
          if x + 1 < width {
            nearest = min(nearest, distance[index + width + 1] + 1)
          }
        }
        distance[index] = min(maximumDistance, nearest)
      }
    }
    return distance.map {
      guard $0 > 1 else { return 0 }
      let ramp = min(1, Float($0 - 1) / Float(radius))
      return wide ? ramp * ramp * (3 - 2 * ramp) : ramp
    }
  }

  /// Blend weights that cover only the detected mosaic. The whole-crop
  /// blend (createBlendMask) set the inner 95% of the crop rectangle to 1, so
  /// everything the crop contained, faces included, was replaced by the
  /// restoration's rendering of it. Here the weight is 1 on the detector
  /// mask and a margin around it (1.5% of the crop's short side, at least
  /// 6 px) that absorbs mask error at the mosaic edge, then falls to 0 with
  /// a smoothstep over the feather width (5% of the short side times
  /// `feather`, as before). Crop sides inside the frame fade over the same
  /// width; sides on the frame border do not.
  /// How far past the hard mask an ROI Refine scene's mask-only composite keeps full weight, as a fraction of the
  /// crop's short side (other scenes keep 0.015). Real detections sit inside the mosaic by up to a block, and a
  /// block is roughly 1/15 to 1/20 of the mosaic, so 0.065 keeps the outer blocks that LTX redrew (the server grows
  /// its drawn region by 64 canvas px); MIOH_COMPOSITE_MASK_MARGIN overrides it.
  private static let roiRefineCompositeMarginFraction: Float = {
    let value = ProcessInfo.processInfo.environment["MIOH_COMPOSITE_MASK_MARGIN"].flatMap(Float.init) ?? 0.065
    return max(0, min(0.25, value))
  }()

  /// The ROI Refine output covers the whole composite blend (see coversCompositeBlend); MIOH_ROI_REFINE_OUTWARD=0
  /// restores the inward fade, which let BasicVSR++ show through, mosaic left in it included, along the mask edge.
  private static let roiRefineCoversCompositeBlend =
    ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_OUTWARD"] != "0"

  private static func createMaskOnlyBlend(
    _ mask: [Float],
    cropBox: IntBox,
    frameWidth: Int,
    frameHeight: Int,
    feather: Float,
    marginFraction: Float = 0.015
  ) -> [Float] {
    let width = cropBox.width
    let height = cropBox.height
    guard width > 0, height > 0, mask.count == width * height else {
      return [Float](repeating: 0, count: max(0, width * height))
    }
    let shortSide = Float(min(width, height))
    let margin = max(6, shortSide * marginFraction)
    let fade = feather > 0 ? max(3, shortSide * 0.05 * feather) : 0
    let reach = margin + fade + 2
    // Two-pass chamfer distance (1, 1.414) from the mask, capped at `reach`.
    var distance = mask.map { $0 > 0.5 ? Float(0) : reach }
    let diagonal: Float = 1.414
    for y in 0..<height {
      for x in 0..<width {
        let index = y * width + x
        var nearest = distance[index]
        if x > 0 { nearest = min(nearest, distance[index - 1] + 1) }
        if y > 0 {
          nearest = min(nearest, distance[index - width] + 1)
          if x > 0 { nearest = min(nearest, distance[index - width - 1] + diagonal) }
          if x + 1 < width { nearest = min(nearest, distance[index - width + 1] + diagonal) }
        }
        distance[index] = nearest
      }
    }
    for y in stride(from: height - 1, through: 0, by: -1) {
      for x in stride(from: width - 1, through: 0, by: -1) {
        let index = y * width + x
        var nearest = distance[index]
        if x + 1 < width { nearest = min(nearest, distance[index + 1] + 1) }
        if y + 1 < height {
          nearest = min(nearest, distance[index + width] + 1)
          if x + 1 < width { nearest = min(nearest, distance[index + width + 1] + diagonal) }
          if x > 0 { nearest = min(nearest, distance[index + width - 1] + diagonal) }
        }
        distance[index] = nearest
      }
    }
    func falloff(_ value: Float) -> Float {
      guard fade > 0 else { return value <= 0 ? 1 : 0 }
      let t = max(0, min(1, value / fade))
      return 1 - t * t * (3 - 2 * t)
    }
    let fadeLeft = cropBox.left > 0
    let fadeTop = cropBox.top > 0
    let fadeRight = cropBox.right < frameWidth - 1
    let fadeBottom = cropBox.bottom < frameHeight - 1
    var blend = [Float](repeating: 0, count: width * height)
    for y in 0..<height {
      for x in 0..<width {
        var edge = Float.greatestFiniteMagnitude
        if fadeLeft { edge = min(edge, Float(x)) }
        if fadeRight { edge = min(edge, Float(width - 1 - x)) }
        if fadeTop { edge = min(edge, Float(y)) }
        if fadeBottom { edge = min(edge, Float(height - 1 - y)) }
        // 0 on a fading crop side, 1 from `fade` pixels inward.
        let edgeWeight = fade > 0 ? falloff(fade - min(edge, fade)) : 1
        let index = y * width + x
        blend[index] = falloff(distance[index] - margin) * edgeWeight
      }
    }
    return blend
  }

  private static func createBlendMask(
    _ mask: [Float],
    width: Int,
    height: Int,
    feather: Float
  ) -> [Float] {
    guard feather > 0 else { return mask }
    let innerHeight = Int(Float(height) * 0.95)
    let innerWidth = Int(Float(width) * 0.95)
    let outerHeight = height - innerHeight
    let outerWidth = width - innerWidth
    let borderSize = Int(round(Float(min(outerHeight, outerWidth)) * feather))
    if borderSize < 5 {
      return [Float](repeating: 1, count: width * height)
    }
    let kernel = borderSize.isMultiple(of: 2) ? borderSize + 1 : borderSize
    let padTop = outerHeight / 2
    let padLeft = outerWidth / 2
    var blend = mask
    for y in padTop..<min(height, padTop + innerHeight) {
      for x in padLeft..<min(width, padLeft + innerWidth) {
        blend[y * width + x] = 1
      }
    }
    let radius = kernel / 2
    var horizontal = [Float](repeating: 0, count: blend.count)
    var prefix = [Float](repeating: 0, count: width + 2 * radius + 1)
    for y in 0..<height {
      prefix[0] = 0
      for extendedX in 0..<(width + 2 * radius) {
        let sourceX = reflected(extendedX - radius, count: width)
        prefix[extendedX + 1] =
          prefix[extendedX] + blend[y * width + sourceX]
      }
      for x in 0..<width {
        horizontal[y * width + x] =
          (prefix[x + kernel] - prefix[x]) / Float(kernel)
      }
    }
    var result = [Float](repeating: 0, count: blend.count)
    prefix = [Float](repeating: 0, count: height + 2 * radius + 1)
    for x in 0..<width {
      prefix[0] = 0
      for extendedY in 0..<(height + 2 * radius) {
        let sourceY = reflected(extendedY - radius, count: height)
        prefix[extendedY + 1] =
          prefix[extendedY] + horizontal[sourceY * width + x]
      }
      for y in 0..<height {
        result[y * width + x] =
          (prefix[y + kernel] - prefix[y]) / Float(kernel)
      }
    }
    return result
  }

  @inline(__always)
  private static func bilinearScalar(
    _ values: [Float],
    width: Int,
    height: Int,
    x: Float,
    y: Float
  ) -> Float {
    let clampedX = max(0, min(Float(width - 1), x))
    let clampedY = max(0, min(Float(height - 1), y))
    let x0 = Int(floor(clampedX))
    let y0 = Int(floor(clampedY))
    let x1 = min(width - 1, x0 + 1)
    let y1 = min(height - 1, y0 + 1)
    let fx = clampedX - Float(x0)
    let fy = clampedY - Float(y0)
    let upper = values[y0 * width + x0] * (1 - fx)
      + values[y0 * width + x1] * fx
    let lower = values[y1 * width + x0] * (1 - fx)
      + values[y1 * width + x1] * fx
    return upper * (1 - fy) + lower * fy
  }

  @inline(__always)
  private static func bilinearFloat16(
    _ values: [Float16],
    width: Int,
    height: Int,
    x: Float,
    y: Float,
    offset: Int
  ) -> Float {
    let clampedX = max(0, min(Float(width - 1), x))
    let clampedY = max(0, min(Float(height - 1), y))
    let x0 = Int(floor(clampedX))
    let y0 = Int(floor(clampedY))
    let x1 = min(width - 1, x0 + 1)
    let y1 = min(height - 1, y0 + 1)
    let fx = clampedX - Float(x0)
    let fy = clampedY - Float(y0)
    let upper = Float(values[offset + y0 * width + x0]) * (1 - fx)
      + Float(values[offset + y0 * width + x1]) * fx
    let lower = Float(values[offset + y1 * width + x0]) * (1 - fx)
      + Float(values[offset + y1 * width + x1]) * fx
    return upper * (1 - fy) + lower * fy
  }

  @inline(__always)
  private static func bilinearBGRA(
    _ pixels: UnsafePointer<UInt8>,
    rowBytes: Int,
    width: Int,
    height: Int,
    x: Float,
    y: Float
  ) -> (Float, Float, Float) {
    let clampedX = max(0, min(Float(width - 1), x))
    let clampedY = max(0, min(Float(height - 1), y))
    let x0 = Int(floor(clampedX))
    let y0 = Int(floor(clampedY))
    let x1 = min(width - 1, x0 + 1)
    let y1 = min(height - 1, y0 + 1)
    let fx = clampedX - Float(x0)
    let fy = clampedY - Float(y0)
    @inline(__always)
    func channel(_ channel: Int) -> Float {
      let p00 = Float(pixels[y0 * rowBytes + x0 * 4 + channel])
      let p01 = Float(pixels[y0 * rowBytes + x1 * 4 + channel])
      let p10 = Float(pixels[y1 * rowBytes + x0 * 4 + channel])
      let p11 = Float(pixels[y1 * rowBytes + x1 * 4 + channel])
      return (p00 * (1 - fx) + p01 * fx) * (1 - fy)
        + (p10 * (1 - fx) + p11 * fx) * fy
    }
    return (channel(2), channel(1), channel(0))
  }
}

private struct NativeProcessedBatch: @unchecked Sendable {
  let outputs: [CVPixelBuffer]
  let restoredSceneCount: Int
}

private struct NativePendingProcessingBatch {
  let detectedBatch: DetectedBatch
  let processor: NativeFrameProcessor
  let task: Task<NativeProcessedBatch, Error>
}

private final class PreviewControl: @unchecked Sendable {
  private let condition = NSCondition()
  private var stopped = false
  private var bufferLimitSeconds: Double
  private var releasedThrough = -1

  init(bufferLimitSeconds: Double) {
    self.bufferLimitSeconds = bufferLimitSeconds
  }

  func runReader() {
    DispatchQueue.global(qos: .userInitiated).async { [weak self] in
      while let line = readLine() {
        guard let data = line.data(using: .utf8),
          let payload = try? JSONSerialization.jsonObject(with: data)
            as? [String: Any],
          let command = payload["command"] as? String
        else {
          continue
        }
        self?.condition.lock()
        if command == "stop" {
          self?.stopped = true
        } else if command == "release_through",
          let sequence = payload["sequence"] as? Int
        {
          self?.releasedThrough = max(self?.releasedThrough ?? -1, sequence)
        } else if command == "set_buffer_limit",
          let seconds = payload["seconds"] as? Double,
          seconds > 0
        {
          self?.bufferLimitSeconds = seconds
        }
        self?.condition.broadcast()
        self?.condition.unlock()
      }
      self?.condition.lock()
      self?.stopped = true
      self?.condition.broadcast()
      self?.condition.unlock()
    }
  }

  func shouldStop() -> Bool {
    condition.withLock { stopped }
  }

  func waitForCapacity(nextSequence: Int, segmentSeconds: Double) -> Bool {
    condition.lock()
    defer { condition.unlock() }
    while !stopped {
      let retained = nextSequence - releasedThrough - 1
      let limit = max(1, Int(ceil(bufferLimitSeconds / segmentSeconds)))
      if retained < limit { return true }
      condition.wait(until: Date(timeIntervalSinceNow: 0.1))
    }
    return false
  }
}

private let nativeEmitLock = NSLock()

private func emit(_ payload: [String: Any]) {
  guard let data = try? JSONSerialization.data(withJSONObject: payload),
    let line = String(data: data, encoding: .utf8)
  else {
    return
  }
  nativeEmitLock.withLock {
    print(line)
    fflush(stdout)
  }
}

private enum NativeExportSupport {
  /// Completed, contiguous export segments. `.part` files and everything after the first sequence gap are ignored.
  static func resumableSegments(
    in directory: URL,
    generation: Int,
    firstStartNanoseconds: Int64,
    codec: String
  ) async -> [SegmentEvent] {
    let prefix = "export-g\(generation)-"
    let urls = (try? FileManager.default.contentsOfDirectory(
      at: directory,
      includingPropertiesForKeys: [.isRegularFileKey],
      options: [.skipsHiddenFiles]
    )) ?? []
    var bySequence: [Int: URL] = [:]
    for url in urls where url.pathExtension.lowercased() == "mp4" {
      let stem = url.deletingPathExtension().lastPathComponent
      guard stem.hasPrefix(prefix),
        let sequence = Int(stem.dropFirst(prefix.count)),
        sequence >= 0
      else { continue }
      bySequence[sequence] = url
    }
    var result: [SegmentEvent] = []
    var sequence = 0
    var start = firstStartNanoseconds
    while let url = bySequence[sequence] {
      let asset = AVURLAsset(url: url)
      guard let duration = try? await asset.load(.duration), duration.isNumeric else { break }
      let seconds = CMTimeGetSeconds(duration)
      guard seconds.isFinite, seconds > 0 else { break }
      let span = Int64((seconds * 1_000_000_000).rounded())
      result.append(SegmentEvent(
        sequence: sequence,
        startNs: start,
        endNs: start + span,
        path: url.path,
        codec: codec
      ))
      start += span
      sequence += 1
    }
    return result
  }

  static func runProcess(
    executable: URL,
    arguments: [String],
    temporaryDirectory: URL?,
    failureMessage: String
  ) throws -> String {
    let process = Process()
    let pipe = Pipe()
    process.executableURL = executable
    process.arguments = arguments
    if let temporaryDirectory {
      var environment = ProcessInfo.processInfo.environment
      environment["TMPDIR"] = temporaryDirectory.path
      environment["TEMP"] = temporaryDirectory.path
      environment["TMP"] = temporaryDirectory.path
      process.environment = environment
    }
    process.standardOutput = pipe
    process.standardError = pipe
    try process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    let output = String(data: data, encoding: .utf8) ?? ""
    guard process.terminationStatus == 0 else {
      throw NativePreviewError.export(
        "\(failureMessage): \(output.trimmingCharacters(in: .whitespacesAndNewlines))"
      )
    }
    return output
  }

  static func prepareInput(
    source: URL,
    ffmpeg: URL?,
    directory: URL
  ) async throws -> (url: URL, temporary: URL?) {
    let directlySupportedExtensions = Set(["mp4", "mov", "m4v"])
    if !source.isFileURL {
      guard directlySupportedExtensions.contains(source.pathExtension.lowercased()) else {
        throw NativePreviewError.export(
          "HTTPクラスタ入力はAVFoundation互換のmp4/mov/m4vのみ対応しています"
        )
      }
      // AVAssetReader rejects an ordinary remote AVURLAsset. The decoder
      // installs MiohHTTPRangeAsset on a custom-scheme asset instead.
      return (source, nil)
    }
    let asset = AVURLAsset(url: source)
    let playable = (try? await asset.load(.isPlayable)) ?? false
    if directlySupportedExtensions.contains(source.pathExtension.lowercased()), playable {
      return (source, nil)
    }
    // Remote cluster input is intentionally byte-range streamed. Silently
    // downloading/remuxing the whole capability URL would defeat bounded
    // transfer and can expose the short-lived ticket to a subprocess.
    guard source.isFileURL else {
      throw NativePreviewError.export(
        "HTTPクラスタ入力はAVFoundation互換のmp4/mov/m4vのみ対応しています"
      )
    }
    guard let ffmpeg else {
      throw NativePreviewError.export(
        "入力をAVFoundation互換にするffmpegがありません"
      )
    }
    let root = directory.appendingPathComponent(
      "native-input-\(UUID().uuidString)",
      isDirectory: true
    )
    try FileManager.default.createDirectory(
      at: root,
      withIntermediateDirectories: true
    )
    let compatible = root.appendingPathComponent("input.mp4")
    var arguments = [
      "-hide_banner", "-loglevel", "error", "-y",
      "-i", source.path,
      "-map", "0:v:0", "-map", "0:a?",
      "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
      "-movflags", "+faststart",
    ]
    if try isHEVC(
      source: source,
      ffmpeg: ffmpeg,
      temporaryDirectory: directory
    ) {
      arguments.append(contentsOf: ["-tag:v", "hvc1"])
    }
    arguments.append(compatible.path)
    do {
      _ = try runProcess(
        executable: ffmpeg,
        arguments: arguments,
        temporaryDirectory: directory,
        failureMessage: "入力のremuxに失敗しました"
      )
    } catch {
      _ = try runProcess(
        executable: ffmpeg,
        arguments: [
          "-hide_banner", "-loglevel", "error", "-y",
          "-i", source.path,
          "-map", "0:v:0", "-map", "0:a?",
          "-c:v", "hevc_videotoolbox", "-q:v", "65",
          "-tag:v", "hvc1",
          "-c:a", "aac", "-b:a", "192k",
          "-movflags", "+faststart",
          compatible.path,
        ],
        temporaryDirectory: directory,
        failureMessage: "入力のVideoToolbox変換に失敗しました"
      )
    }
    return (compatible, root)
  }

  private static func isHEVC(
    source: URL,
    ffmpeg: URL,
    temporaryDirectory: URL
  ) throws -> Bool {
    let ffprobe = ffmpeg.deletingLastPathComponent()
      .appendingPathComponent("ffprobe")
    guard FileManager.default.isExecutableFile(atPath: ffprobe.path) else {
      return false
    }
    let output = try runProcess(
      executable: ffprobe,
      arguments: [
        "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name",
        "-of", "default=noprint_wrappers=1:nokey=1",
        source.path,
      ],
      temporaryDirectory: temporaryDirectory,
      failureMessage: "映像コーデックの確認に失敗しました"
    )
    return output.trimmingCharacters(in: .whitespacesAndNewlines) == "hevc"
  }

  static func finishExport(
    segments: [SegmentEvent],
    source: URL,
    output: URL,
    ffmpeg: URL,
    workingDirectory: URL,
    fastStart: Bool,
    sourceStartNanoseconds: Int64? = nil,
    sourceEndNanoseconds: Int64? = nil,
    useVideoTrackDuration: Bool = false
  ) throws {
    guard !segments.isEmpty else {
      throw NativePreviewError.export("書き出された映像セグメントがありません")
    }
    try FileManager.default.createDirectory(
      at: workingDirectory,
      withIntermediateDirectories: true
    )
    let manifest = workingDirectory.appendingPathComponent(
      "concat-\(UUID().uuidString).txt"
    )
    defer { try? FileManager.default.removeItem(at: manifest) }
    let contents = try segments.sorted { $0.sequence < $1.sequence }.map { segment in
      let escaped = segment.path.replacingOccurrences(of: "'", with: "'\\''")
      let file = "file '\(escaped)'"
      guard useVideoTrackDuration else { return file }
      // The MP4 container rounds duration to milliseconds. Concat uses this value as the
      // start of the next file, accumulating an offset across hundreds of short scenes.
      guard let duration = try streamDuration(URL(fileURLWithPath: segment.path), selector: "v:0",
        ffmpeg: ffmpeg, workingDirectory: workingDirectory), duration.isFinite, duration > 0
      else { throw NativePreviewError.export("シーンの映像の長さを取得できません") }
      return file + "\nduration " + String(duration)
    }.joined(separator: "\n") + "\n"
    try Data(contents.utf8).write(to: manifest, options: .atomic)

    try FileManager.default.createDirectory(
      at: output.deletingLastPathComponent(),
      withIntermediateDirectories: true
    )
    let ext = output.pathExtension.isEmpty ? "mp4" : output.pathExtension
    let part = output.deletingPathExtension()
      .appendingPathExtension("part")
      .appendingPathExtension(ext)
    try? FileManager.default.removeItem(at: part)
    let selectedRange: (start: Double, duration: Double)? = {
      guard let start = sourceStartNanoseconds,
        let end = sourceEndNanoseconds,
        start >= 0, end > start
      else { return nil }
      return (
        Double(start) / 1_000_000_000,
        Double(end - start) / 1_000_000_000
      )
    }()
    func arguments(audio: [String]) -> [String] {
      var values = [
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "concat", "-safe", "0", "-i", manifest.path,
      ]
      if let selectedRange {
        values.append(contentsOf: [
          "-ss", String(format: "%.9f", selectedRange.start),
          "-t", String(format: "%.9f", selectedRange.duration),
        ])
      }
      values.append(contentsOf: [
        "-i", source.path,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy",
      ])
      values.append(contentsOf: audio)
      values.append(contentsOf: ["-map_metadata", "1"])
      if fastStart && ext.lowercased() == "mp4" {
        values.append(contentsOf: ["-movflags", "+faststart"])
      }
      values.append(part.path)
      return values
    }
    do {
      // Normal camera/video inputs already carry MP4-compatible AAC. Preserve
      // those packets instead of spending the finalization phase decoding and
      // encoding the complete audio track again.
      _ = try runProcess(
        executable: ffmpeg,
        arguments: arguments(audio: ["-c:a", "copy"]),
        temporaryDirectory: workingDirectory,
        failureMessage: "映像と音声の無劣化結合に失敗しました"
      )
    } catch {
      // Less common source codecs may not be legal in the requested output
      // container. Retain the former AAC path as a compatibility fallback.
      try? FileManager.default.removeItem(at: part)
      _ = try runProcess(
        executable: ffmpeg,
        arguments: arguments(
          audio: ["-c:a", "aac", "-b:a", "192k"]
        ),
        temporaryDirectory: workingDirectory,
        failureMessage: "映像と音声の結合に失敗しました"
      )
    }
    try validateExportSynchronization(
      source: source,
      output: part,
      ffmpeg: ffmpeg,
      workingDirectory: workingDirectory,
      selectedRangeDuration: selectedRange?.duration
    )
    try? FileManager.default.removeItem(at: output)
    try FileManager.default.moveItem(at: part, to: output)
  }

  private static func validateExportSynchronization(
    source: URL,
    output: URL,
    ffmpeg: URL,
    workingDirectory: URL,
    selectedRangeDuration: Double? = nil
  ) throws {
    guard let sourceVideo = try streamDuration(
      source,
      selector: "v:0",
      ffmpeg: ffmpeg,
      workingDirectory: workingDirectory
    ), let sourceAudio = try streamDuration(
      source,
      selector: "a:0",
      ffmpeg: ffmpeg,
      workingDirectory: workingDirectory
    ), let outputVideo = try streamDuration(
      output,
      selector: "v:0",
      ffmpeg: ffmpeg,
      workingDirectory: workingDirectory
    ), let outputAudio = try streamDuration(
      output,
      selector: "a:0",
      ffmpeg: ffmpeg,
      workingDirectory: workingDirectory
    ) else {
      return
    }
    let sourceDifference = sourceAudio - sourceVideo
    let outputDifference = outputAudio - outputVideo
    // A partial export trims both streams to the same requested interval, so
    // compare them directly. Full exports retain the source's pre-existing
    // A/V duration difference as before.
    let addedDrift = selectedRangeDuration == nil
      ? abs(outputDifference - sourceDifference)
      : abs(outputDifference)
    guard addedDrift <= 0.5 else {
      try? FileManager.default.removeItem(at: output)
      throw NativePreviewError.export(
        String(
          format:
            "音声同期の検証に失敗しました（元のA/V差 %.3f秒、出力 %.3f秒、増加 %.3f秒）",
          sourceDifference,
          outputDifference,
          addedDrift
        )
      )
    }
  }

  private static func streamDuration(
    _ media: URL,
    selector: String,
    ffmpeg: URL,
    workingDirectory: URL
  ) throws -> Double? {
    let ffprobe = ffmpeg.deletingLastPathComponent()
      .appendingPathComponent("ffprobe")
    guard FileManager.default.isExecutableFile(atPath: ffprobe.path) else {
      return nil
    }
    let result = try runProcess(
      executable: ffprobe,
      arguments: [
        "-v", "error", "-select_streams", selector,
        "-show_entries", "stream=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        media.path,
      ],
      temporaryDirectory: workingDirectory,
      failureMessage: "音声同期の確認に失敗しました"
    )
    return result.split(whereSeparator: \.isNewline)
      .lazy.compactMap { Double($0) }.first
  }

  /// Concatenate a cluster worker's completed video segments without reading
  /// or muxing the source audio. Audio is owned by the coordinator and is
  /// added once, after all core ranges have been assembled in timeline order.
  static func finishWorkerExport(
    segments: [SegmentEvent],
    output: URL,
    ffmpeg: URL,
    workingDirectory: URL,
    fastStart: Bool
  ) throws {
    guard !segments.isEmpty else {
      throw NativePreviewError.export(
        "クラスタワーカーが映像フレームを生成しませんでした"
      )
    }
    try FileManager.default.createDirectory(
      at: workingDirectory,
      withIntermediateDirectories: true
    )
    let manifest = workingDirectory.appendingPathComponent(
      "cluster-concat-\(UUID().uuidString).txt"
    )
    defer { try? FileManager.default.removeItem(at: manifest) }
    let contents = segments.sorted { $0.sequence < $1.sequence }.map {
      let escaped = $0.path.replacingOccurrences(of: "'", with: "'\\''")
      return "file '\(escaped)'"
    }.joined(separator: "\n") + "\n"
    try Data(contents.utf8).write(to: manifest, options: .atomic)

    try FileManager.default.createDirectory(
      at: output.deletingLastPathComponent(),
      withIntermediateDirectories: true
    )
    let ext = output.pathExtension.isEmpty ? "mp4" : output.pathExtension
    let part = output.deletingPathExtension()
      .appendingPathExtension("part")
      .appendingPathExtension(ext)
    try? FileManager.default.removeItem(at: part)
    var arguments = [
      "-hide_banner", "-loglevel", "error", "-y",
      "-f", "concat", "-safe", "0", "-i", manifest.path,
      "-map", "0:v:0", "-an", "-c:v", "copy",
    ]
    if fastStart && ext.lowercased() == "mp4" {
      arguments.append(contentsOf: ["-movflags", "+faststart"])
    }
    arguments.append(part.path)
    _ = try runProcess(
      executable: ffmpeg,
      arguments: arguments,
      temporaryDirectory: workingDirectory,
      failureMessage: "クラスタワーカー映像の結合に失敗しました"
    )
    try? FileManager.default.removeItem(at: output)
    try FileManager.default.moveItem(at: part, to: output)
  }
}

@main
private struct NativePreviewPipeline {
  static func main() async {
    // Own a process group before launching FFmpeg, BasicVSR++ or the resident
    // LTX server.  The GUI can then stop the complete native export tree;
    // signalling only this launcher used to orphan `ltx-video` with its large
    // Core AI / MLX allocation still resident.
    _ = setpgid(0, 0)
    var generation = 0
    do {
      let args = CommandLine.arguments
      if args.count == 9, args[1] == "--join-scenes" {
        let timeline = URL(fileURLWithPath: args[2])
        let paths = try JSONDecoder().decode([String].self, from: Data(contentsOf: timeline))
        let segments = paths.enumerated().map {
          SegmentEvent(sequence: $0.offset, startNs: 0, endNs: 0, path: $0.element, codec: "")
        }
        try NativeExportSupport.finishExport(segments: segments, source: URL(fileURLWithPath: args[3]),
          output: URL(fileURLWithPath: args[4]), ffmpeg: URL(fileURLWithPath: args[5]),
          workingDirectory: timeline.deletingLastPathComponent(), fastStart: args[6] == "1",
          sourceStartNanoseconds: Int64(args[7]), sourceEndNanoseconds: Int64(args[8]), useVideoTrackDuration: true)
        return
      }
      guard CommandLine.arguments.count == 2 else {
        throw NativePreviewError.invalidArguments
      }
      let configURL = URL(fileURLWithPath: CommandLine.arguments[1])
      let config = try JSONDecoder().decode(
        NativePreviewConfiguration.self,
        from: Data(contentsOf: configURL)
      )
      generation = config.generation
      try await run(config: config)
    } catch {
      emit([
        "kind": "error",
        "generation": generation,
        "message": "Swiftネイティブ処理でエラーが発生しました",
        "detail": error.localizedDescription,
      ])
      let message = "mioh-native-coreai-preview: \(error.localizedDescription)\n"
      FileHandle.standardError.write(Data(message.utf8))
      exit(EXIT_FAILURE)
    }
  }

  private static func run(config: NativePreviewConfiguration) async throws {
    if config.exportDetectionMasks == true, !config.isExport || config.isWorker {
      throw NativePreviewError.invalidConfiguration(
        "detection mask JSON requires a local export, not preview/cluster workers")
    }
    let backend = try NativeDecoderBackend.resolve(config.decoderBackend)
    let diagnostics = (config.detailedDiagnostics ?? false)
      ? NativePipelineDiagnostics(generation: config.generation, backend: backend.rawValue) : nil
    diagnostics?.start()
    defer { diagnostics?.stop() }
    let setupToken = diagnostics?.begin("setup")
    let batchLimit = config.restorationRunner == passthroughRestorationRunnerName
      ? maximumPassthroughTemporalBatchFrames : maximumTemporalBatchFrames
    guard config.temporalBatchFrames > 0,
      config.temporalBatchFrames <= batchLimit,
      config.ringCapacity >= config.temporalBatchFrames
    else {
      throw NativePreviewError.invalidConfiguration(
        "temporal batch must be 1...\(batchLimit) frames and fit in the ring"
      )
    }
    if config.isWorker {
      guard config.isExport else {
        throw NativePreviewError.invalidConfiguration(
          "workerMode requires export mode"
        )
      }
      guard let decodeEnd = config.decodeEndNanoseconds,
        let coreStart = config.outputCoreStartNanoseconds,
        let coreEnd = config.outputCoreEndNanoseconds,
        decodeEnd > config.startNanoseconds,
        coreStart >= config.startNanoseconds,
        coreEnd > coreStart,
        coreEnd <= decodeEnd
      else {
        throw NativePreviewError.invalidConfiguration(
          "workerMode requires a valid padded decode range and core output range"
        )
      }
      guard let jobID = config.jobID, !jobID.isEmpty,
        let attemptID = config.attemptID, !attemptID.isEmpty
      else {
        throw NativePreviewError.invalidConfiguration(
          "workerMode requires jobID and attemptID"
        )
      }
    }
    if let coreStart = config.outputCoreStartNanoseconds,
      let coreEnd = config.outputCoreEndNanoseconds,
      coreEnd <= coreStart
    {
      throw NativePreviewError.invalidConfiguration(
        "outputCoreEndNanoseconds must be greater than outputCoreStartNanoseconds"
      )
    }
    // ROI Refine carries each scene on from the previous clip's last frames (clip continuation): the clips overlap
    // by at least those frames.
    let roiRefineCarryFrames = (config.roiEnhancerStrength ?? 0) > 0
      && config.roiEnhancerModel.map { ROIRefinePack.isRoot(URL(fileURLWithPath: $0)) } == true
      ? ROIRefineSceneEnhancer.clipContinuationFrames(conditionFrames: config.roiRefineConditionFrames ?? 9) : 0
    let overlap = min(
      max(0, config.temporalOverlap ?? 0, roiRefineCarryFrames),
      config.temporalBatchFrames - 1
    )
    let outputDirectory = URL(
      fileURLWithPath: config.outputDirectory,
      isDirectory: true
    )
    let ffmpegTemporaryDirectory = config.ffmpegTemporaryDirectory.map {
      URL(fileURLWithPath: $0, isDirectory: true)
    } ?? outputDirectory
    let ffmpegURL = config.ffmpeg.map { URL(fileURLWithPath: $0) }
    let sourceURL: URL
    if let parsed = URL(string: config.input),
      parsed.scheme?.lowercased() == "http" || parsed.scheme?.lowercased() == "https"
    {
      sourceURL = parsed
    } else {
      sourceURL = URL(fileURLWithPath: config.input)
    }
    let preparedInput: (url: URL, temporary: URL?)
    if backend == .ffmpegSoftware {
      guard sourceURL.isFileURL else {
        throw NativePreviewError.invalidConfiguration("FFmpeg diagnostic decoder supports local files only")
      }
      preparedInput = (sourceURL, nil)
    } else {
      preparedInput = try await NativeExportSupport.prepareInput(
        source: sourceURL, ffmpeg: ffmpegURL, directory: ffmpegTemporaryDirectory)
    }
    defer {
      if let temporary = preparedInput.temporary {
        try? FileManager.default.removeItem(at: temporary)
      }
    }

    let resumeBaseStart = config.outputCoreStartNanoseconds ?? config.startNanoseconds
    let resumedSegments: [SegmentEvent]
    if config.resumeExistingSegments == true,
      config.isExport, !config.isWorker,
      config.exportDetectionMasks != true
    {
      resumedSegments = await NativeExportSupport.resumableSegments(
        in: outputDirectory,
        generation: config.generation,
        firstStartNanoseconds: resumeBaseStart,
        codec: (config.videoCodec?.lowercased() == "h264")
          ? "h264_videotoolbox" : "hevc_videotoolbox"
      )
    } else {
      resumedSegments = []
    }
    let resumeOutputStartNanoseconds = resumedSegments.last?.endNs
    // Re-decode a short lead-in for detector/restorer temporal context, but do not emit it again.
    let effectiveDecodeStartNanoseconds = resumeOutputStartNanoseconds.map {
      max(config.startNanoseconds, $0 - 500_000_000)
    } ?? config.startNanoseconds

    // ROI Refine takes minutes per batch, so a decode ring sized for the clip only parks ~8 MB frames that push
    // the refine pack's DiT weights out of RAM (the GPU then idles on page-ins). The batch being detected and the
    // one being processed hold their own frames; the ring only has to cover decoder jitter.
    // MIOH_ROI_REFINE_RING overrides the 32-frame ring.
    let usesROIRefine = (config.roiEnhancerStrength ?? 0) > 0
      && config.roiEnhancerModel.map { ROIRefinePack.isRoot(URL(fileURLWithPath: $0)) } == true
    let roiMemoryFirst = ROIRefineMemoryPolicy.isEnabled(
      isROIRefine: usesROIRefine, environment: ProcessInfo.processInfo.environment, preference: config.roiRefineMemoryFirst)
    let roiRefineRingCapacity = max(
      1, config.roiRefineRingCapacity ?? (roiMemoryFirst ? 8 : (ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_RING"].flatMap(Int.init) ?? 32)))
    let ring = PixelBufferRing(
      capacity: usesROIRefine
        ? min(config.ringCapacity, roiRefineRingCapacity) : config.ringCapacity,
      diagnostics: diagnostics)
    let decoder = try await ContinuousVideoDecoder(
      input: preparedInput.url,
      expectedRemoteByteCount: config.inputByteCount,
      expectedRemoteSHA256: config.inputSHA256,
      startNanoseconds: effectiveDecodeStartNanoseconds,
      endNanoseconds: config.decodeEndNanoseconds,
      backend: backend,
      ffmpeg: ffmpegURL,
      diagnostics: diagnostics,
      ring: ring
    )
    let video = try await decoder.description()
    diagnostics?.report(event: "source_info", extra: [
      "width": video.width, "height": video.height,
      "source_fps": Double(video.fpsNumerator) / Double(video.fpsDenominator),
      "source_average_fps": video.averageFPS,
      "duration_seconds": video.durationSeconds,
      "temporal_batch_frames": config.temporalBatchFrames,
      "parallel_workers": config.nativeParallelWorkers ?? 1,
      "h264_display_order_recovery": decoder.repairsMalformedH264DisplayOrder,
    ])
    let sourceFPS = Double(video.fpsNumerator) / Double(video.fpsDenominator)
    let maximumTargetRate: (numerator: Int, denominator: Int)? =
      config.maximumFPS.flatMap { maximum in
        let rate = NTSCFrameRate.target(
          wholeFPS: max(1, maximum),
          sourceNumerator: video.fpsNumerator,
          sourceDenominator: video.fpsDenominator
        )
        let maximumValue = Double(rate.numerator) / Double(rate.denominator)
        return sourceFPS > maximumValue + 0.01 ? rate : nil
      }
    let requestedTargetRate: (numerator: Int, denominator: Int)? =
      maximumTargetRate ?? config.targetFPS.map {
      requested in
      if let denominator = config.targetFPSDenominator {
        return (max(1, requested), max(1, denominator))
      }
      return NTSCFrameRate.target(
        wholeFPS: max(1, requested),
        sourceNumerator: video.fpsNumerator,
        sourceDenominator: video.fpsDenominator
      )
    }
    // A nominal 29.97fps source can carry small timestamp jitter (common in
    // downloaded HLS recordings). Running an identical 30000/1001 request
    // through the down-conversion slot gate can classify adjacent source
    // frames into one slot, then compact the resulting holes in the CFR
    // writer. Preserve every decoded frame when the requested rate already
    // equals the source rate.
    let sourceRate = (
      numerator: video.fpsNumerator,
      denominator: video.fpsDenominator
    )
    let targetRate = requestedTargetRate.flatMap { requested in
      SourceFrameRate.matches(requested, sourceRate) ? nil : requested
    }
    let targetFPSValue = targetRate.map {
      Double($0.numerator) / Double($0.denominator)
    }
    if let targetFPSValue, targetFPSValue > sourceFPS + 0.01 {
      throw NativePreviewError.invalidConfiguration(
        String(
          format:
            "Swift native FPS conversion currently supports down-conversion only (source %.3ffps, requested %.3ffps)",
          sourceFPS,
          targetFPSValue
        )
      )
    }
    let outputFPSNumerator = targetRate?.numerator ?? video.fpsNumerator
    let outputFPSDenominator = targetRate?.denominator ?? video.fpsDenominator
    let maskJSON: DetectionMaskJSONWriter?
    if config.exportDetectionMasks == true {
      guard let outputFile = config.outputFile else {
        throw NativePreviewError.invalidConfiguration("detection mask JSON requires outputFile")
      }
      maskJSON = try DetectionMaskJSONWriter(
        outputVideo: URL(fileURLWithPath: outputFile), width: video.width, height: video.height,
        sourceFPSNumerator: video.fpsNumerator, sourceFPSDenominator: video.fpsDenominator,
        outputFPSNumerator: outputFPSNumerator, outputFPSDenominator: outputFPSDenominator,
        emptyLookahead: config.detectionBackend == "celfnet" ? 1 : max(1, config.detectionEmptyLookahead ?? 0),
        maskReuseSkipFrames: config.detectionBackend == "celfnet" ? 0 : min(max(config.detectionMaskReuseSkipFrames ?? 0, 0), 8),
        multiMosaicMode: config.multiMosaicMode ?? "perDetection",
        overwrite: config.overwriteDetectionMasks ?? false)
    } else {
      maskJSON = nil
    }
    defer { try? maskJSON?.finish(complete: false) }
    let requestedSegmentSeconds: Double
    if config.isExport {
      switch config.splitMode ?? "duration" {
      case "none":
        requestedSegmentSeconds = max(1, video.durationSeconds + 1)
      case "count":
        requestedSegmentSeconds = max(
          1,
          video.durationSeconds / Double(max(1, config.segmentCount ?? 1))
        )
      default:
        requestedSegmentSeconds = max(1, config.segmentSeconds)
      }
    } else {
      requestedSegmentSeconds = config.segmentSeconds
    }
    // A user-visible "no split" export still closes the internal
    // AVAssetWriter regularly. The completed files are concatenated into one
    // final output by finishExport(), while VideoToolbox releases its retained
    // IOSurfaces at each internal boundary.
    let writerSegmentSeconds = config.isExport
      ? min(maximumInternalExportSegmentSeconds, requestedSegmentSeconds)
      : requestedSegmentSeconds
    let detector: (any NativeDetecting)?
    if config.sceneFrames != nil, config.detectionBackend == "original" {
      detector = nil
    } else if config.detectionBackend == "celfnet" {
      detector = try await CelfNetCoreMLDetector(
        modelURL: URL(fileURLWithPath: config.detectionModel)
      )
    } else if config.detectionBackend == "rfdetr" {
#if MIOH_PORTABLE_COREAI
      throw NativePreviewError.invalidConfiguration("Unsupported detection backend")
#else
      detector = try await RFDETRDetector(
        modelURL: URL(fileURLWithPath: config.detectionModel),
        resolution: config.detectionInputSize ?? 576,
        queries: config.detectionQueries ?? 200,
        logitClasses: config.detectionLogitClasses ?? 3,
        maxDetections: config.detectionMaxDet ?? 16,
        computeUnits: config.detectionComputeUnits
      )
#endif
    } else {
      detector = try await CoreAIDetector(
        modelURL: URL(fileURLWithPath: config.detectionModel),
        candidateChannels: config.detectionCandidateChannels,
        computeUnits: config.detectionComputeUnits
      )
    }
    let swiftVRAsset: URL? = (config.roiEnhancerStrength ?? 0) > 0
      ? config.roiEnhancerModel.flatMap { path in
          let url = URL(fileURLWithPath: path)
          return SwiftVRROIAssets.isRoot(url) ? url : nil
        }
      : nil
    let swiftVR: SwiftVRSceneEnhancer?
    if let swiftVRAsset {
      // SwiftVR takes seconds per scene, so it is offered for local exports
      // only. Its direct replacement would discard the Expert ROI blend.
      guard config.isExport, !config.isWorker else {
        throw NativePreviewError.invalidConfiguration(
          "SwiftVR ROI enhancement requires a local export"
        )
      }
      guard config.roiExpertMode != true else {
        throw NativePreviewError.invalidConfiguration(
          "SwiftVR ROI enhancement requires Expert ROI to be off"
        )
      }
      swiftVR = try SwiftVRSceneEnhancer(
        model: swiftVRAsset,
        strength: config.roiEnhancerStrength ?? 1,
        scale: config.roiEnhancerScale == 2 ? 2 : 4,
        temporalFilter: config.swiftVRTemporalFilter ?? 0,
        stabilizationRadius: config.swiftVRStabilizationRadius ?? 1,
        frameSmoothing: config.swiftVRFrameSmoothing ?? 0
      )
    } else {
      swiftVR = nil
    }
    defer { swiftVR?.close() }
    let roiRefinerAsset: URL? = (config.roiEnhancerStrength ?? 0) > 0
      ? config.roiEnhancerModel.flatMap { path in
          let url = URL(fileURLWithPath: path)
          return ROIRefinePack.isRoot(url) ? url : nil
        }
      : nil
    let roiRefiner: ROIRefineSceneEnhancer?
    if let roiRefinerAsset {
      // Like SwiftVR: seconds per scene, local exports only, direct replacement (no Expert ROI blend).
      guard config.isExport, !config.isWorker else {
        throw NativePreviewError.invalidConfiguration("ROI Refine requires a local export")
      }
      guard config.roiExpertMode != true else {
        throw NativePreviewError.invalidConfiguration("ROI Refine requires Expert ROI to be off")
      }
      roiRefiner = try await ROIRefineSceneEnhancer(
        pack: roiRefinerAsset,
        strength: config.roiEnhancerStrength ?? 1,
        temporalFilter: config.swiftVRTemporalFilter ?? 0,
        stabilizationRadius: config.swiftVRStabilizationRadius ?? 1,
        frameSmoothing: config.swiftVRFrameSmoothing ?? 0,
        framesPerSecond: Double(outputFPSNumerator) / Double(outputFPSDenominator),
        guideIsMosaic: config.restorationRunner == passthroughRestorationRunnerName,
        distillModel: config.roiRefineDistillModel.map { URL(fileURLWithPath: $0) },
        distillMinimumCrop: config.roiRefineDistillMinimumCrop ?? 512,
        distillStrength: config.roiRefineDistillStrength ?? 1,
        maximumWindowSide: config.roiRefineMaximumWindowSide ?? 512,
        conditionFrames: config.roiRefineConditionFrames ?? 9,
        steps: config.roiRefineSteps ?? 2,
        colourMatch: config.roiRefineColourMatch ?? true,
        outputCorrections: config.roiRefineOutputCorrections,
        temporalNoiseCorrelation: config.roiRefineTemporalNoiseCorrelation ?? 0,
        seed: UInt64(max(0, config.roiRefineSeed ?? 42)),
        memoryFirst: config.roiRefineMemoryFirst,
        mlxCacheMiB: config.roiRefineMLXCacheMiB,
        alignedVAE: config.roiRefineAlignedVAE ?? true,
        pruneTokens: config.roiRefinePruneTokens ?? true,
        tensorOpsTile: config.roiRefineTensorOpsTile ?? "auto",
        preserveRestoration: config.roiRefinePreserveRestoration ?? true,
        maximumNoiseSigma: config.roiRefineMaximumNoiseSigma ?? 0.5,
        windowFrames: config.roiRefineWindowFrames ?? 33,
        windowHop: config.roiRefineWindowHop ?? 0,
        guidance: (config.roiRefineCFGScale ?? 1, config.roiRefineSTGScale ?? 0, config.roiRefineGuidanceRescale ?? 0)
      )
    } else {
      roiRefiner = nil
    }
    defer { roiRefiner?.close() }
    // SwiftVR keeps the configured lanes: they take turns running it.
    let requestedNativeParallelWorkers = config.isExport && !config.isWorker
      ? min(max(config.nativeParallelWorkers ?? 1, 1), 10)
      : 1
    // Every extra lane loads another BasicVSR runner and retains an entire
    // output batch while waiting for the same serial ROI server. Bound those
    // duplicates before reducing any model resolution or temporal context.
    let nativeParallelWorkers = ROIRefineMemoryPolicy.workers(
      requested: requestedNativeParallelWorkers, memoryFirst: roiMemoryFirst)
    if roiMemoryFirst {
      FileHandle.standardError.write(Data(
        "ROI Refine: memory priority enabled; native lanes 1 (requested \(requestedNativeParallelWorkers)), decode ring up to \(roiRefineRingCapacity) frames; model/canvas/steps unchanged\n".utf8))
    }
    let restoreEffects = NativeRestoreEffects(
      sharpen: max(0, min(5, config.sharpenStrength ?? 0)),
      detail: max(0, min(1, config.detailBoost ?? 0)),
      texture: max(0, min(1, config.textureMix ?? 0)),
      smoothing: max(0, min(1, config.smoothStrength ?? 0)),
      upscale: max(1, min(4, config.effectUpscale ?? 1))
    )
    // Every lane can transiently retain the current full output batch, the
    // previous composited generation and a second generation while another
    // mosaic scene is composited. Do not divide this pool by the lane count:
    // doing so deadlocks multi-lane exports on dense/multiple detections.
    let perProcessorOutputLimit = max(
      64,
      config.temporalBatchFrames * 3 + overlap * 2 + 16
    )
    var processors: [NativeFrameProcessor] = []
    processors.reserveCapacity(nativeParallelWorkers)
    for _ in 0..<nativeParallelWorkers {
      let restorer: any NativeRestoring
      if config.restorationRunner == passthroughRestorationRunnerName {
        restorer = PassthroughRestorer()
      } else if let fixedFrames = config.restorationFrameCount {
        restorer = try FixedRestorerBridge(
          runner: URL(fileURLWithPath: config.restorationRunner),
          model: URL(fileURLWithPath: config.restorationModels),
          frameCount: fixedFrames
        )
      } else {
        restorer = try VariableRestorerBridge(
          runner: URL(fileURLWithPath: config.restorationRunner),
          models: URL(fileURLWithPath: config.restorationModels),
          maximumFrames: config.temporalBatchFrames
        )
      }
      let roiEnhancer: NativeROIEnhancer?
      if let modelPath = config.roiEnhancerModel, swiftVRAsset == nil, roiRefinerAsset == nil,
        (config.roiEnhancerStrength ?? 0) > 0
      {
        roiEnhancer = try await NativeROIEnhancer(
          modelURL: URL(fileURLWithPath: modelPath),
          scale: config.roiEnhancerScale ?? 4,
          strength: config.roiEnhancerStrength ?? 0,
          frameSmoothing: config.swiftVRFrameSmoothing ?? 0,
          temporalFilter: config.swiftVRTemporalFilter ?? 0
        )
      } else {
        roiEnhancer = nil
      }
      processors.append(
        try NativeFrameProcessor(
          width: video.width,
          height: video.height,
          restorer: restorer,
          roiEnhancer: roiEnhancer,
          swiftVR: swiftVR,
          roiRefiner: roiRefiner,
          roiExpertMode: config.roiExpertMode ?? false,
          blendFeather: config.blendFeather ?? 1,
          restoreMaskOnly: config.restoreMaskOnly ?? false,
          labelFieldMode: config.multiMosaicMode == "labelField",
          effects: restoreEffects,
          outputBufferLimit: perProcessorOutputLimit,
          detectionEmptyLookahead: config.detectionEmptyLookahead ?? 0,
          clipOverlap: overlap
        )
      )
    }
    let codec: AVVideoCodecType
    switch config.videoCodec?.lowercased() {
    case "h264":
      codec = .h264
    case "hevc":
      codec = .hevc
    default:
      // Preview configurations predate the export-only codec field and omit
      // it. Preserve their established low-latency H.264 contract; only a
      // full-file export defaults to HEVC.
      codec = config.isExport ? .hevc : .h264
    }
    let sourceBasedBitRate: Int? = video.estimatedDataRate > 0
      ? Int(
        min(
          120_000_000,
          max(
            2_000_000,
            video.estimatedDataRate * (config.bitrateMultiplier ?? 3)
          )
        )
      )
      : nil
    let writer = try SegmentWriter(
      outputDirectory: outputDirectory,
      width: video.width,
      height: video.height,
      fpsNumerator: outputFPSNumerator,
      fpsDenominator: outputFPSDenominator,
      generation: config.generation,
      segmentSeconds: writerSegmentSeconds,
      codec: codec,
      averageBitRate: config.averageBitRate ?? sourceBasedBitRate,
      realTime: !config.isExport,
      filePrefix: config.isExport ? "export" : "preview",
      startingSequence: resumedSegments.count
    )
    let control = PreviewControl(
      bufferLimitSeconds: config.isExport
        ? Double.greatestFiniteMagnitude
        : config.bufferLimitSeconds
    )
    let wallStart = ProcessInfo.processInfo.systemUptime
    diagnostics?.end(setupToken, stage: "setup")
    swiftVR?.shouldStop = { control.shouldStop() }
    control.runReader()
    emit([
      "kind": "ready",
      "generation": config.generation,
      "decoder_backend": backend.rawValue,
      "duration": video.durationSeconds,
      "fps": Double(outputFPSNumerator) / Double(outputFPSDenominator),
      "source_fps": sourceFPS,
      "source_average_fps": video.averageFPS,
      "fps_conversion_stage": targetRate == nil
        ? "none"
        : ((config.preFPSConversion ?? false) ? "before_restore" : "after_restore"),
      "width": video.width,
      "height": video.height,
      "segment_seconds": writerSegmentSeconds,
      "requested_segment_seconds": requestedSegmentSeconds,
      "internal_segment_seconds": writerSegmentSeconds,
      "output_buffer_limit": perProcessorOutputLimit
        * nativeParallelWorkers,
      "native_parallel_workers": nativeParallelWorkers,
      "resumed_segments": resumedSegments.count,
      "resume_position_seconds": Double(resumeOutputStartNanoseconds ?? resumeBaseStart)
        / 1_000_000_000,
      "detection_mask_reuse_skip_frames": config.detectionBackend == "celfnet" ? 0 : min(
        max(config.detectionMaskReuseSkipFrames ?? 0, 0),
        8
      ),
      "h264_display_order_recovery":
        decoder.repairsMalformedH264DisplayOrder,
      "pipeline": config.isExport
        ? (config.isWorker
          ? "swift-native-cluster-worker"
          : "swift-native-export")
        : "swift-cvpixelbuffer-ring-coreai",
    ])
    try decoder.start()
    var pendingEncoding: Task<([SegmentEvent], Int), Error>?
    var pendingProcessing: [NativePendingProcessingBatch] = []
    pendingProcessing.reserveCapacity(nativeParallelWorkers)
    do {
      var nextSequence = resumedSegments.count
      var decodedFrames = 0
      var detectedFrames = 0
      var restoredBatches = 0
      var detectionSeconds = 0.0
      var completedSegments: [SegmentEvent] = resumedSegments
      let resumedFrameEstimate = resumedSegments.reduce(0) { count, segment in
        count + Int((Double(segment.endNs - segment.startNs) / 1_000_000_000
          * Double(outputFPSNumerator) / Double(outputFPSDenominator)).rounded())
      }
      var encodedFrames = resumedFrameEstimate
      var deferredCrossfadeTail: [ProcessedFrame] = []
      var postRestorationFrameRateGate: PTSFrameRateGate? =
        (config.preFPSConversion ?? false)
        ? nil
        : targetRate.map {
          PTSFrameRateGate(numerator: $0.numerator, denominator: $0.denominator, previousPTS: config.scenePreviousPTS)
        }
      // Bounded by one processed clip plus its deferred crossfade tail. Keep
      // CELF's gap-filled state until this exact frame reaches output, rather
      // than recording the earlier tracker-only state in the detection task.
      var maskExportFrames: [Int64: DetectedFrame] = [:]

      func appendMaskJSON(_ frame: ProcessedFrame) throws {
        guard let maskJSON else { return }
        guard let item = maskExportFrames.removeValue(forKey: frame.ptsNanoseconds) else {
          throw NativePreviewError.export("missing detection mask metadata for output frame")
        }
        try maskJSON.append(
          ptsNanoseconds: frame.ptsNanoseconds, detectionStatus: item.detectionStatus,
          observationPTS: item.observationPTS,
          regions: try item.detections.map {
            try detectionMaskJSONRegion($0, width: video.width, height: video.height)
          },
          celf: DetectionMaskJSONCELF.capture(item.labelField, width: video.width, height: video.height),
          celfCrossfadePrevious: DetectionMaskJSONCELF.capture(frame.celfCrossfadePrevious, width: video.width, height: video.height),
          crossfadeLaterWeight: frame.crossfadeLaterWeight)
      }

      @inline(__always)
      func belongsToCoreOutput(_ ptsNanoseconds: Int64) -> Bool {
        if let resumeOutputStartNanoseconds,
          ptsNanoseconds < resumeOutputStartNanoseconds
        {
          return false
        }
        if let start = config.outputCoreStartNanoseconds,
          ptsNanoseconds < start
        {
          return false
        }
        if let end = config.outputCoreEndNanoseconds,
          ptsNanoseconds >= end
        {
          return false
        }
        return true
      }

      // Each native lane owns an independent Core AI runner and processor.
      // Detection may fill one batch per lane while the ordered consumer
      // returns completed batches to VideoToolbox in original PTS order.
      let availableBatchSlots = DispatchSemaphore(
        value: nativeParallelWorkers
      )
      var nextProcessorIndex = 0

      func encodeProcessedBatch(
        _ pending: NativePendingProcessingBatch,
        result: NativeProcessedBatch
      ) async throws {
        let detectedBatch = pending.detectedBatch
        let batch = detectedBatch.frames
        let outputs = result.outputs
        var previousCELF: [Int64: LabelFieldFrame] = [:]
        if maskJSON != nil {
          for (index, item) in batch.enumerated() {
            let pts = item.frame.ptsNanoseconds
            if let earlier = maskExportFrames[pts]?.labelField { previousCELF[pts] = earlier }
            if index >= detectedBatch.skipPrefix || maskExportFrames[pts] != nil {
              maskExportFrames[pts] = item
            }
          }
        }
        restoredBatches += result.restoredSceneCount
        if let encodingTask = pendingEncoding {
          let (segments, completedNextSequence) = try await encodingTask.value
          for segment in segments {
            emitSegment(segment, generation: config.generation)
            completedSegments.append(segment)
          }
          nextSequence = completedNextSequence
        }
        // A completed detached Task retains its captured frame array until
        // the handle is released. Drop it before crossfade allocates the next
        // generation of pixel buffers.
        pendingEncoding = nil
        let startingSequence = nextSequence
        var framesToEncode: [ProcessedFrame] = []
        if (config.crossfade ?? false), overlap > 0 {
          let prefixCount = min(detectedBatch.skipPrefix, outputs.count)
          let matchedCount = min(prefixCount, deferredCrossfadeTail.count)
          if matchedCount > 0 {
            for index in 0..<matchedCount {
              framesToEncode.append(
                ProcessedFrame(
                  pixelBuffer: try pending.processor.crossfade(
                    earlier: deferredCrossfadeTail[index].pixelBuffer,
                    later: outputs[index],
                    laterWeight: Float(index + 1)
                      / Float(matchedCount + 1)
                  ),
                  ptsNanoseconds:
                    deferredCrossfadeTail[index].ptsNanoseconds,
                  celfCrossfadePrevious: previousCELF[deferredCrossfadeTail[index].ptsNanoseconds],
                  crossfadeLaterWeight: Float(index + 1) / Float(matchedCount + 1)
                )
              )
            }
          }
          if deferredCrossfadeTail.count > matchedCount {
            framesToEncode.append(
              contentsOf: deferredCrossfadeTail[matchedCount...]
            )
          }
          if prefixCount > matchedCount {
            for index in matchedCount..<prefixCount {
              framesToEncode.append(
                ProcessedFrame(
                  pixelBuffer: outputs[index],
                  ptsNanoseconds: batch[index].frame.ptsNanoseconds
                )
              )
            }
          }
          let uniqueCount = max(0, outputs.count - prefixCount)
          let tailCount = min(overlap, uniqueCount)
          let bodyEnd = outputs.count - tailCount
          if prefixCount < bodyEnd {
            for index in prefixCount..<bodyEnd {
              framesToEncode.append(
                ProcessedFrame(
                  pixelBuffer: outputs[index],
                  ptsNanoseconds: batch[index].frame.ptsNanoseconds
                )
              )
            }
          }
          deferredCrossfadeTail = []
          if tailCount > 0 {
            for index in bodyEnd..<outputs.count {
              deferredCrossfadeTail.append(
                ProcessedFrame(
                  pixelBuffer: outputs[index],
                  ptsNanoseconds: batch[index].frame.ptsNanoseconds
                )
              )
            }
          }
        } else {
          for index in detectedBatch.skipPrefix..<outputs.count {
            framesToEncode.append(
              ProcessedFrame(
                pixelBuffer: outputs[index],
                ptsNanoseconds: batch[index].frame.ptsNanoseconds
              )
            )
          }
        }
        let acceptedFrames = framesToEncode.filter { frame in
          let accepted: Bool
          if var gate = postRestorationFrameRateGate {
            accepted = gate.accepts(frame.ptsNanoseconds)
            postRestorationFrameRateGate = gate
          } else {
            accepted = true
          }
          let keep = accepted && belongsToCoreOutput(frame.ptsNanoseconds)
          if !keep { maskExportFrames.removeValue(forKey: frame.ptsNanoseconds) }
          return keep
        }
        for frame in acceptedFrames { try appendMaskJSON(frame) }
        pendingEncoding = Task.detached(priority: .userInitiated) {
          let token = diagnostics?.begin("encode")
          defer { diagnostics?.end(token, stage: "encode") }
          var completedSegments: [SegmentEvent] = []
          var encodingNextSequence = startingSequence
          for frame in acceptedFrames {
            guard (
              config.isExport
                ? !control.shouldStop()
                : control.waitForCapacity(
                  nextSequence: encodingNextSequence,
                  segmentSeconds: config.segmentSeconds
                )
            ) else {
              break
            }
            if let segment = try await writer.append(
              pixelBuffer: frame.pixelBuffer,
              ptsNanoseconds: frame.ptsNanoseconds
            ) {
              completedSegments.append(segment)
              encodingNextSequence = segment.sequence + 1
            }
            diagnostics?.frames("encoded", count: 1, pts: frame.ptsNanoseconds)
          }
          return (completedSegments, encodingNextSequence)
        }
        encodedFrames += acceptedFrames.count
        if config.isExport, let last = batch.last {
          let progressStart = Double(config.outputCoreStartNanoseconds ?? 0)
            / 1_000_000_000
          let progressEnd = config.outputCoreEndNanoseconds.map {
            Double($0) / 1_000_000_000
          } ?? video.durationSeconds
          let position = Double(last.frame.ptsNanoseconds) / 1_000_000_000
          let percent = min(
            100,
            max(0, (position - progressStart)
              / max(0.001, progressEnd - progressStart) * 100)
          )
          let elapsed = max(0.001, ProcessInfo.processInfo.systemUptime - wallStart)
          // Resumed frames were produced by the earlier run. Do not count
          // them against this process's elapsed time or both throughput and
          // ETA become wildly optimistic immediately after a resume.
          let activeEncodedFrames = max(0, encodedFrames - resumedFrameEstimate)
          let throughput = Double(activeEncodedFrames) / elapsed
          let remainingFrames = max(0, progressEnd - position)
            * Double(outputFPSNumerator) / Double(outputFPSDenominator)
          let eta = throughput > 0 ? remainingFrames / throughput : 0
          emit([
            "kind": "export_progress",
            "generation": config.generation,
            "percent": percent,
            "position_seconds": position,
            "duration_seconds": video.durationSeconds,
            "encoded_frames": encodedFrames,
            "processed_encoded_frames": activeEncodedFrames,
            "elapsed_seconds": elapsed,
            "throughput_fps": throughput,
            "eta_seconds": eta,
          ])
        }
      }

      func launchProcessing(_ detectedBatch: DetectedBatch) {
        let processor = processors[nextProcessorIndex]
        nextProcessorIndex = (nextProcessorIndex + 1) % processors.count
        let batch = detectedBatch.frames
        let task = Task.detached(priority: .userInitiated) {
          let token = diagnostics?.begin("restore_batch")
          let beforePreparation = processor.preparationSeconds
          let beforeRestoration = processor.restorationSeconds
          let beforeComposition = processor.compositionSeconds
          defer {
            diagnostics?.end(token, stage: "restore_batch")
            diagnostics?.addSeconds("prepare", processor.preparationSeconds - beforePreparation)
            diagnostics?.addSeconds("restore_and_enhance", processor.restorationSeconds - beforeRestoration)
            diagnostics?.addSeconds("compose", processor.compositionSeconds - beforeComposition)
          }
          let outputs = try await processor.process(batch,
            skipPrefix: detectedBatch.skipPrefix)
          diagnostics?.frames("restored_batches", count: 1)
          diagnostics?.frames("restored_scenes", count: processor.lastRestoredSceneCount)
          return NativeProcessedBatch(
            outputs: outputs,
            restoredSceneCount: processor.lastRestoredSceneCount
          )
        }
        pendingProcessing.append(
          NativePendingProcessingBatch(
            detectedBatch: detectedBatch,
            processor: processor,
            task: task
          )
        )
      }

      func drainNextProcessing() async throws {
        guard !pendingProcessing.isEmpty else { return }
        let pending = pendingProcessing.removeFirst()
        do {
          // Results are consumed in input order, preserving overlap,
          // frame-rate gating and writer PTS. Releasing this one slot now
          // lets detection enqueue the next batch immediately instead of
          // waiting for every lane in a fixed wave to finish.
          let result = try await pending.task.value
          try await encodeProcessedBatch(pending, result: result)
          availableBatchSlots.signal()
        } catch {
          pending.task.cancel()
          _ = try? await pending.task.value
          availableBatchSlots.signal()
          throw error
        }
      }

      func flushProcessing() async throws {
        while !pendingProcessing.isEmpty {
          try await drainNextProcessing()
        }
      }

      func cancelPendingProcessing() async {
        let wave = pendingProcessing
        pendingProcessing.removeAll(keepingCapacity: false)
        for pending in wave { pending.task.cancel() }
        for pending in wave { _ = try? await pending.task.value }
        for _ in wave { availableBatchSlots.signal() }
      }

      let detectionEvents = AsyncThrowingStream<
        DetectionPipelineEvent, Error
      > { continuation in
        let detectionTask = Task.detached(priority: .userInitiated) {
          do {
            var pending: [DetectedFrame] = []
            pending.reserveCapacity(config.temporalBatchFrames)
            var localDecodedFrames = 0
            var localDetectedFrames = 0
            var localDetectionSeconds = 0.0
            var batchIndex = 0
            var newFramesSinceYield = 0
            let detectionMaskReuseSkipFrames = config.detectionBackend == "celfnet" ? 0 : min(
              max(config.detectionMaskReuseSkipFrames ?? 0, 0),
              8
            )
            let emptyLookaheadFrames = config.detectionBackend == "celfnet" ? 1 : max(
              1,
              config.detectionEmptyLookahead ?? 0
            )
            let labelFieldTracker = config.multiMosaicMode == "labelField"
              ? MosaicLabelFieldTracker(
                width: video.width, height: video.height,
                feather: Double(config.blendFeather ?? 1))
              : nil
            var lookaheadWindow: [DecodedFrame] = []
            lookaheadWindow.reserveCapacity(emptyLookaheadFrames)
            var preRestorationFrameRateGate: PTSFrameRateGate? =
              (config.preFPSConversion ?? false)
              ? targetRate.map {
                PTSFrameRateGate(
                  numerator: $0.numerator,
                  denominator: $0.denominator, previousPTS: config.scenePreviousPTS
                )
              }
              : nil

            func yieldPending() {
              guard !pending.isEmpty, newFramesSinceYield > 0 else { return }
              if labelFieldTracker != nil {
                fillLabelFieldGaps(&pending, maximumGap: 10)
              }
              let waitToken = diagnostics?.begin("restore_capacity_wait")
              availableBatchSlots.wait()
              diagnostics?.end(waitToken, stage: "restore_capacity_wait")
              if control.shouldStop() {
                availableBatchSlots.signal()
                return
              }
              let skipPrefix = batchIndex == 0 ? 0 : overlap
              continuation.yield(
                .batch(
                  DetectedBatch(frames: pending, skipPrefix: skipPrefix)
                )
              )
              batchIndex += 1
              if overlap > 0 {
                pending = Array(pending.suffix(overlap))
              } else {
                pending.removeAll(keepingCapacity: true)
              }
              newFramesSinceYield = 0
            }

            func inferDetections(
              _ frame: DecodedFrame
            ) async throws -> [Detection] {
              guard let detector else { return [] }
              let token = diagnostics?.begin("detect")
              defer { diagnostics?.end(token, stage: "detect") }
              let detectionStart = Date()
              let allDetections = try await detector.detect(
                frame.pixelBuffer,
                confidenceThreshold: config.confidenceThreshold,
                iouThreshold: config.iouThreshold
              )
              localDetectionSeconds += Date().timeIntervalSince(
                detectionStart
              )
              diagnostics?.frames("detected", count: 1, pts: frame.ptsNanoseconds)
              diagnostics?.frames("detection_boxes", count: allDetections.count)
              diagnostics?.gauge("last_detection_boxes", Double(allDetections.count))
              return (config.detectFaceMosaics ?? false)
                ? allDetections.filter { $0.classIndex == 0 }
                : allDetections
            }

            func appendDetectedFrame(
              _ frame: DecodedFrame,
              detections: [Detection],
              detectionStatus: String = "model",
              observationPTS: Int64? = nil
            ) {
              // Keep every model result, including a single-frame observation.
              // Temporal confirmation must not discard a restoration ROI.
              if !detections.isEmpty {
                localDetectedFrames += 1
              }
              // CELF runs here, once per frame in decode order, so tracks
              // carry across batches and parallel lanes.
              let labelField = labelFieldTracker.map { tracker in
                tracker.update(
                  observations: detections.compactMap {
                    labelFieldObservation(
                      $0, sourceWidth: video.width, sourceHeight: video.height)
                  },
                  luma: { labelFieldLuma(frame.pixelBuffer, $0) },
                  thumbnail: labelFieldThumbnail(frame.pixelBuffer)
                )
              }
              pending.append(
                DetectedFrame(
                  frame: frame, detections: detections,
                  detectionStatus: detectionStatus,
                  observationPTS: detectionStatus == "empty_lookahead" ? nil : (observationPTS ?? frame.ptsNanoseconds),
                  labelField: labelField)
              )
              newFramesSinceYield += 1
              if pending.count == config.temporalBatchFrames {
                yieldPending()
              }
            }

            func processLookaheadWindow() async throws {
              guard !lookaheadWindow.isEmpty else { return }
              if lookaheadWindow.count == 1 {
                let detections = try await inferDetections(
                  lookaheadWindow[0]
                )
                appendDetectedFrame(
                  lookaheadWindow[0],
                  detections: detections
                )
                lookaheadWindow.removeAll(keepingCapacity: true)
                return
              }

              // Match Python's empty-lookahead contract: sample the first and
              // last frame. Only when both are empty may the whole range skip
              // inference. If either is positive, infer every middle frame;
              // reuse the endpoint results instead of evaluating them twice.
              let firstDetections = try await inferDetections(
                lookaheadWindow[0]
              )
              let lastIndex = lookaheadWindow.count - 1
              if detectionMaskReuseSkipFrames > 0 {
                // Preserve the empty-lookahead contract first: every window
                // still probes its endpoints, and only an all-empty endpoint
                // pair may suppress the middle. Mask reuse is then applied
                // inside a positive window, so the two optimizations never
                // multiply into a larger unobserved gap.
                let lastDetections = try await inferDetections(
                  lookaheadWindow[lastIndex]
                )
                if firstDetections.isEmpty && lastDetections.isEmpty {
                  for index in lookaheadWindow.indices {
                    appendDetectedFrame(lookaheadWindow[index], detections: [],
                      detectionStatus: index == 0 || index == lastIndex ? "model" : "empty_lookahead")
                  }
                  lookaheadWindow.removeAll(keepingCapacity: true)
                  return
                }

                let sampleStride = detectionMaskReuseSkipFrames + 1
                var sampled: [Int: [Detection]] = [
                  0: firstDetections,
                  lastIndex: lastDetections,
                ]
                var sampleIndex = sampleStride
                while sampleIndex < lastIndex {
                  sampled[sampleIndex] = try await inferDetections(
                    lookaheadWindow[sampleIndex]
                  )
                  sampleIndex += sampleStride
                }
                var reusedDetections = firstDetections
                var observationPTS = lookaheadWindow[0].ptsNanoseconds
                for index in lookaheadWindow.indices {
                  if let exact = sampled[index] {
                    reusedDetections = exact
                    observationPTS = lookaheadWindow[index].ptsNanoseconds
                  }
                  appendDetectedFrame(
                    lookaheadWindow[index],
                    detections: reusedDetections,
                    detectionStatus: sampled[index] == nil ? "reused" : "model",
                    observationPTS: observationPTS
                  )
                }
                lookaheadWindow.removeAll(keepingCapacity: true)
                return
              }
              if !firstDetections.isEmpty {
                // A positive first frame already commits this range to full
                // inference. Do not preflight the last frame and then infer
                // it a second time as part of the full range.
                appendDetectedFrame(
                  lookaheadWindow[0],
                  detections: firstDetections
                )
                for index in 1...lastIndex {
                  let detections = try await inferDetections(
                    lookaheadWindow[index]
                  )
                  appendDetectedFrame(
                    lookaheadWindow[index],
                    detections: detections
                  )
                }
                lookaheadWindow.removeAll(keepingCapacity: true)
                return
              }

              let lastDetections = try await inferDetections(
                lookaheadWindow[lastIndex]
              )
              if lastDetections.isEmpty {
                for index in lookaheadWindow.indices {
                  appendDetectedFrame(lookaheadWindow[index], detections: [],
                    detectionStatus: index == 0 || index == lastIndex ? "model" : "empty_lookahead")
                }
              } else {
                for index in lookaheadWindow.indices {
                  let detections: [Detection]
                  if index == 0 {
                    detections = firstDetections
                  } else if index == lastIndex {
                    detections = lastDetections
                  } else {
                    detections = try await inferDetections(
                      lookaheadWindow[index]
                    )
                  }
                  appendDetectedFrame(
                    lookaheadWindow[index],
                    detections: detections
                  )
                }
              }
              lookaheadWindow.removeAll(keepingCapacity: true)
            }

            while !control.shouldStop(), let frame = try ring.pop() {
              localDecodedFrames += 1
              if config.sceneFrames != nil, !belongsToCoreOutput(frame.ptsNanoseconds) { continue }
              if var gate = preRestorationFrameRateGate {
                let accepted = gate.accepts(frame.ptsNanoseconds)
                preRestorationFrameRateGate = gate
                if !accepted { continue }
              }
              lookaheadWindow.append(frame)
              if lookaheadWindow.count == emptyLookaheadFrames {
                try await processLookaheadWindow()
              }
            }
            if !control.shouldStop() {
              // Process the final partial range using the same endpoint rule.
              try await processLookaheadWindow()
              yieldPending()
              continuation.yield(
                .finished(
                  decodedFrames: localDecodedFrames,
                  detectedFrames: localDetectedFrames,
                  detectionSeconds: localDetectionSeconds
                )
              )
            }
            continuation.finish()
          } catch {
            continuation.finish(throwing: error)
          }
        }
        continuation.onTermination = { _ in
          detectionTask.cancel()
          for _ in 0...nativeParallelWorkers {
            availableBatchSlots.signal()
          }
        }
      }

      for try await event in detectionEvents {
        switch event {
        case .batch(let detectedBatch):
          launchProcessing(detectedBatch)
          if pendingProcessing.count == nativeParallelWorkers {
            try await drainNextProcessing()
          }
        case .finished(
          let completedDecodedFrames,
          let completedDetectedFrames,
          let completedDetectionSeconds
        ):
          try await flushProcessing()
          decodedFrames = completedDecodedFrames
          detectedFrames = completedDetectedFrames
          detectionSeconds = completedDetectionSeconds
        }
      }

      if control.shouldStop() {
        await cancelPendingProcessing()
        pendingEncoding?.cancel()
        _ = try? await pendingEncoding?.value
        pendingEncoding = nil
      } else {
        try await flushProcessing()
      }
      if !control.shouldStop() {
        if let encodingTask = pendingEncoding {
          let (segments, completedNextSequence) =
            try await encodingTask.value
          for segment in segments {
            emitSegment(segment, generation: config.generation)
            completedSegments.append(segment)
          }
          nextSequence = completedNextSequence
        }
        pendingEncoding = nil
        if !deferredCrossfadeTail.isEmpty {
          for frame in deferredCrossfadeTail {
            if var gate = postRestorationFrameRateGate {
              let accepted = gate.accepts(frame.ptsNanoseconds)
              postRestorationFrameRateGate = gate
              if !accepted {
                maskExportFrames.removeValue(forKey: frame.ptsNanoseconds)
                continue
              }
            }
            guard belongsToCoreOutput(frame.ptsNanoseconds) else { continue }
            if let segment = try await writer.append(
              pixelBuffer: frame.pixelBuffer,
              ptsNanoseconds: frame.ptsNanoseconds
            ) {
              emitSegment(segment, generation: config.generation)
              completedSegments.append(segment)
              nextSequence = segment.sequence + 1
            }
            try appendMaskJSON(frame)
            encodedFrames += 1
            diagnostics?.frames("encoded", count: 1, pts: frame.ptsNanoseconds)
          }
          deferredCrossfadeTail.removeAll(keepingCapacity: false)
        }
        if let segment = try await writer.finish() {
          emitSegment(segment, generation: config.generation)
          completedSegments.append(segment)
          nextSequence = segment.sequence + 1
        }
        if config.isExport {
          guard let outputFile = config.outputFile,
            let ffmpegURL
          else {
            throw NativePreviewError.invalidConfiguration(
              "export mode requires outputFile and ffmpeg"
            )
          }
          let finalOutput = URL(fileURLWithPath: outputFile)
          let finalizingToken = diagnostics?.begin("finalize")
          defer { diagnostics?.end(finalizingToken, stage: "finalize") }
          if let expected = config.sceneFrames {
            if targetRate == nil, encodedFrames != expected {
              throw NativePreviewError.export("シーンのフレーム数が一致しません（予定 \(expected)、出力 \(encodedFrames)）")
            }
            // A short scene can fit entirely in an FPS slot already emitted by its predecessor.
            if encodedFrames > 0 {
              try NativeExportSupport.finishWorkerExport(segments: completedSegments, output: finalOutput,
                ffmpeg: ffmpegURL, workingDirectory: ffmpegTemporaryDirectory, fastStart: false)
            }
          } else if config.isWorker {
            emit([
              "kind": "export_finalizing",
              "generation": config.generation,
              "message": "クラスタワーカー映像を確定しています",
            ])
            try NativeExportSupport.finishWorkerExport(
              segments: completedSegments,
              output: finalOutput,
              ffmpeg: ffmpegURL,
              workingDirectory: ffmpegTemporaryDirectory,
              fastStart: config.mp4FastStart ?? false
            )
            emit([
              "kind": "cluster_artifact",
              "generation": config.generation,
              "job_id": config.jobID ?? "",
              "attempt_id": config.attemptID ?? "",
              "path": finalOutput.path,
              "segment_paths": completedSegments.sorted {
                $0.sequence < $1.sequence
              }.map(\.path),
              "decode_start_ns": config.startNanoseconds,
              "decode_end_ns": config.decodeEndNanoseconds ?? 0,
              "core_start_ns": config.outputCoreStartNanoseconds ?? 0,
              "core_end_ns": config.outputCoreEndNanoseconds ?? 0,
              "frame_count": encodedFrames,
              "has_audio": false,
            ])
          } else {
            emit([
              "kind": "export_finalizing",
              "generation": config.generation,
              "message": "出力動画を確定しています",
            ])
            try NativeExportSupport.finishExport(
              segments: completedSegments,
              source: URL(fileURLWithPath: config.input),
              output: finalOutput,
              ffmpeg: ffmpegURL,
              workingDirectory: ffmpegTemporaryDirectory,
              fastStart: config.mp4FastStart ?? false,
              sourceStartNanoseconds: config.outputCoreStartNanoseconds,
              sourceEndNanoseconds: config.outputCoreEndNanoseconds
            )
          }
        }
        if let maskJSON {
          guard maskJSON.frameCount == encodedFrames else {
            throw NativePreviewError.export("detection mask/video frame count mismatch")
          }
          try maskJSON.finish(complete: true)
          emit(["kind": "mask_export_saved", "generation": config.generation,
                "path": maskJSON.outputURL.path, "frame_count": maskJSON.frameCount])
        }
        let elapsed = max(0.001, ProcessInfo.processInfo.systemUptime - wallStart)
        emit([
          "kind": "native_stats",
          "generation": config.generation,
          "decoded_frames": decodedFrames,
          "detected_frames": detectedFrames,
          "restored_batches": restoredBatches,
          "encoded_frames": encodedFrames,
          "source_fps": sourceFPS,
          "output_fps": Double(outputFPSNumerator)
            / Double(outputFPSDenominator),
          "detection_seconds": detectionSeconds,
          "preparation_seconds": processors.reduce(0) {
            $0 + $1.preparationSeconds
          },
          "restoration_seconds": processors.reduce(0) {
            $0 + $1.restorationSeconds
          },
          "composition_seconds": processors.reduce(0) {
            $0 + $1.compositionSeconds
          },
          "native_parallel_workers": nativeParallelWorkers,
          "elapsed_seconds": elapsed,
          "throughput_fps": Double(decodedFrames) / elapsed,
        ])
        var ended: [String: Any] = [
          "kind": "ended",
          "generation": config.generation,
        ]
        if let outputFile = config.outputFile {
          ended["output"] = outputFile
        }
        emit(ended)
      }
    } catch {
      for pending in pendingProcessing { pending.task.cancel() }
      for pending in pendingProcessing { _ = try? await pending.task.value }
      pendingProcessing.removeAll(keepingCapacity: false)
      pendingEncoding?.cancel()
      _ = try? await pendingEncoding?.value
      await decoder.stop()
      writer.discard()
      throw error
    }
    await decoder.stop()
    writer.discard()
  }

  private static func emitSegment(
    _ segment: SegmentEvent,
    generation: Int
  ) {
    emit([
      "kind": "segment",
      "generation": generation,
      "sequence": segment.sequence,
      "start_ns": segment.startNs,
      "end_ns": segment.endNs,
      "path": segment.path,
      "codec": segment.codec,
    ])
    emit([
      "kind": "progress",
      "generation": generation,
      "position_ns": segment.endNs,
    ])
  }
}
