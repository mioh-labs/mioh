import CoreML
import Foundation
import VideoToolbox

enum ROIRefineMemoryPolicy {
  static func isEnabled(isROIRefine: Bool, environment: [String: String], preference: Bool? = nil) -> Bool {
    isROIRefine && (preference ?? (environment["MIOH_ROI_REFINE_MEMORY_FIRST"] != "0"))
  }

  static func workers(requested: Int, memoryFirst: Bool) -> Int {
    memoryFirst ? 1 : requested
  }

  static func childEnvironment(_ environment: [String: String], preference: Bool? = nil, cacheMiB: Int? = nil) -> [String: String] {
    let enabled = preference ?? (environment["MIOH_ROI_REFINE_MEMORY_FIRST"] != "0")
    if !enabled, preference == nil, cacheMiB == nil { return [:] }
    return ["LTX_ROI_MEMORY_FIRST": enabled ? "1" : "0",
            "LTX_ROI_MLX_CACHE_MIB": cacheMiB.map { String(max(0, min(8192, $0))) }
              ?? environment["LTX_ROI_MLX_CACHE_MIB"] ?? "256"]
  }
}

/// A ROI refine pack: LTX-2.3 (Sulphur 2) with the ROI IC-LoRA, its 48 DiT blocks as int8 Core AI assets and its
/// video VAE in MLX, served by the pack's own `bin/ltx-video roi-refine-server`.
enum ROIRefinePack {
  static func isRoot(_ url: URL) -> Bool {
    FileManager.default.fileExists(atPath: url.appendingPathComponent("roi-refine-pack.json").path)
  }

  static func validate(_ root: URL) throws {
    for relative in ["bin/ltx-video", "vae.safetensors", "blocks", "constants"] {
      guard FileManager.default.fileExists(atPath: root.appendingPathComponent(relative).path) else {
        throw NSError(domain: "ROIRefine", code: 1, userInfo: [
          NSLocalizedDescriptionKey: "ROI refine pack is missing \(relative): \(root.path)"
        ])
      }
    }
    // SwiftPM builds use a resource bundle; standalone MLX builds place the
    // Metal library beside the executable instead.
    let libraries = ["bin/mlx-swift_Cmlx.bundle", "bin/mlx.metallib"]
    guard libraries.contains(where: { FileManager.default.fileExists(atPath: root.appendingPathComponent($0).path) }) else {
      throw NSError(domain: "ROIRefine", code: 1, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine pack is missing MLX resources (\(libraries.joined(separator: " or "))): \(root.path)"
      ])
    }
  }
}

/// Redraws whole ROI scenes (the 256px BasicVSR++ crops) at 512 or 1024 px, in 33-frame windows, in a resident
/// child process. Scenes run one at a time: the child holds about 15 GB, and a second copy would not run faster
/// on the same GPU. Takes about 17 s per 33 frames in a 512 window, about 70 s in a 1024 window.
final class ROIRefineSceneEnhancer: @unchecked Sendable {
  /// Direct-demosaic packs were trained from the original mosaic crop rather than a BasicVSR++ restoration.
  /// The pack manifest selects this without changing the behaviour of existing ROI Refine packs.
  let usesOriginalInput: Bool
  /// Structure-only guide packs (inputMode "structure-guide", the v4 LoRA) restore from the original mosaic crop
  /// (the trainer's mask condition) and take BasicVSR++ only as a guide: the server low-passes it into the
  /// reference. The refined frames still composite over, and take their colour from, the BasicVSR++ crop.
  let usesStructureGuide: Bool
  /// The "guide" is the original mosaic crop itself (mioh's mosaic-only restoration model: no BasicVSR++ was run).
  let guideIsMosaic: Bool
  /// Side of the original crop a structure-guide pack restores from: it is sampled from the source frame at the
  /// largest canvas the server may draw, not taken from the 256px BasicVSR++ grid (the guide is low-passed to a
  /// 64-sample grid, so 256 loses nothing there, but the clean context would be drawn soft).
  var structureGuideInputSide: Int { max(512, maximumWindowSide) }
  /// Small crops return at 512; larger crops use the selected output ceiling (512, 768 or 1024).
  /// The internal canvas is chosen separately by the server from the available constants and crop size.
  func outputSide(cropSide: Int) -> Int { cropSide > 512 ? max(512, maximumWindowSide) : 512 }
  let strength: Float
  /// Apple temporal noise filter strength on the composited frames (0 = off), as for ROI Distill.
  let temporalFilter: Float
  /// Neighbouring refined frames blended in where BasicVSR++ matches (1 = off), as SwiftVR's なじませ範囲.
  let stabilizationRadius: Int
  /// Crop-view smoothing window in frames (0/1 = off), as SwiftVR's 枠のなめらかさ.
  let frameSmoothing: Int
  let framesPerSecond: Double
  /// ROI Distill layered on scenes whose largest crop side exceeds `distillMinimumCrop` source pixels.
  private let distill: DistilledROIEnhancer?
  let distillMinimumCrop: Int
  /// How much of Distill's detail the layer adds (1 = all of it, 0 = none).
  let distillStrength: Float
  /// Largest internal LTX canvas requested from the server (512 by default, 1024 only by explicit opt-in).
  let maximumWindowSide: Int
  /// Clean frames carried into the next LTX window (1 fast, 9 quality, 17 = three latent frames for steadier detail).
  let conditionFrames: Int
  /// Frames per LTX window (8n + 1, default 33, the ROI LoRAs' training length). Longer windows need the pack's
  /// constants-f<frames> directory and DiT groups that take twice as many tokens.
  let windowFrames: Int
  /// Step between overlapping window starts (0: chained windows), as LTX_ROI_WINDOW_HOP.
  let windowHop: Int
  /// Frames a scene takes over from the previous, overlapping clip (`refine(continuation:)`): the clips' overlap is
  /// at least this long, and a scene that carries on from the clip before starts from what that clip showed instead
  /// of drawing new detail at every clip boundary. 0 when MIOH_ROI_REFINE_CLIP_CONTINUATION=0 or no continuation.
  var clipContinuationFrames: Int {
    Self.clipContinuationFrames(conditionFrames: conditionFrames)
  }
  static func clipContinuationFrames(conditionFrames: Int) -> Int {
    ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_CLIP_CONTINUATION"] == "0" ? 0
      : conditionFrames <= 0 ? 0 : conditionFrames <= 1 ? 1 : conditionFrames <= 9 ? 9 : 17
  }
  /// The first output frame of a finished clip the next one can still take over: the next clip starts `overlap` frames
  /// before this one ended. Keeping only the last 17 (the longest continuation) lost every carry at an overlap above
  /// 17 (at overlap 33 no scene carried).
  static func clipCarryStart(clipFrames: Int, overlap: Int) -> Int {
    max(0, clipFrames - max(17, overlap))
  }
  /// CFG / STG / guidance rescale for the server (LTX_ROI_CFG_SCALE ...), as ltx-trainer validation samples with
  /// (3 / 1 / 0.7 there). Default off (1 / 0 / 0). CFG needs constants with context_negative, STG DiT groups with a
  /// self_attn_skip input; each adds one DiT pass per step.
  let guidance: (cfg: Float, stg: Float, rescale: Float)
  /// Denoising steps per window (1...8); the pack's constants hold every distilled sigma.
  let steps: Int
  /// Whether the refined frames take their coarse colour from the BasicVSR++ crop (matchSwiftVRColour).
  let colourMatch: Bool
  /// what NativePreviewPipeline's colour match does (MIOH_ROI_REFINE_COLOUR_MODE, default boundary), for the log
  static var colourMatchLabel: String {
    switch ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_COLOUR_MODE"] {
    case "global": return "global shift toward the mosaic"
    case "mosaic": return "per place (luma from the mosaic, chroma from BasicVSR++)"
    default: return "original unmasked surroundings (boundary ring)"
    }
  }
  /// Correlation of the initial diffusion noise between latent frames (0 = independent). Off for every pack:
  /// 0.85 on the structure-guide pack measured about two thirds of the fine detail of an uncorrelated LTX
  /// restoration without steadier frames.
  let temporalNoiseCorrelation: Float
  /// Start of the noise every scene is drawn from (the server's default is 42).
  let seed: UInt64
  let memoryFirst: Bool?
  let mlxCacheMiB: Int?
  let alignedVAE: Bool
  /// Off: the server sees every target token of the window (LTX_ROI_PRUNE_MARGIN=-1) instead of the pack's pruning.
  let pruneTokens: Bool
  let tensorOpsTile: String
  let preserveRestoration: Bool
  let maximumNoiseSigma: Float
  private let pack: URL
  private var process = Process()
  private var input: FileHandle
  private var lines: AsyncLineSequence<FileHandle.AsyncBytes>.AsyncIterator
  private var restarts = 0
  private let scratch: URL
  private let turn = ROIRefineTurn()
  private var sceneNumber = 0

  init(
    pack: URL, strength: Float, temporalFilter: Float = 0, stabilizationRadius: Int = 1, frameSmoothing: Int = 0,
    framesPerSecond: Double, guideIsMosaic: Bool = false, distillModel: URL? = nil, distillMinimumCrop: Int = 512, distillStrength: Float = 1,
    maximumWindowSide: Int = 512, conditionFrames: Int = 9, steps: Int = 2, colourMatch: Bool = true,
    outputCorrections: Bool? = nil, temporalNoiseCorrelation: Float = 0, seed: UInt64 = 42,
    memoryFirst: Bool? = nil, mlxCacheMiB: Int? = nil, alignedVAE: Bool = true, pruneTokens: Bool = true, tensorOpsTile: String = "auto",
    preserveRestoration: Bool = false, maximumNoiseSigma: Float = 0.5,
    windowFrames: Int = 33, windowHop: Int = 0, guidance: (cfg: Float, stg: Float, rescale: Float) = (1, 0, 0)
  ) async throws {
    try ROIRefinePack.validate(pack)
    let manifestURL = pack.appendingPathComponent("roi-refine-pack.json")
    let manifestData = try Data(contentsOf: manifestURL)
    let manifest = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any]
    if preserveRestoration, !(manifest?["refinementModes"] as? [String] ?? []).contains("preserve") {
      throw NSError(domain: "ROIRefine", code: 9, userInfo: [
        NSLocalizedDescriptionKey: "このパックは復元を保つ処理に未対応です。対応パックを選ぶか、生成方式を従来の描き直しに変更してください。"])
    }
    self.preserveRestoration = preserveRestoration
    self.maximumNoiseSigma = max(0.1, min(1, maximumNoiseSigma))
    usesOriginalInput = manifest?["inputMode"] as? String == "original-mosaic"
    usesStructureGuide = manifest?["inputMode"] as? String == "structure-guide"
    self.distillMinimumCrop = distillMinimumCrop
    self.distillStrength = max(0, min(1, distillStrength))
    self.maximumWindowSide = maximumWindowSide >= 1024
      ? 1024 : (maximumWindowSide >= 768 ? 768 : maximumWindowSide <= 256 ? 256 : maximumWindowSide <= 384 ? 384 : 512)
    self.conditionFrames = conditionFrames <= 0 ? 0 : conditionFrames <= 1 ? 1 : conditionFrames <= 9 ? 9 : 17
    self.windowFrames = min(max(9, (windowFrames - 1) / 8 * 8 + 1), 241)
    self.windowHop = windowHop / 8 * 8 > 0 && windowHop / 8 * 8 < self.windowFrames - 1 ? windowHop / 8 * 8 : 0
    self.guidance = guidance
    if self.windowFrames != 33 {
      let constants = pack.appendingPathComponent("constants-f\(self.windowFrames)")
      guard FileManager.default.fileExists(atPath: constants.path) else {
        throw NSError(domain: "ROIRefine", code: 8, userInfo: [
          NSLocalizedDescriptionKey: "ROI refine pack has no \(self.windowFrames)-frame constants: \(constants.path)"
        ])
      }
    }
    self.steps = min(max(steps, 1), 8)
    // Isolation baseline: preserve the generated pixels. These corrections
    // transfer spatial/temporal residuals from the restoration reference and
    // can put reference block patterns back into an otherwise clean output.
    // Explicit opt-in exists only to reproduce the previous A/B behaviour.
    let outputCorrections = outputCorrections ?? (ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_OUTPUT_CORRECTIONS"] == "1")
    // Mosaic-only restoration has no BasicVSR++ crop, so the colour comes from the model alone unless it is matched
    // to the mosaic's block means; that match stands on its own and does not need the other corrections.
    self.colourMatch = (outputCorrections || guideIsMosaic) && colourMatch
    self.temporalNoiseCorrelation = max(0, min(0.99, temporalNoiseCorrelation))
    self.seed = seed
    self.memoryFirst = memoryFirst
    self.mlxCacheMiB = mlxCacheMiB
    self.alignedVAE = alignedVAE
    self.pruneTokens = pruneTokens
    self.tensorOpsTile = ["auto", "32", "64"].contains(tensorOpsTile) ? tensorOpsTile : "auto"
    if let distillModel {
      let configuration = MLModelConfiguration()
      configuration.computeUnits = DistilledROIEnhancer.computeUnits
      distill = try DistilledROIEnhancer(model: MLModel(contentsOf: distillModel, configuration: configuration), scale: 2)
    } else {
      distill = nil
    }
    self.strength = max(0, min(1, strength))
    self.stabilizationRadius = outputCorrections ? max(1, min(8, stabilizationRadius)) : 1
    self.frameSmoothing = max(0, min(30, frameSmoothing))
    let requestedFilter: Float = outputCorrections ? max(0, min(1, temporalFilter)) : 0
    if requestedFilter > 0, !VTTemporalNoiseFilterConfiguration.isSupported {
      FileHandle.standardError.write(Data(
        "ROI Refine: Apple temporal noise filter unavailable on this Mac; kept off\n".utf8))
      self.temporalFilter = 0
    } else {
      self.temporalFilter = requestedFilter
    }
    if !outputCorrections {
      FileHandle.standardError.write(Data(
        "ROI Refine: output corrections bypassed (\(guideIsMosaic ? "" : "colour matching, ")neighbour residual correction, Apple temporal filter); LTX sampling/window overlap unchanged\n".utf8))
    }
    self.framesPerSecond = framesPerSecond
    self.guideIsMosaic = guideIsMosaic
    scratch = FileManager.default.temporaryDirectory
      .appendingPathComponent("mioh-roi-refine-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    self.pack = pack
    (process, input, lines) = try Self.launch(
      pack, maximumWindowSide: self.maximumWindowSide, conditionFrames: self.conditionFrames,
      windowFrames: self.windowFrames, windowHop: self.windowHop,
      guidance: self.guidance,
      temporalNoiseCorrelation: self.temporalNoiseCorrelation,
      memoryFirst: memoryFirst, mlxCacheMiB: mlxCacheMiB, alignedVAE: alignedVAE, pruneTokens: pruneTokens, tensorOpsTile: tensorOpsTile)
    guard let ready = try await lines.next(), ready.hasPrefix("ready") else {
      process.terminate()
      throw NSError(domain: "ROIRefine", code: 2, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine server did not start"
      ])
    }
    let ditLabel = (ProcessInfo.processInfo.environment["LTX_ROI_DIT_BACKEND"] ?? manifest?["ditBackend"] as? String) == "mxfp8"
      ? "MXFP8 DiT（全48層常駐）" : "Core AI DiT"
    FileHandle.standardError.write(Data(
      "ROI Refine: server ready (\(ready)); \(ditLabel) + MLX VAE, \(self.windowFrames)-frame windows\(self.windowHop > 0 ? " overlapping by hop \(self.windowHop) (latents averaged every step)" : ""), \(framesPerSecond) fps; input \(usesStructureGuide ? (guideIsMosaic ? "original mosaic ROI only (BasicVSR++ not run; the guide is the mosaic itself)" : "original mosaic ROI + BasicVSR++ structure guide") : usesOriginalInput ? "original mosaic ROI" : "BasicVSR++ ROI"), internal canvas up to \(self.maximumWindowSide) px, continuation \(self.windowHop > 0 ? 0 : self.conditionFrames) frame(s), \(self.steps) step(s), latent temporal noise correlation \(self.temporalNoiseCorrelation), Apple temporal noise filter \(self.temporalFilter), stabilization radius \(self.stabilizationRadius), frame smoothing \(self.frameSmoothing), clip continuation \(self.clipContinuationFrames) frame(s)\(self.windowHop > 0 ? " (clips up to one window long)" : ""), colour match \(self.colourMatch ? Self.colourMatchLabel : "off"), CFG \(self.guidance.cfg) STG \(self.guidance.stg) rescale \(self.guidance.rescale), ROI Distill layer \(distill == nil ? "off" : "on crops over \(distillMinimumCrop) px")\n".utf8))
  }

  /// TMPDIR / TEMP / TMP for the server: the per-user temporary directory on the boot volume. mioh points the
  /// runner's TMPDIR at its work folder, often on an external USB disk; the server's Core AI / Metal runtime backs
  /// ~16 GB of working buffers with files there, and once they do not fit in RAM every step waits on that disk with
  /// the GPU idle. Empty (inherit) when the directory cannot be resolved.
  private static func internalTemporaryEnvironment() -> [String: String] {
    var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
    guard confstr(_CS_DARWIN_USER_TEMP_DIR, &buffer, buffer.count) > 0 else { return [:] }
    let path = String(cString: buffer)
    guard !path.isEmpty, FileManager.default.isWritableFile(atPath: path) else { return [:] }
    return ["TMPDIR": path, "TEMP": path, "TMP": path]
  }

  private static func launch(
    _ pack: URL, maximumWindowSide: Int, conditionFrames: Int, windowFrames: Int, windowHop: Int,
    guidance: (cfg: Float, stg: Float, rescale: Float),
    temporalNoiseCorrelation: Float, memoryFirst: Bool?, mlxCacheMiB: Int?, alignedVAE: Bool, pruneTokens: Bool, tensorOpsTile: String
  ) throws
    -> (Process, FileHandle, AsyncLineSequence<FileHandle.AsyncBytes>.AsyncIterator)
  {
    let process = Process(), stdin = Pipe(), stdout = Pipe()
    process.executableURL = pack.appendingPathComponent("bin/ltx-video")
    process.arguments = ["roi-refine-server", "--pack", pack.path]
    let environment = ProcessInfo.processInfo.environment
    let memoryEnvironment = ROIRefineMemoryPolicy.childEnvironment(environment, preference: memoryFirst, cacheMiB: mlxCacheMiB)
    // The server picks its windows from 384 up by itself; 256 has to be asked for, and only a pack with its constants
    // can draw it (others keep drawing at 384).
    let constants = windowFrames == 33 ? "constants" : "constants-f\(windowFrames)"
    let draws256 = maximumWindowSide == 256 && FileManager.default.fileExists(
      atPath: pack.appendingPathComponent("\(constants)/size-256").path)
    // a pack turns its target-token pruning on in bin/ltx-video (LTX_ROI_PRUNE_MARGIN); a negative margin turns it off
    let pruning: [String: String] = pruneTokens ? [:] : ["LTX_ROI_PRUNE_MARGIN": "-1"]
    process.environment = environment.merging(draws256 ? ["LTX_ROI_WINDOW_SIDE": "256"] : [:], uniquingKeysWith: { _, new in new }).merging(pruning, uniquingKeysWith: { _, new in new }).merging([
      "LTX_ROI_CONDITION_FRAMES": String(conditionFrames),
      "LTX_ROI_WINDOW_FRAMES": String(windowFrames),
      "LTX_ROI_WINDOW_HOP": String(windowHop),
      "LTX_ROI_CFG_SCALE": String(guidance.cfg),
      "LTX_ROI_STG_SCALE": String(guidance.stg),
      "LTX_ROI_GUIDANCE_RESCALE": String(guidance.rescale),
      "LTX_ROI_TEMPORAL_NOISE_CORRELATION": String(temporalNoiseCorrelation),
      "LTX_ROI_VAE_PARITY": alignedVAE ? "1" : "0",
      "LTX_ROI_MXFP8_TILE": tensorOpsTile,
    ].merging(memoryEnvironment, uniquingKeysWith: { _, memory in memory })
      .merging(Self.internalTemporaryEnvironment(), uniquingKeysWith: { _, boot in boot }),
      uniquingKeysWith: { _, requested in requested })
    process.standardInput = stdin
    process.standardOutput = stdout
    process.standardError = ROIRefineServerLog.pipe()
    // a dead server must surface as a write error, not SIGPIPE killing the export
    guard MacChildProcessPipe.prepare(stdin.fileHandleForWriting) else {
      throw NSError(domain: "ROIRefine", code: 7, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine server pipe setup failed"
      ])
    }
    try process.run()
    ROIRefineChildMemory.register(process.processIdentifier)
    return (process, stdin.fileHandleForWriting, stdout.fileHandleForReading.bytes.lines.makeAsyncIterator())
  }

  /// Ends a server and waits for it to be gone, so a restart never holds two ~15 GB servers at once: closing
  /// stdin ends the request loop, SIGTERM follows after 5 s and SIGKILL after 10 s.
  private static func stop(_ process: Process, input: FileHandle) {
    try? input.close()
    let start = Date()
    var terminated = false
    while process.isRunning {
      let waited = Date().timeIntervalSince(start)
      if waited > 10 {
        kill(process.processIdentifier, SIGKILL)
      } else if waited > 5, !terminated {
        process.terminate()
        terminated = true
      }
      usleep(50_000)
    }
    ROIRefineChildMemory.unregister(process.processIdentifier)
  }

  /// A long export must not end because the server died: start a new one, and the current scene keeps
  /// BasicVSR++. Gives up (throws) after 5 restarts.
  private func restart(after reason: String) async throws {
    restarts += 1
    FileHandle.standardError.write(Data(
      "ROI Refine: server lost (\(reason)); restart \(restarts), this scene keeps BasicVSR++\n".utf8))
    guard restarts <= 5 else {
      throw NSError(domain: "ROIRefine", code: 6, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine server failed \(restarts) times"
      ])
    }
    Self.stop(process, input: input)
    (process, input, lines) = try Self.launch(
      pack, maximumWindowSide: maximumWindowSide, conditionFrames: conditionFrames, windowFrames: windowFrames,
      windowHop: windowHop, guidance: guidance,
      temporalNoiseCorrelation: self.temporalNoiseCorrelation,
      memoryFirst: memoryFirst, mlxCacheMiB: mlxCacheMiB, alignedVAE: alignedVAE, pruneTokens: pruneTokens, tensorOpsTile: tensorOpsTile)
    guard let ready = try await lines.next(), ready.hasPrefix("ready") else {
      throw NSError(domain: "ROIRefine", code: 2, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine server did not restart"
      ])
    }
  }

  /// `restored`: the scene's frames as planar RGB 256px FP16 in 0...1; `masks`: per frame 256x256 model masks.
  /// `aspect`: the true width / height the square crops show (crop width and height are scaled to 256
  /// separately); the server redraws them at that shape. Returns the scene's frames as planar RGB FP16 in 0...1
  /// at `outputSide(cropSide:)`, or nil when the server failed on it. `cropSide`: the scene's longest crop side in
  /// source pixels; it picks the server's window side. `structureGuide` (256px, like `restored` otherwise): the
  /// BasicVSR++ crops for a structure-guide pack, `restored` then being the original mosaic crops at
  /// `restoredSide` (`structureGuideInputSide`).
  func refine(
    restored: [Float16], restoredSide: Int = 256, structureGuide: [Float16]? = nil, masks: [[Float]],
    frameCount: Int, aspect: Double, cropSide: Int, noiseOffsetFrames: Int? = nil,
    continuation: [Float16]? = nil, continuationFrames: Int = 0
  ) async throws -> [Float16]? {
    let outputSide = outputSide(cropSide: cropSide)
    let plane = 256 * 256
    let restoredPlane = restoredSide * restoredSide
    guard frameCount > 0, restored.count >= frameCount * 3 * restoredPlane, masks.count == frameCount,
      masks.allSatisfy({ $0.count == plane }), structureGuide.map({ $0.count >= frameCount * 3 * plane }) ?? true,
      (structureGuide != nil) == usesStructureGuide
    else {
      throw NSError(domain: "ROIRefine", code: 3, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine scene input is incomplete"
      ])
    }
    await turn.acquire()
    defer { turn.release() }
    sceneNumber += 1
    let base = scratch.appendingPathComponent("scene-\(sceneNumber)")
    let restoredURL = base.appendingPathExtension("f16"), maskURL = base.appendingPathExtension("f32")
    let outputURL = base.appendingPathExtension("out.f16"), guideURL = base.appendingPathExtension("guide.f16")
    let requestURL = base.appendingPathExtension("request.json")
    let carryURL = base.appendingPathExtension("carry.f16")
    defer {
      // Debug: MIOH_ROI_REFINE_KEEP_DIR keeps each scene's server request, inputs and raw output there.
      if let keep = ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_KEEP_DIR"], !keep.isEmpty {
        let directory = URL(fileURLWithPath: keep, isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for url in [restoredURL, maskURL, outputURL, guideURL, requestURL, carryURL]
        where FileManager.default.fileExists(atPath: url.path) {
          try? FileManager.default.moveItem(
            at: url, to: directory.appendingPathComponent(url.lastPathComponent))
        }
      }
      for url in [restoredURL, maskURL, outputURL, guideURL, requestURL, carryURL] {
        try? FileManager.default.removeItem(at: url)
      }
    }
    try restored[0 ..< frameCount * 3 * restoredPlane].withUnsafeBytes { try Data($0).write(to: restoredURL) }
    try masks.flatMap { $0 }.withUnsafeBytes { try Data($0).write(to: maskURL) }
    var request: [String: Any] = [
      "restored": restoredURL.path, "masks": maskURL.path, "frames": frameCount,
      "fps": framesPerSecond, "output": outputURL.path, "aspect": aspect,
      "cropSide": cropSide, "outputSide": outputSide, "maximumWindowSide": maximumWindowSide,
      "steps": steps, "preserveRestoration": preserveRestoration, "maximumNoiseSigma": maximumNoiseSigma,
      "seed": seed,
    ]
    if let structureGuide {
      try structureGuide[0 ..< frameCount * 3 * plane].withUnsafeBytes { try Data($0).write(to: guideURL) }
      request["structureGuide"] = guideURL.path
    }
    // where the scene starts in the whole video: the generation noise follows the video's time, so two clips that
    // overlap in the video start from the same noise there
    if let noiseOffsetFrames { request["noiseOffset"] = max(0, noiseOffsetFrames) }
    // what the previous clip already showed at the scene's first frames, sampled like `restored`: the server keeps
    // them in the first window, so the scene carries on from them
    if let continuation, continuationFrames > 0, continuationFrames < frameCount,
      continuation.count == continuationFrames * 3 * restoredPlane
    {
      try continuation.withUnsafeBytes { try Data($0).write(to: carryURL) }
      request["continuation"] = carryURL.path
      request["continuationFrames"] = continuationFrames
    }
    var line = try JSONSerialization.data(withJSONObject: request)
    if ProcessInfo.processInfo.environment["MIOH_ROI_REFINE_KEEP_DIR"]?.isEmpty == false {
      try? line.write(to: requestURL)
    }
    line.append(0x0A)
    let reply: String
    do {
      try input.write(contentsOf: line)
      guard let next = try await lines.next() else {
        try await restart(after: "exited")
        return nil
      }
      reply = next
    } catch let error as NSError where error.domain != "ROIRefine" {
      try await restart(after: error.localizedDescription)
      return nil
    }
    guard reply.hasPrefix("ok") else {
      FileHandle.standardError.write(Data("ROI Refine: scene kept BasicVSR++ (\(reply))\n".utf8))
      return nil
    }
    let data = try Data(contentsOf: outputURL)
    let pixels: [Float16] = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
    let expected = frameCount * 3 * outputSide * outputSide
    guard pixels.count == expected else {
      throw NSError(domain: "ROIRefine", code: 5, userInfo: [
        NSLocalizedDescriptionKey: "ROI refine output has \(pixels.count) values, expected \(expected)"
      ])
    }
    FileHandle.standardError.write(Data("ROI Refine: \(frameCount)-frame scene \(reply)\n".utf8))
    return pixels
  }

  /// ROI Distill on top of refined 512px frames: each frame reduced to 256 (2x2 mean) is Distill's input; the
  /// frame gains `distillStrength` times Distill's output minus that reduction brought back up (bilinear), so the
  /// refined detail stays and Distill adds its own. Frames are planar RGB 512 in 0...1; `frameIndices` are the scene's batch indices.
  func layerDistill(_ frames: [[Float16]], frameIndices: [Int]) throws -> [[Float16]] {
    guard let distill, frames.allSatisfy({ $0.count == 3 * DistilledROIEnhancer.outputSide * DistilledROIEnhancer.outputSide })
    else { return frames }
    let side = DistilledROIEnhancer.outputSide, small = DistilledROIEnhancer.side, plane = side * side, smallPlane = small * small
    var reduced = [Float16](repeating: 0, count: frames.count * 3 * smallPlane)
    for (frame, pixels) in frames.enumerated() {
      for channel in 0..<3 {
        for y in 0..<small {
          for x in 0..<small {
            let top = channel * plane + 2 * y * side + 2 * x
            let mean = (Float(pixels[top]) + Float(pixels[top + 1]) + Float(pixels[top + side])
              + Float(pixels[top + side + 1])) / 4
            reduced[(frame * 3 + channel) * smallPlane + y * small + x] = Float16(mean)
          }
        }
      }
    }
    return try frames.indices.map { frame in
      // Distill sees only this frame (its five slots all hold it): with the neighbours, an edge that moves between
      // frames came out where the five frames average it, so the difference left a faint second outline (a film beside
      // the object) that slid as it moved.
      let own = Array(reduced[(frame * 3 * smallPlane)..<((frame + 1) * 3 * smallPlane)])
      let enhanced = try distill.enhance(restored: own, centre: 0, frameIndices: [frameIndices[frame]])
      var output = frames[frame]
      var detail = [Float](repeating: 0, count: 3 * plane)
      for channel in 0..<3 {
        for y in 0..<side {
          for x in 0..<side {
            let index = channel * plane + y * side + x
            // bilinear, pixel centres aligned (a nearest step would leave a 2 px grid in the difference)
            let sy = max(0, min(Float(small - 1), (Float(y) + 0.5) / 2 - 0.5))
            let sx = max(0, min(Float(small - 1), (Float(x) + 0.5) / 2 - 0.5))
            let y0 = Int(sy), x0 = Int(sx), y1 = min(small - 1, y0 + 1), x1 = min(small - 1, x0 + 1)
            let wy = sy - Float(y0), wx = sx - Float(x0)
            let row = (frame * 3 + channel) * smallPlane
            func at(_ yy: Int, _ xx: Int) -> Float { Float(reduced[row + yy * small + xx]) }
            let base = (at(y0, x0) * (1 - wx) + at(y0, x1) * wx) * (1 - wy) + (at(y1, x0) * (1 - wx) + at(y1, x1) * wx) * wy
            detail[index] = Float(enhanced[index]) - base
          }
        }
      }
      // Only Distill's detail is added: v1 and v2 also shift colour (a few levels towards blue-green) and add a slow
      // colour wash that changes from frame to frame, which made the whole restored area undulate. Their slow part
      // (the difference blurred over ~`distillDetailRadius` px) is taken out before the detail goes on.
      let slow = Self.boxBlurred(detail, side: side, radius: Self.distillDetailRadius, passes: 2)
      for index in 0..<(3 * plane) {
        output[index] = Float16(min(1, max(0, Float(output[index]) + distillStrength * (detail[index] - slow[index]))))
      }
      return output
    }
  }

  /// Radius (512-canvas px) of the box blur whose result is removed from ROI Distill's difference: what changes slower
  /// than this is colour, not detail.
  /// 2: at 6 the blotches (and the film beside moving edges) of a large ROI, refined at 512 and shown magnified, stayed.
  static let distillDetailRadius = 2

  /// Separable box blur of planar 3-channel `side` x `side` values, repeated `passes` times (close to a Gaussian);
  /// edges repeat the border value.
  static func boxBlurred(_ values: [Float], side: Int, radius: Int, passes: Int) -> [Float] {
    var current = values
    var scratch = [Float](repeating: 0, count: values.count)
    let plane = side * side, width = Float(2 * radius + 1)
    for _ in 0..<passes {
      for channel in 0..<3 {
        let offset = channel * plane
        for y in 0..<side {   // rows
          let row = offset + y * side
          var sum: Float = 0
          for k in -radius...radius { sum += current[row + min(max(k, 0), side - 1)] }
          for x in 0..<side {
            scratch[row + x] = sum / width
            sum += current[row + min(x + radius + 1, side - 1)] - current[row + max(x - radius, 0)]
          }
        }
        for x in 0..<side {   // columns
          var sum: Float = 0
          for k in -radius...radius { sum += scratch[offset + min(max(k, 0), side - 1) * side + x] }
          for y in 0..<side {
            current[offset + y * side + x] = sum / width
            sum += scratch[offset + min(y + radius + 1, side - 1) * side + x] - scratch[offset + max(y - radius, 0) * side + x]
          }
        }
      }
    }
    return current
  }

  func close() {
    Self.stop(process, input: input)
    try? FileManager.default.removeItem(at: scratch)
  }
}

/// The ROI Refine server is a separate process holding 10-19 GB (DiT weights, VAE, MLX arrays and GPU memory),
/// which the export's own memory figures do not see. Its pids are kept here so the diagnostics can add its
/// physical footprint.
enum ROIRefineChildMemory {
  private static let lock = NSLock()
  nonisolated(unsafe) private static var pids = Set<Int32>()

  static func register(_ pid: Int32) { lock.withLock { _ = pids.insert(pid) } }
  static func unregister(_ pid: Int32) { lock.withLock { _ = pids.remove(pid) } }

  /// Summed phys_footprint of the registered children in MiB, nil when there are none.
  static func footprintMiB() -> Double? {
    let current = lock.withLock { pids }
    guard !current.isEmpty else { return nil }
    var total: UInt64 = 0
    for pid in current {
      var info = rusage_info_v4()
      let status = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
          proc_pid_rusage(pid, RUSAGE_INFO_V4, $0)
        }
      }
      if status == 0 { total += info.ri_phys_footprint }
    }
    return Double(total) / 1_048_576
  }
}

/// Export lanes take turns on the one server.
private final class ROIRefineTurn: @unchecked Sendable {
  private let lock = NSLock()
  private var busy = false
  private var waiters: [CheckedContinuation<Void, Never>] = []

  func acquire() async {
    await withCheckedContinuation { (waiting: CheckedContinuation<Void, Never>) in
      let resumeNow = lock.withLock { () -> Bool in
        if busy { waiters.append(waiting); return false }
        busy = true
        return true
      }
      if resumeNow { waiting.resume() }
    }
  }

  func release() {
    let next = lock.withLock { () -> CheckedContinuation<Void, Never>? in
      if waiters.isEmpty { busy = false; return nil }
      return waiters.removeFirst()
    }
    next?.resume()
  }
}

/// The server's stderr, forwarded line by line without Core AI's "Failed to import MPS module" notice, which it
/// prints once per DiT group load (12 times per window size) and which says nothing about the export.
private enum ROIRefineServerLog {
  static func pipe() -> Pipe {
    let pipe = Pipe()
    let lock = NSLock()
    var pending = Data()
    pipe.fileHandleForReading.readabilityHandler = { handle in
      let chunk = handle.availableData
      let lines: [Data] = lock.withLock {
        if chunk.isEmpty {   // end of stream: flush what is left
          defer { pending.removeAll() }
          return pending.isEmpty ? [] : [pending]
        }
        pending.append(chunk)
        var complete: [Data] = []
        while let newline = pending.firstIndex(of: 0x0A) {
          complete.append(pending[pending.startIndex...newline])
          pending.removeSubrange(pending.startIndex...newline)
        }
        return complete
      }
      if chunk.isEmpty { handle.readabilityHandler = nil }
      for line in lines where String(decoding: line, as: UTF8.self).range(of: "Failed to import MPS module") == nil {
        FileHandle.standardError.write(line)
      }
    }
    return pipe
  }
}
