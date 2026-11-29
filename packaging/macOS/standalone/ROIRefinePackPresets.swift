import CoreFoundation
import Foundation

/// One combination a ROI Refine pack recommends, from the "presets" list of its roi-refine-pack.json. Only the step
/// count and the guidance are in it: the pack knows what it was distilled or trained for, not how big a window the
/// user wants or which clip lengths the Mac can hold.
struct ROIRefinePackPreset: Equatable {
  let name: String
  let steps: Int
  let cfg: Double
  let stg: Double
  let rescale: Double
}

enum ROIRefinePackPresets {
  /// The ranges of the CFG, STG and guidance-correction controls in the settings. A value outside them is not shown.
  static let cfgRange = 1.0...5.0
  static let stgRange = 0.0...3.0
  static let rescaleRange = 0.0...1.0
  static let maximumCount = 8
  static let maximumNameLength = 40

  /// The valid presets of a manifest, in its order. A row that is incomplete, out of range, asks for a step count the
  /// pack has no schedule for (`stepRange`) or repeats a name is left out; it never fails the whole list.
  static func parse(manifest: Data, stepRange: ClosedRange<Int>) -> [ROIRefinePackPreset] {
    guard let object = try? JSONSerialization.jsonObject(with: manifest) as? [String: Any],
      let rows = object["presets"] as? [Any]
    else { return [] }
    var presets: [ROIRefinePackPreset] = []
    for case let row as [String: Any] in rows {
      guard let rawName = row["name"] as? String,
        let steps = integer(row["steps"]), let cfg = number(row["cfg"]), let stg = number(row["stg"])
      else { continue }
      let rescale = row["rescale"] == nil ? 0 : number(row["rescale"])
      let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
      guard let rescale, !name.isEmpty, name.count <= maximumNameLength,
        stepRange.contains(steps), cfgRange.contains(cfg), stgRange.contains(stg), rescaleRange.contains(rescale),
        !presets.contains(where: { $0.name == name })
      else { continue }
      presets.append(ROIRefinePackPreset(name: name, steps: steps, cfg: cfg, stg: stg, rescale: rescale))
      if presets.count == maximumCount { break }
    }
    return presets
  }

  /// The presets of the pack folder at `packPath` (none when it has no manifest or no list).
  static func load(packPath: String, stepRange: ClosedRange<Int>) -> [ROIRefinePackPreset] {
    let trimmed = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty,
      let data = try? Data(
        contentsOf: URL(fileURLWithPath: trimmed, isDirectory: true).appendingPathComponent("roi-refine-pack.json"))
    else { return [] }
    return parse(manifest: data, stepRange: stepRange)
  }

  /// Whether the values are the preset's (the settings use plain doubles, so compare with a small tolerance).
  static func matches(
    _ preset: ROIRefinePackPreset, steps: Int, cfg: Double, stg: Double, rescale: Double
  ) -> Bool {
    preset.steps == steps && abs(preset.cfg - cfg) < 1e-6 && abs(preset.stg - stg) < 1e-6
      && abs(preset.rescale - rescale) < 1e-6
  }

  /// A JSON number that is not a boolean (JSONSerialization hands `true` over as an NSNumber too).
  private static func number(_ value: Any?) -> Double? {
    guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
    let double = number.doubleValue
    return double.isFinite ? double : nil
  }

  private static func integer(_ value: Any?) -> Int? {
    guard let double = number(value), double == double.rounded(), abs(double) < 1e6 else { return nil }
    return Int(double)
  }
}
