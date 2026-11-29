import Foundation

private func check(_ condition: @autoclosure () -> Bool, _ message: String) {
  if !condition() {
    FileHandle.standardError.write(Data("FAIL: \(message)\n".utf8))
    exit(1)
  }
}

private func parse(_ json: String, range: ClosedRange<Int> = 3...8) -> [ROIRefinePackPreset] {
  ROIRefinePackPresets.parse(manifest: Data(json.utf8), stepRange: range)
}

@main
struct ROIRefinePackPresetsHarness {
  static func main() throws {
    // Two valid presets keep their order; rescale may be left out (0).
    let good = parse(
      """
      {"presets": [
        {"name": "蒸留 8 ステップ", "steps": 8, "cfg": 1, "stg": 0, "rescale": 0},
        {"name": " 蒸留 4 ステップ ", "steps": 4, "cfg": 1.0, "stg": 0}
      ]}
      """)
    check(good.map(\.name) == ["蒸留 8 ステップ", "蒸留 4 ステップ"], "names and order: \(good.map(\.name))")
    check(good[0] == ROIRefinePackPreset(name: "蒸留 8 ステップ", steps: 8, cfg: 1, stg: 0, rescale: 0), "values")
    check(good[1].steps == 4 && good[1].rescale == 0, "missing rescale is 0")

    // No list, a wrong type, or no manifest at all: nothing, never a crash.
    check(parse("{}").isEmpty, "no presets key")
    check(parse("{\"presets\": 3}").isEmpty, "presets is not a list")
    check(parse("not json").isEmpty, "not json")
    check(ROIRefinePackPresets.load(packPath: "", stepRange: 1...8).isEmpty, "empty path")
    check(ROIRefinePackPresets.load(packPath: "/nonexistent-pack", stepRange: 1...8).isEmpty, "missing pack")

    // A bad row is skipped, the good ones around it stay.
    let mixed = parse(
      """
      {"presets": [
        {"name": "ok", "steps": 4, "cfg": 1, "stg": 0},
        {"name": "steps below the pack's range", "steps": 2, "cfg": 1, "stg": 0},
        {"name": "steps above the pack's range", "steps": 9, "cfg": 1, "stg": 0},
        {"name": "fraction of a step", "steps": 4.5, "cfg": 1, "stg": 0},
        {"name": "cfg out of range", "steps": 4, "cfg": 9, "stg": 0},
        {"name": "stg out of range", "steps": 4, "cfg": 1, "stg": -1},
        {"name": "rescale out of range", "steps": 4, "cfg": 1, "stg": 0, "rescale": 1.5},
        {"name": "bool as number", "steps": true, "cfg": 1, "stg": 0},
        {"name": "string as number", "steps": "4", "cfg": 1, "stg": 0},
        {"name": "", "steps": 4, "cfg": 1, "stg": 0},
        {"steps": 4, "cfg": 1, "stg": 0},
        {"name": "ok", "steps": 8, "cfg": 1, "stg": 0},
        "not an object",
        {"name": "second ok", "steps": 8, "cfg": 3, "stg": 0.5, "rescale": 0.7}
      ]}
      """)
    check(mixed.map(\.name) == ["ok", "second ok"], "only valid rows stay, a repeated name is dropped: \(mixed.map(\.name))")
    check(mixed[0].steps == 4, "the first of two equal names wins")
    check(mixed[1].cfg == 3 && mixed[1].stg == 0.5 && mixed[1].rescale == 0.7, "guidance values")

    // A name that is too long is left out; the list is capped.
    let longName = String(repeating: "あ", count: ROIRefinePackPresets.maximumNameLength + 1)
    check(parse("{\"presets\": [{\"name\": \"\(longName)\", \"steps\": 4, \"cfg\": 1, \"stg\": 0}]}").isEmpty, "long name")
    let many = (0..<20).map { "{\"name\": \"p\($0)\", \"steps\": 4, \"cfg\": 1, \"stg\": 0}" }.joined(separator: ",")
    check(parse("{\"presets\": [\(many)]}").count == ROIRefinePackPresets.maximumCount, "capped list")

    // A pack with a narrower step range drops what it has no schedule for.
    check(parse("{\"presets\": [{\"name\": \"s\", \"steps\": 4, \"cfg\": 1, \"stg\": 0}]}", range: 5...8).isEmpty, "narrow range")

    // Matching compares with a tolerance, so 0.7 saved as a double still matches.
    let preset = ROIRefinePackPreset(name: "p", steps: 8, cfg: 3, stg: 0.5, rescale: 0.7)
    check(ROIRefinePackPresets.matches(preset, steps: 8, cfg: 3, stg: 0.5, rescale: 0.7000000001), "tolerance")
    check(!ROIRefinePackPresets.matches(preset, steps: 4, cfg: 3, stg: 0.5, rescale: 0.7), "steps differ")
    check(!ROIRefinePackPresets.matches(preset, steps: 8, cfg: 1, stg: 0.5, rescale: 0.7), "cfg differs")
    check(!ROIRefinePackPresets.matches(preset, steps: 8, cfg: 3, stg: 0, rescale: 0.7), "stg differs")
    check(!ROIRefinePackPresets.matches(preset, steps: 8, cfg: 3, stg: 0.5, rescale: 0), "rescale differs")

    print("ROIRefinePackPresets OK")
  }
}
