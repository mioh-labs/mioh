import Foundation

/// Matches the refined ROI to the original footage around the mosaic with a smooth RGB correction field.
///
/// The refined frame is pasted well beyond the detection mask (composite margin plus feather), so a correction has to
/// cover all of it: limiting one offset to the inside of the mask drew a step along the mask edge, and one offset per
/// ROI could not follow a difference that changes around the seam. The field is measured only on original pixels in a
/// band clear of the mask (the mask sits up to a block inside the mosaic), spread over the whole crop, and averaged
/// over neighbouring frames so that the correction itself does not flicker. No BasicVSR++ restoration is used.
enum ROIRefineSurroundingsColour {
  /// Cells per side of the correction field; the field only carries coarse colour, never detail.
  private static let grid = 64
  private static let blurRadius = 3
  private static let wideBlurs = 4
  /// Reference band, as fractions of the side: starts past the outer mosaic blocks, like the composite margin.
  private static let bandStart: Float = 0.065
  private static let bandEnd: Float = 0.2
  /// A larger difference is an outline that moved, not a colour shift.
  private static let outlierLimit: Float = 0.15
  private static let maximumCorrection: Float = 0.125
  private static let minimumSamples = 32

  static func match(_ pixels: [Float16], original: [Float16], mask: [Float], maskSide: Int, side: Int) -> [Float16] {
    matchScene([pixels], original: { _ in original }, masks: [mask], maskSide: maskSide, side: side)[0]
  }

  /// `original(i)` is asked for once per frame and not kept, so a long scene holds only the small fields.
  static func matchScene(
    _ frames: [[Float16]], original: (Int) -> [Float16], masks: [[Float]], maskSide: Int, side: Int,
    temporalRadius: Int = 8
  ) -> [[Float16]] {
    guard frames.count == masks.count else { return frames }
    let fields = frames.indices.map {
      field(frames[$0], original: original($0), mask: masks[$0], maskSide: maskSide, side: side)
    }
    return frames.indices.map { index in
      let neighbours = max(0, index - temporalRadius)...min(frames.count - 1, index + temporalRadius)
      let valid = neighbours.compactMap { fields[$0] }
      guard fields[index] != nil, !valid.isEmpty else { return frames[index] }
      var mean = [Float](repeating: 0, count: 3 * grid * grid)
      for field in valid {
        for i in mean.indices { mean[i] += field[i] }
      }
      let scale = 1 / Float(valid.count)
      for i in mean.indices { mean[i] *= scale }
      return apply(mean, to: frames[index], side: side)
    }
  }

  /// Distance from the mask in mask pixels (two-pass chamfer), capped at `limit`.
  private static func distances(_ inside: [Bool], side: Int, limit: Float) -> [Float] {
    var distance = inside.map { $0 ? Float(0) : limit }
    let diagonal: Float = 1.414
    for y in 0..<side {
      for x in 0..<side {
        let i = y * side + x
        var nearest = distance[i]
        if x > 0 { nearest = min(nearest, distance[i - 1] + 1) }
        if y > 0 {
          nearest = min(nearest, distance[i - side] + 1)
          if x > 0 { nearest = min(nearest, distance[i - side - 1] + diagonal) }
          if x + 1 < side { nearest = min(nearest, distance[i - side + 1] + diagonal) }
        }
        distance[i] = nearest
      }
    }
    for y in stride(from: side - 1, through: 0, by: -1) {
      for x in stride(from: side - 1, through: 0, by: -1) {
        let i = y * side + x
        var nearest = distance[i]
        if x + 1 < side { nearest = min(nearest, distance[i + 1] + 1) }
        if y + 1 < side {
          nearest = min(nearest, distance[i + side] + 1)
          if x + 1 < side { nearest = min(nearest, distance[i + side + 1] + diagonal) }
          if x > 0 { nearest = min(nearest, distance[i + side - 1] + diagonal) }
        }
        distance[i] = nearest
      }
    }
    return distance
  }

  private static func field(
    _ pixels: [Float16], original: [Float16], mask: [Float], maskSide: Int, side: Int
  ) -> [Float]? {
    let plane = side * side
    guard side > 0, maskSide > 0, pixels.count == 3 * plane, original.count == pixels.count,
      mask.count == maskSide * maskSide
    else { return nil }
    let inside = mask.map { $0 > 0.5 }
    guard inside.contains(true), inside.contains(false) else { return nil }
    let start = bandStart * Float(maskSide), end = bandEnd * Float(maskSide)
    let distance = distances(inside, side: maskSide, limit: end + 2)

    var sums = [Float](repeating: 0, count: 3 * grid * grid)
    var weights = [Float](repeating: 0, count: 3 * grid * grid)
    var samples = [[Float]](repeating: [], count: 3)
    for y in 0..<side {
      let maskY = y * maskSide / side, cellY = y * grid / side
      for x in 0..<side {
        let d = distance[maskY * maskSide + x * maskSide / side]
        guard d >= start, d <= end else { continue }
        let cell = cellY * grid + x * grid / side, i = y * side + x
        for c in 0..<3 {
          let difference = Float(original[c * plane + i]) - Float(pixels[c * plane + i])
          guard difference.isFinite, abs(difference) <= outlierLimit else { continue }
          sums[c * grid * grid + cell] += difference
          weights[c * grid * grid + cell] += 1
          samples[c].append(difference)
        }
      }
    }
    guard samples.allSatisfy({ $0.count >= minimumSamples }) else { return nil }

    var result = [Float](repeating: 0, count: 3 * grid * grid)
    for c in 0..<3 {
      let sorted = samples[c].sorted()
      let global = sorted[sorted.count / 2]
      let offset = c * grid * grid
      let sum = blurred(Array(sums[offset..<(offset + grid * grid)]))
      let weight = blurred(Array(weights[offset..<(offset + grid * grid)]))
      var wideSum = sum, wideWeight = weight
      for _ in 0..<wideBlurs {
        wideSum = blurred(wideSum)
        wideWeight = blurred(wideWeight)
      }
      // cells far from any reference take a much wider average of the band, so the local field thins out into a
      // gentle slope instead of jumping to one value; the band's median only fills what even that does not reach
      let enough = max(1, Float(plane) / Float(grid * grid) * 0.25)
      for i in 0..<(grid * grid) {
        let wideCoverage = min(1, wideWeight[i] / (enough * 0.02))
        let wide = wideWeight[i] > 0 ? wideSum[i] / wideWeight[i] * wideCoverage + global * (1 - wideCoverage) : global
        let local = weight[i] > 0 ? sum[i] / weight[i] : wide
        let coverage = min(1, weight[i] / enough)
        result[offset + i] = max(
          -maximumCorrection, min(maximumCorrection, local * coverage + wide * (1 - coverage)))
      }
    }
    return result
  }

  /// Three box passes per axis, close to a Gaussian; a cell outside the grid counts as empty.
  private static func blurred(_ input: [Float]) -> [Float] {
    var current = input
    var next = [Float](repeating: 0, count: input.count)
    let scale = 1 / Float(2 * blurRadius + 1)
    for _ in 0..<3 {
      for y in 0..<grid {
        for x in 0..<grid {
          var total: Float = 0
          for k in max(0, x - blurRadius)...min(grid - 1, x + blurRadius) { total += current[y * grid + k] }
          next[y * grid + x] = total * scale
        }
      }
      swap(&current, &next)
      for x in 0..<grid {
        for y in 0..<grid {
          var total: Float = 0
          for k in max(0, y - blurRadius)...min(grid - 1, y + blurRadius) { total += current[k * grid + x] }
          next[y * grid + x] = total * scale
        }
      }
      swap(&current, &next)
    }
    return current
  }

  private static func apply(_ field: [Float], to pixels: [Float16], side: Int) -> [Float16] {
    let plane = side * side
    var result = pixels
    let cells = Float(grid) / Float(side)
    for c in 0..<3 {
      let offset = c * grid * grid
      for y in 0..<side {
        let gridY = max(0, min(Float(grid - 1), (Float(y) + 0.5) * cells - 0.5))
        let y0 = Int(gridY), y1 = min(grid - 1, y0 + 1), fy = gridY - Float(y0)
        for x in 0..<side {
          let gridX = max(0, min(Float(grid - 1), (Float(x) + 0.5) * cells - 0.5))
          let x0 = Int(gridX), x1 = min(grid - 1, x0 + 1), fx = gridX - Float(x0)
          let top = field[offset + y0 * grid + x0] * (1 - fx) + field[offset + y0 * grid + x1] * fx
          let bottom = field[offset + y1 * grid + x0] * (1 - fx) + field[offset + y1 * grid + x1] * fx
          let i = c * plane + y * side + x
          result[i] = Float16(max(0, min(1, Float(pixels[i]) + top * (1 - fy) + bottom * fy)))
        }
      }
    }
    return result
  }
}
