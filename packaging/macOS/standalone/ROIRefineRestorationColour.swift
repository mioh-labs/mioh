import Foundation

/// Takes the coarse colour of a refined frame, frame by frame, inside the ROI too: chroma closely from the BasicVSR++
/// crop, luma from the original mosaic past its block size. Detail lives in luma, and below the block size the mosaic
/// holds no information, so detail stays; a narrow luma blur against BasicVSR++ cost a small ROI 8-19% of its detail.
/// Without a known block size luma takes a wide shift from BasicVSR++. Works at any output side, not only multiples of
/// the grid.
enum ROIRefineRestorationColour {
  /// Blur radii in restoration grid cells.
  static let chromaRadius = 4
  static let lumaRadius = 32

  /// `restored` holds planar RGB frames of `grid` px, of which frame `center` is used; `pixels` is planar RGB of `side`.
  /// With a `lumaReference` (one planar RGB frame of `grid` px), luma follows it at `lumaReferenceRadius` instead.
  /// `chromaBlurRadius` is the radius chroma follows `restored` at: a restoration is smooth enough for the default,
  /// but a blocky mosaic taken as `restored` needs a radius past its block size, or its blocks come back.
  static func match(
    _ pixels: [Float16], restored: [Float16], center: Int, grid: Int, side: Int,
    lumaReference: [Float16]? = nil, lumaReferenceRadius: Int = lumaRadius, chromaBlurRadius: Int = chromaRadius
  ) -> [Float16] {
    guard let shift = shift(
      pixels, restored: restored, center: center, grid: grid, side: side, lumaReference: lumaReference,
      lumaReferenceRadius: lumaReferenceRadius, chromaBlurRadius: chromaBlurRadius)
    else { return pixels }
    return apply(shift, to: pixels, grid: grid, side: side)
  }

  /// The per-cell colour shift `match` subtracts (3 planes of `grid` x `grid`), nil when the sizes do not fit.
  static func shift(
    _ pixels: [Float16], restored: [Float16], center: Int, grid: Int, side: Int,
    lumaReference: [Float16]? = nil, lumaReferenceRadius: Int = lumaRadius, chromaBlurRadius: Int = chromaRadius
  ) -> [[Float]]? {
    let plane = side * side, gridPlane = grid * grid, base = center * 3 * gridPlane
    guard side > 0, grid > 0, pixels.count == 3 * plane, restored.count >= base + 3 * gridPlane else { return nil }
    var differences = [[Float]](repeating: [Float](repeating: 0, count: gridPlane), count: 3)
    for channel in 0..<3 {
      var sums = [Float](repeating: 0, count: gridPlane)
      var counts = [Float](repeating: 0, count: gridPlane)
      for y in 0..<side {
        let row = (y * grid / side) * grid
        for x in 0..<side {
          let cell = row + x * grid / side
          sums[cell] += Float(pixels[channel * plane + y * side + x])
          counts[cell] += 1
        }
      }
      for cell in 0..<gridPlane where counts[cell] > 0 {
        differences[channel][cell] = sums[cell] / counts[cell] - Float(restored[base + channel * gridPlane + cell])
      }
    }
    let fine = differences.map { blurred($0, grid: grid, radius: chromaBlurRadius) }
    var wide = differences.map { blurred($0, grid: grid, radius: lumaRadius) }
    if let lumaReference, lumaReference.count == 3 * gridPlane {
      var toReference = differences
      for channel in 0..<3 {
        for cell in 0..<gridPlane {
          toReference[channel][cell] += Float(restored[base + channel * gridPlane + cell])
            - Float(lumaReference[channel * gridPlane + cell])
        }
      }
      wide = toReference.map { blurred($0, grid: grid, radius: lumaReferenceRadius) }
    }
    var shift = fine
    for channel in 0..<3 {
      for cell in 0..<gridPlane {
        shift[channel][cell] += luma(wide, cell) - luma(fine, cell)
      }
    }
    return shift
  }

  /// One colour offset for the whole mosaic: the refined frame's mean minus the mosaic's mean over the mask (a mosaic
  /// keeps each block's mean, so over many blocks the two means must agree), applied on the mask and faded out over
  /// `fade` cells past it. Averaged over a whole mask it does not jump with the blocks (the per-block match swayed),
  /// and one value cannot tint parts of the mask differently (the ring match left squares of another colour).
  static func globalShift(
    _ pixels: [Float16], mosaic: [Float16], center: Int, mask: [Float], grid: Int, side: Int, fade: Int
  ) -> [[Float]]? {
    let plane = side * side, gridPlane = grid * grid, base = center * 3 * gridPlane
    guard side > 0, grid > 0, pixels.count == 3 * plane, mosaic.count >= base + 3 * gridPlane, mask.count == gridPlane
    else { return nil }
    var inside = [Bool](repeating: false, count: gridPlane)
    var cells = 0
    for cell in 0..<gridPlane where mask[cell] > 0.5 { inside[cell] = true; cells += 1 }
    guard cells >= 16 else { return nil }
    var offset = [Float](repeating: 0, count: 3)
    for channel in 0..<3 {
      var sum: Double = 0, count: Double = 0
      for y in 0..<side {
        let row = (y * grid / side) * grid
        for x in 0..<side where inside[row + x * grid / side] {
          sum += Double(pixels[channel * plane + y * side + x])
          count += 1
        }
      }
      var reference: Double = 0
      for cell in 0..<gridPlane where inside[cell] { reference += Double(mosaic[base + channel * gridPlane + cell]) }
      offset[channel] = Float(sum / max(count, 1) - reference / Double(cells))
    }
    return offset.map { value in maskReach(mask, grid: grid, fade: fade).map { $0 * value } }
  }

  /// 1 on the mask, falling to 0 over `fade` cells past it.
  static func maskReach(_ mask: [Float], grid: Int, fade: Int) -> [Float] {
    blurred(ROIRefineMosaicBlock.grown(mask, width: grid, height: grid, radius: max(1, fade / 2)),
            grid: grid, radius: max(1, fade / 2)).map { min(1, max(0, $0)) }
  }

  /// The colour shift taken only from the real picture just outside the mosaic: `original` (planar RGB of `grid`, the
  /// source frame) is uncensored where `mask` (grid x grid, 1 on the mosaic) is 0, so the refined frame's difference
  /// from it on a ring `ring` cells wide around the mask is its true colour error at the paste's edge. That error is
  /// spread over the mask by normalised box blurs (radius `radius`, then a quarter of the grid where the ring is far).
  /// Unlike the mosaic's block means, which jump from frame to frame under its fixed grid and made the restored area
  /// sway, the ring holds real pixels and still removes the step at the edge.
  /// `valid` is the part of the grid that shows the crop (the rest is padding). Nil with no ring at all.
  static func boundaryShift(
    _ pixels: [Float16], original: [Float16], mask: [Float], valid: (left: Int, top: Int, width: Int, height: Int),
    grid: Int, side: Int, ring: Int, radius: Int, gap: Int = 0
  ) -> [[Float]]? {
    let plane = side * side, gridPlane = grid * grid
    guard side > 0, grid > 0, pixels.count == 3 * plane, original.count >= 3 * gridPlane, mask.count == gridPlane
    else { return nil }
    let near = ROIRefineMosaicBlock.grown(mask, width: grid, height: grid, radius: max(1, gap + ring))
    // a detection may stop short of the mosaic: `gap` cells next to the mask are skipped, so the ring is real picture
    let skipped = gap > 0 ? ROIRefineMosaicBlock.grown(mask, width: grid, height: grid, radius: gap) : mask
    var weight = [Float](repeating: 0, count: gridPlane)
    for y in max(0, valid.top) ..< min(grid, valid.top + valid.height) {
      for x in max(0, valid.left) ..< min(grid, valid.left + valid.width) {
        let cell = y * grid + x
        if skipped[cell] <= 0.5, near[cell] > 0.5 { weight[cell] = 1 }
      }
    }
    guard weight.contains(where: { $0 > 0 }) else { return nil }
    var differences = [[Float]](repeating: [Float](repeating: 0, count: gridPlane), count: 3)
    for channel in 0..<3 {
      var sums = [Float](repeating: 0, count: gridPlane)
      var counts = [Float](repeating: 0, count: gridPlane)
      for y in 0..<side {
        let row = (y * grid / side) * grid
        for x in 0..<side {
          let cell = row + x * grid / side
          sums[cell] += Float(pixels[channel * plane + y * side + x])
          counts[cell] += 1
        }
      }
      for cell in 0..<gridPlane where counts[cell] > 0 && weight[cell] > 0 {
        differences[channel][cell] = sums[cell] / counts[cell] - Float(original[channel * gridPlane + cell])
      }
    }
    let wide = max(radius + 1, grid / 4)
    let nearWeight = blurred(weight, grid: grid, radius: radius)
    let farWeight = blurred(weight, grid: grid, radius: wide)
    // The shift belongs to the mosaic only: 1 on it (and the skipped gap), falling to 0 across the ring. Spread over
    // the whole canvas it tinted the rest of the pasted square.
    let core = ROIRefineMosaicBlock.grown(mask, width: grid, height: grid, radius: gap + max(1, ring) / 2)
    let reach = blurred(core, grid: grid, radius: max(1, ring / 2)).map { min(1, max(0, $0)) }
    return differences.map { difference in
      let nearSum = blurred(difference, grid: grid, radius: radius)
      let farSum = blurred(difference, grid: grid, radius: wide)
      // the near average where the ring is close, blending into the wide one deeper inside the mask
      return (0..<gridPlane).map { cell in
        reach[cell] * (nearSum[cell] + 0.05 * farSum[cell]) / max(1e-6, nearWeight[cell] + 0.05 * farWeight[cell])
      }
    }
  }

  /// Each frame's shift averaged with those of the `radius` frames on each side. A mosaic's block means jump from
  /// frame to frame as the picture moves under its fixed grid; matched frame by frame, those jumps came back as a
  /// coarse flicker of the restored area. The shift is a smooth colour bias, so its
  /// average over a second or so keeps the colour and loses the jumps.
  static func temporallyAveraged(_ shifts: [[[Float]]?], radius: Int) -> [[[Float]]?] {
    guard radius > 0, shifts.count > 1, let first = shifts.compactMap({ $0 }).first else { return shifts }
    let shape = first.map(\.count)
    let usable = shifts.map { field in field.flatMap { $0.map(\.count) == shape ? $0 : nil } }
    // a running sum over the window: each frame enters once and leaves once
    var total = shape.map { [Float](repeating: 0, count: $0) }
    var count: Float = 0
    func add(_ index: Int, _ sign: Float) {
      guard shifts.indices.contains(index), let field = usable[index] else { return }
      for channel in field.indices {
        field[channel].withUnsafeBufferPointer { source in
          total[channel].withUnsafeMutableBufferPointer { sum in
            for cell in 0..<sum.count { sum[cell] += sign * source[cell] }
          }
        }
      }
      count += sign
    }
    for index in 0..<min(radius, shifts.count) { add(index, 1) }
    return shifts.indices.map { index in
      add(index + radius, 1)
      add(index - radius - 1, -1)
      guard shifts[index] != nil, usable[index] != nil, count > 0 else { return shifts[index] }
      return total.map { $0.map { $0 / count } }
    }
  }

  /// `pixels` minus `shift`, bilinearly upsampled from the `grid` cells to `side`.
  static func apply(_ shift: [[Float]], to pixels: [Float16], grid: Int, side: Int) -> [Float16] {
    let plane = side * side, gridPlane = grid * grid
    guard shift.count == 3, shift.allSatisfy({ $0.count == gridPlane }), pixels.count == 3 * plane else { return pixels }
    var output = pixels
    let cells = Float(grid) / Float(side)
    for channel in 0..<3 {
      let shift = shift[channel]
      for y in 0..<side {
        let gy = max(0, min(Float(grid - 1), (Float(y) + 0.5) * cells - 0.5))
        let y0 = Int(gy), y1 = min(grid - 1, y0 + 1), fy = gy - Float(y0)
        for x in 0..<side {
          let gx = max(0, min(Float(grid - 1), (Float(x) + 0.5) * cells - 0.5))
          let x0 = Int(gx), x1 = min(grid - 1, x0 + 1), fx = gx - Float(x0)
          let top = shift[y0 * grid + x0] * (1 - fx) + shift[y0 * grid + x1] * fx
          let bottom = shift[y1 * grid + x0] * (1 - fx) + shift[y1 * grid + x1] * fx
          let index = channel * plane + y * side + x
          output[index] = Float16(max(0, min(1, Float(pixels[index]) - (top * (1 - fy) + bottom * fy))))
        }
      }
    }
    return output
  }

  private static func luma(_ planes: [[Float]], _ cell: Int) -> Float {
    0.2126 * planes[0][cell] + 0.7152 * planes[1][cell] + 0.0722 * planes[2][cell]
  }

  /// Separable box blur with clamped edges.
  private static func blurred(_ input: [Float], grid: Int, radius: Int) -> [Float] {
    let scale = 1 / Float(2 * radius + 1)
    func pass(_ source: [Float], step: Int, line: Int) -> [Float] {
      var result = source
      for start in stride(from: 0, to: grid * line, by: line) {
        var sum: Float = 0
        for k in -radius...radius { sum += source[start + max(0, min(grid - 1, k)) * step] }
        for i in 0..<grid {
          result[start + i * step] = sum * scale
          sum += source[start + min(grid - 1, i + radius + 1) * step] - source[start + max(0, i - radius) * step]
        }
      }
      return result
    }
    return pass(pass(input, step: 1, line: grid), step: grid, line: 1)
  }
}
