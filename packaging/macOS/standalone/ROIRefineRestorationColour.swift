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
    // Three box passes, not one: a single box ends along a straight line, and where the near average gave way to the
    // wide one there the ratio jumped, leaving rectangles of another colour inside a large mask.
    func smooth(_ input: [Float], _ radius: Int) -> [Float] {
      let step = max(1, (radius + 1) / 2)
      return (0..<3).reduce(input) { result, _ in blurred(result, grid: grid, radius: step) }
    }
    let nearWeight = smooth(weight, radius)
    let farWeight = smooth(weight, wide)
    // The shift belongs to the mosaic only: 1 on it (and the skipped gap), falling to 0 across the ring. Spread over
    // the whole canvas it tinted the rest of the pasted square.
    let core = ROIRefineMosaicBlock.grown(mask, width: grid, height: grid, radius: gap + max(1, ring) / 2)
    let reach = blurred(core, grid: grid, radius: max(1, ring / 2)).map { min(1, max(0, $0)) }
    let ringCells = weight.reduce(0, +)
    return differences.map { difference in
      let nearSum = smooth(difference, radius)
      let farSum = smooth(difference, wide)
      // a faint share of the whole ring's average, so cells no blur reaches take it instead of dropping to zero
      let mean = difference.reduce(0, +) / ringCells
      // the near average where the ring is close, blending into the wide one deeper inside the mask
      let floor: Float = 1e-4
      return (0..<gridPlane).map { cell -> Float in
        let sum: Float = nearSum[cell] + 0.05 * farSum[cell] + floor * mean
        let total: Float = nearWeight[cell] + 0.05 * farWeight[cell] + floor
        return reach[cell] * sum / total
      }
    }
  }

  /// Largest redraw error, in 8-bit levels, a rim pixel may show; more is an outline that moved or mosaic.
  static let pasteOutlierLimit: Float = 28

  /// Takes the redraw's colour error off a finished paste, at native resolution. The grown mask reaches past the
  /// mosaic, so its outer `rim` px are real picture in `source`; there `output` - `source` = `alpha` x the redraw's
  /// error (a redraw a few levels dark showed as a darker square around the mosaic). That error is
  /// spread smoothly over the paste and subtracted with the same `alpha`. Both frames are BGRA; `mask` and `alpha`
  /// cover the crop at `left`, `top`.
  static func correctPaste(
    _ output: UnsafeMutablePointer<UInt8>, outputRowBytes: Int, source: UnsafePointer<UInt8>, sourceRowBytes: Int,
    left: Int, top: Int, width: Int, height: Int, mask: [Float], alpha: [Float], rim: Int
  ) {
    let cell = 4
    guard width > 0, height > 0, rim > 0, mask.count == width * height, alpha.count == mask.count else { return }
    let w = (width + cell - 1) / cell, h = (height + cell - 1) / cell
    // chamfer distance, in cells, from the unmasked area
    var distance = [Float](repeating: .greatestFiniteMagnitude, count: w * h)
    for y in 0..<h {
      for x in 0..<w where mask[min(height - 1, y * cell + cell / 2) * width + min(width - 1, x * cell + cell / 2)] <= 0.5 {
        distance[y * w + x] = 0
      }
    }
    for forward in [true, false] {
      let step = forward ? -1 : 1
      for row in 0..<h {
        let y = forward ? row : h - 1 - row
        for column in 0..<w {
          let x = forward ? column : w - 1 - column
          for (dx, dy, cost) in [(step, 0, Float(1)), (0, step, 1), (step, step, 1.414), (-step, step, 1.414)] {
            let nx = x + dx, ny = y + dy
            if nx >= 0, nx < w, ny >= 0, ny < h { distance[y * w + x] = min(distance[y * w + x], distance[ny * w + nx] + cost) }
          }
        }
      }
    }
    let reach = Float(rim) / Float(cell)
    var weight = [Float](repeating: 0, count: w * h)
    var error = [[Float]](repeating: [Float](repeating: 0, count: w * h), count: 3)
    var brightness: Float = 0
    for y in 0..<height {
      for x in 0..<width {
        let c = (y / cell) * w + x / cell, a = alpha[y * width + x]
        guard a >= 0.25, distance[c] > 0, distance[c] <= reach else { continue }
        let o = (top + y) * outputRowBytes + (left + x) * 4, i = (top + y) * sourceRowBytes + (left + x) * 4
        let d = (0..<3).map { (Float(output[o + $0]) - Float(source[i + $0])) / a }
        guard d.allSatisfy({ abs($0) <= pasteOutlierLimit }) else { continue }
        // weighted by alpha squared: a faint pixel's error is mostly rounding noise once divided by alpha
        weight[c] += a * a
        brightness += (0..<3).reduce(0) { $0 + Float(source[i + $1]) } / 3 * a * a
        for channel in 0..<3 { error[channel][c] += d[channel] * a * a }
      }
    }
    let total = weight.reduce(0, +)
    guard total >= 64 else { return }
    // the error was measured on this brightness; a pixel much darker (hair, shadow) takes proportionally less,
    // or the skin's correction tinted it green
    let reference = max(1, brightness / total)
    func boxed(_ input: [Float], _ radius: Int) -> [Float] {
      var current = input, next = input
      for _ in 0..<3 {
        for y in 0..<h {
          var sum: Float = 0
          for k in 0..<min(w, radius) { sum += current[y * w + k] }
          for x in 0..<w {
            if x + radius < w { sum += current[y * w + x + radius] }
            if x - radius - 1 >= 0 { sum -= current[y * w + x - radius - 1] }
            next[y * w + x] = sum
          }
        }
        for x in 0..<w {
          var sum: Float = 0
          for k in 0..<min(h, radius) { sum += next[k * w + x] }
          for y in 0..<h {
            if y + radius < h { sum += next[(y + radius) * w + x] }
            if y - radius - 1 >= 0 { sum -= next[(y - radius - 1) * w + x] }
            current[y * w + x] = sum / Float((2 * radius + 1) * (2 * radius + 1))
          }
        }
      }
      return current
    }
    let near = max(2, Int(reach / 3)), far = max(near + 1, max(w, h) / 6)
    let nearWeight = boxed(weight, near), farWeight = boxed(weight, far)
    let field = error.map { values -> [Float] in
      let nearSum = boxed(values, near), farSum = boxed(values, far)
      let mean = values.reduce(0, +) / total
      return (0..<(w * h)).map {
        (nearSum[$0] + 0.02 * farSum[$0] + 1e-3 * mean) / (nearWeight[$0] + 0.02 * farWeight[$0] + 1e-3)
      }
    }
    for y in 0..<height {
      let gy = max(0, min(Float(h - 1), (Float(y) + 0.5) / Float(cell) - 0.5))
      let y0 = Int(gy), y1 = min(h - 1, y0 + 1), fy = gy - Float(y0)
      for x in 0..<width {
        let a = alpha[y * width + x]
        guard a > 1e-4 else { continue }
        let gx = max(0, min(Float(w - 1), (Float(x) + 0.5) / Float(cell) - 0.5))
        let x0 = Int(gx), x1 = min(w - 1, x0 + 1), fx = gx - Float(x0)
        let o = (top + y) * outputRowBytes + (left + x) * 4
        let dim = min(1, (Float(output[o]) + Float(output[o + 1]) + Float(output[o + 2])) / 3 / reference)
        for channel in 0..<3 {
          let plane = field[channel]
          let upper = plane[y0 * w + x0] * (1 - fx) + plane[y0 * w + x1] * fx
          let lower = plane[y1 * w + x0] * (1 - fx) + plane[y1 * w + x1] * fx
          let value = Float(output[o + channel]) - a * dim * (upper * (1 - fy) + lower * fy)
          output[o + channel] = UInt8(max(0, min(255, value.rounded())))
        }
      }
    }
  }

  /// Each frame's shift averaged with those of the `radius` frames on each side. A mosaic's block means jump from
  /// frame to frame as the picture moves under its fixed grid; matched frame by frame, those jumps came back as a
  /// coarse flicker of the restored area. The shift is a smooth colour bias, so its
  /// average over a second or so keeps the colour and loses the jumps.
  /// Each frame's shift replaced by the per-cell median of its own and up to `radius` neighbours' on each side (frames
  /// without a shift skipped; a frame without one keeps none; fewer than three keep their own). The boundary shift is measured on one frame's ring, and
  /// when the ring caught a moving outline one or two frames took a far larger shift and the mosaic's area turned
  /// dark for a frame (19-30 levels against the neighbours' 1-5); a median keeps such a spike out
  /// while a real change of light, which lasts, still comes through.
  static func temporalMedian(_ shifts: [[[Float]]?], radius: Int) -> [[[Float]]?] {
    guard radius > 0, shifts.count > 1, let first = shifts.compactMap({ $0 }).first else { return shifts }
    let shape = first.map(\.count)
    let usable = shifts.map { field in field.flatMap { $0.map(\.count) == shape ? $0 : nil } }
    return shifts.indices.map { index in
      guard usable[index] != nil else { return shifts[index] }
      let window = (max(0, index - radius)...min(shifts.count - 1, index + radius)).compactMap { usable[$0] }
      guard window.count > 2 else { return shifts[index] }
      var values = [Float](repeating: 0, count: window.count)
      return shape.indices.map { channel in
        (0..<shape[channel]).map { cell in
          for (slot, field) in window.enumerated() { values[slot] = field[channel][cell] }
          values.sort()
          let middle = values.count / 2
          // an even window (a frame without a shift, or the scene's end) takes the smaller of the two middle values:
          // with two spike frames among four, their mean still carried half the spike
          if values.count % 2 == 1 { return values[middle] }
          return abs(values[middle - 1]) <= abs(values[middle]) ? values[middle - 1] : values[middle]
        }
      }
    }
  }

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
