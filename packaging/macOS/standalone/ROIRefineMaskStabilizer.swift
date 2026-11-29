import Foundation

/// Steadies a scene's detection masks over time. The paste follows the mask, so an outline that wanders a few pixels
/// and back from frame to frame shows as a flickering ROI edge. A pixel stays in the mask when most of the frames
/// around it agree: a wobble is voted away, while an outline moving steadily stays in place, since a symmetric majority
/// has no lag. Crops differ per frame, so the votes are taken in frame coordinates.
enum ROIRefineMaskStabilizer {
  struct Crop {
    let left: Int
    let top: Int
    let width: Int
    let height: Int
  }

  /// The mask with everything it encloses: a hole in a detection is mosaic too, and would stay in the picture.
  static func filledHoles(_ mask: [Float], width: Int, height: Int) -> [Bool] {
    var outside = [Bool](repeating: false, count: mask.count)
    var pending: [Int] = []
    func visit(_ i: Int) {
      guard !outside[i], mask[i] <= 0.5 else { return }
      outside[i] = true
      pending.append(i)
    }
    for x in 0..<width {
      visit(x)
      visit((height - 1) * width + x)
    }
    for y in 0..<height {
      visit(y * width)
      visit(y * width + width - 1)
    }
    while let i = pending.popLast() {
      let x = i % width, y = i / width
      if x > 0 { visit(i - 1) }
      if x + 1 < width { visit(i + 1) }
      if y > 0 { visit(i - width) }
      if y + 1 < height { visit(i + width) }
    }
    return outside.map { !$0 }
  }

  /// Paste weights that stay inside the mask: 0 outside it, rising to 1 over `fade` px inside it. A crop side inside
  /// the frame counts as outside, since nothing is pasted past it.
  static func insideBlend(
    _ mask: [Float], width: Int, height: Int, fade: Int,
    fadesLeft: Bool, fadesTop: Bool, fadesRight: Bool, fadesBottom: Bool
  ) -> [Float] {
    guard width > 0, height > 0, mask.count == width * height, fade > 0 else { return mask }
    let reach = Float(fade + 2), diagonal: Float = 1.414
    var distance = filledHoles(mask, width: width, height: height).map { $0 ? reach : 0 }
    for y in 0..<height {
      for x in 0..<width {
        let i = y * width + x
        var nearest = distance[i]
        if x == 0, fadesLeft { nearest = min(nearest, 1) }
        if y == 0, fadesTop { nearest = min(nearest, 1) }
        if x > 0 { nearest = min(nearest, distance[i - 1] + 1) }
        if y > 0 {
          nearest = min(nearest, distance[i - width] + 1)
          if x > 0 { nearest = min(nearest, distance[i - width - 1] + diagonal) }
          if x + 1 < width { nearest = min(nearest, distance[i - width + 1] + diagonal) }
        }
        distance[i] = nearest
      }
    }
    for y in stride(from: height - 1, through: 0, by: -1) {
      for x in stride(from: width - 1, through: 0, by: -1) {
        let i = y * width + x
        var nearest = distance[i]
        if x == width - 1, fadesRight { nearest = min(nearest, 1) }
        if y == height - 1, fadesBottom { nearest = min(nearest, 1) }
        if x + 1 < width { nearest = min(nearest, distance[i + 1] + 1) }
        if y + 1 < height {
          nearest = min(nearest, distance[i + width] + 1)
          if x + 1 < width { nearest = min(nearest, distance[i + width + 1] + diagonal) }
          if x > 0 { nearest = min(nearest, distance[i + width - 1] + diagonal) }
        }
        distance[i] = nearest
      }
    }
    return distance.map {
      let t = max(0, min(1, $0 / Float(fade)))
      return t * t * (3 - 2 * t)
    }
  }

  static func stabilized(_ masks: [[Float]], crops: [Crop], radius: Int) -> [[Float]] {
    guard radius > 0, masks.count > 1, masks.count == crops.count,
      masks.indices.allSatisfy({ masks[$0].count == crops[$0].width * crops[$0].height })
    else { return masks }
    var result = masks
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: masks.count) { index in
      let crop = crops[index]
      let neighbours = max(0, index - radius)...min(masks.count - 1, index + radius)
      var votes = [UInt8](repeating: 0, count: masks[index].count)
      for other in neighbours {
        let box = crops[other], mask = masks[other]
        let top = max(crop.top, box.top), bottom = min(crop.top + crop.height, box.top + box.height)
        let left = max(crop.left, box.left), right = min(crop.left + crop.width, box.left + box.width)
        guard top < bottom, left < right else { continue }
        for y in top..<bottom {
          let target = (y - crop.top) * crop.width - crop.left
          let source = (y - box.top) * box.width - box.left
          for x in left..<right where mask[source + x] > 0.5 { votes[target + x] += 1 }
        }
      }
      let needed = neighbours.count / 2 + 1
      let steady = votes.map { Int($0) >= needed ? Float(1) : 0 }
      lock.lock()
      result[index] = steady
      lock.unlock()
    }
    return result
  }
}
