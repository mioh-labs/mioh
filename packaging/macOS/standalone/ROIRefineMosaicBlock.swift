import Foundation

/// Measures the mosaic's block size and grows a detection mask by it. A detection sits inside the mosaic by up to a
/// block, and the blocks left outside its mask stay visible as straight lines on the skin: faintly through the paste's
/// feather, or redrawn from the reference the refine pack is given.
enum ROIRefineMosaicBlock {
  private static let smallestBlock = 6
  private static let largestBlock = 64
  /// How far the gradient energy on the best grid must stand above the average for a real pixel mosaic.
  private static let minimumScore: Float = 1.6

  /// The block size of a `width` x `height` luma crop, read from where the gradients inside the mask fall on a grid
  /// (the larger axis, since one axis can lose its grid to a bright edge). Nil when no clear grid shows.
  static func blockSize(luma: [Float], mask: [Float], width: Int, height: Int) -> Int? {
    guard width > 2, height > 2, luma.count == width * height, mask.count == luma.count else { return nil }
    let inner = eroded(mask, width: width, height: height, radius: 4)
    var columns = [Float](repeating: 0, count: width - 1)
    var rows = [Float](repeating: 0, count: height - 1)
    var covered = 0
    for y in 0..<height {
      for x in 0..<width where inner[y * width + x] {
        covered += 1
        let i = y * width + x
        if x + 1 < width { columns[x] += abs(luma[i + 1] - luma[i]) }
        if y + 1 < height { rows[y] += abs(luma[i + width] - luma[i]) }
      }
    }
    guard covered >= 400, let x = period(columns), let y = period(rows) else { return nil }
    return max(x, y)
  }

  /// A multiple of the true period scores about as well or, with few lines to average, higher; half of it at most 0.5
  /// of it, since every other line is empty. So the smallest period within 70% of the best score wins.
  private static func period(_ profile: [Float]) -> Int? {
    let mean = profile.reduce(0, +) / Float(max(profile.count, 1))
    guard mean > 0, profile.count >= smallestBlock * 3 else { return nil }
    var scores: [(block: Int, score: Float)] = []
    for block in smallestBlock...min(largestBlock, profile.count / 3) {
      var best: Float = 0
      for offset in 0..<block {
        var total: Float = 0, count: Float = 0
        for i in stride(from: offset, to: profile.count, by: block) {
          total += profile[i]
          count += 1
        }
        best = max(best, total / count)
      }
      scores.append((block, best / mean))
    }
    guard let top = scores.map(\.score).max(), top >= minimumScore else { return nil }
    return scores.first { $0.score >= 0.7 * top }?.block
  }

  /// The middle of the frames' measurements; nil unless at least `minimumFrames` of them found a grid.
  static func sceneBlock(_ blocks: [Int?], minimumFrames: Int = 3) -> Int? {
    let sorted = blocks.compactMap { $0 }.sorted()
    return sorted.count >= minimumFrames ? sorted[sorted.count / 2] : nil
  }

  /// The median of the recent scenes' measurements, this one's included. Nil until one scene has found a grid.
  static func steadyBlock(history: inout [Int], measured: Int?, keep: Int = 9) -> Int? {
    if let measured {
      history.append(measured)
      if history.count > keep { history.removeFirst(history.count - keep) }
    }
    guard !history.isEmpty else { return nil }
    return history.sorted()[history.count / 2]
  }

  /// Under this length a scene may be a false detection, about a second and a half at 30 fps.
  static let shortSceneFrames = 45

  /// False scenes peaked around 0.3 and real ones at 0.6-0.96, so a small box this sure is kept.
  static let confidentDetection: Float = 0.6

  /// A false detection comes short and alone; a real mosaic comes in a run of scenes, however short some of them are.
  static func isLoneShort(frames: Int, alone: Bool) -> Bool { alone && frames < shortSceneFrames }

  /// Whether a scene's boxes are, in the middle of the scene, smaller than `blocks` squares of the mosaic.
  static func isTiny(boxAreas: [Int], block: Int, blocks: Float) -> Bool {
    guard !boxAreas.isEmpty, block > 0, blocks > 0 else { return false }
    return Float(boxAreas.sorted()[boxAreas.count / 2]) < blocks * Float(block * block)
  }

  /// A block size to judge by before any scene has been measured: the small end of what was measured, at 1080p.
  static func typicalBlock(frameHeight: Int) -> Int { max(1, frameHeight * 32 / 1080) }

  /// Square dilation: a mosaic grows by whole squares, so a square reach covers its corners too.
  static func grown(_ mask: [Float], width: Int, height: Int, radius: Int) -> [Float] {
    guard radius > 0, mask.count == width * height else { return mask }
    return boxAny(mask.map { $0 > 0.5 }, width: width, height: height, radius: radius).map { $0 ? 1 : 0 }
  }

  private static func eroded(_ mask: [Float], width: Int, height: Int, radius: Int) -> [Bool] {
    boxAny(mask.map { $0 <= 0.5 }, width: width, height: height, radius: radius).map { !$0 }
  }

  private static func boxAny(_ input: [Bool], width: Int, height: Int, radius: Int) -> [Bool] {
    var horizontal = [Bool](repeating: false, count: input.count)
    for y in 0..<height {
      var last = -radius - 1
      for x in 0..<width {   // left to right: reach to the right of a set pixel
        if input[y * width + x] { last = x }
        if x - last <= radius { horizontal[y * width + x] = true }
      }
      last = width + radius
      for x in stride(from: width - 1, through: 0, by: -1) {
        if input[y * width + x] { last = x }
        if last - x <= radius { horizontal[y * width + x] = true }
      }
    }
    var result = [Bool](repeating: false, count: input.count)
    for x in 0..<width {
      var last = -radius - 1
      for y in 0..<height {
        if horizontal[y * width + x] { last = y }
        if y - last <= radius { result[y * width + x] = true }
      }
      last = height + radius
      for y in stride(from: height - 1, through: 0, by: -1) {
        if horizontal[y * width + x] { last = y }
        if last - y <= radius { result[y * width + x] = true }
      }
    }
    return result
  }
}
