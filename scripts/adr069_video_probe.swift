// Developer probe for the tiny local ADR-069 V0 fixture set only. Never a server adapter.
import AVFoundation
import Foundation

struct Observation: Encodable {
    var result = "ok"
    var nominal: Float?
    var pts: [Int64] = []
    var durations: [Int64] = []
    var startedDecode = false
    var decodedPTS: [Int64] = []
    var decodedDurations: [Int64?] = []
    var rgb: [[UInt8]] = []
    #if ADR069_V1
    // Full, stride-free fixture inputs for the independent processor replay.
    var decodedRGB: [Data] = []
    #endif
}

enum Refusal: String, Error {
    case container, track, codec, timing, variable, read, pixels, cancelled
}

// Require exact conversion to the fixture clock, not approximate seconds.
func ticks(_ time: CMTime) throws -> Int64 {
    let value = time.convertScale(600, method: .default)
    guard time.isNumeric, time.epoch == 0, value == time else { throw Refusal.timing }
    return value.value
}

func centerRGB(_ sample: CMSampleBuffer, report: inout Observation) throws -> [UInt8] {
    guard let image = sample.imageBuffer,
          CVPixelBufferGetPixelFormatType(image) == kCVPixelFormatType_32BGRA,
          CVPixelBufferGetWidth(image) == 64, CVPixelBufferGetHeight(image) == 64,
          CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else {
        throw Refusal.pixels
    }
    defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(image) else { throw Refusal.pixels }
    #if ADR069_V1
    var rgb = Data(capacity: 64 * 64 * 3)
    for y in 0..<64 {
        let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(image))
            .assumingMemoryBound(to: UInt8.self)
        for x in 0..<64 {
            rgb.append(row[4*x+2])
            rgb.append(row[4*x+1])
            rgb.append(row[4*x])
        }
    }
    report.decodedRGB.append(rgb)
    #endif
    let pixel = base.advanced(by: 32 * CVPixelBufferGetBytesPerRow(image) + 32 * 4)
        .assumingMemoryBound(to: UInt8.self)
    return [pixel[2], pixel[1], pixel[0]]
}

func inspect(_ url: URL, cancelAt: String, report: inout Observation) async throws {
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    guard try file.seekToEnd() < 4096 else { throw Refusal.container }
    try file.seek(toOffset: 0)
    guard let prefix = try file.read(upToCount: 12),
          prefix.dropFirst(4) == Data("ftypisom".utf8) else { throw Refusal.container }
    let asset = AVURLAsset(url: url, options: [
        AVURLAssetPreferPreciseDurationAndTimingKey: true,
        AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue,
        AVURLAssetShouldSupportAliasDataReferencesKey: false,
    ])
    let tracks = try await asset.load(.tracks)
    guard tracks.count == 1, let track = tracks.first, track.mediaType == .video,
          try await track.load(.preferredTransform) == .identity else { throw Refusal.track }
    let formats = try await track.load(.formatDescriptions)
    guard formats.count == 1, let format = formats.first,
          format.mediaSubType == .h264 else { throw Refusal.codec }
    guard format.dimensions.width == 64, format.dimensions.height == 64 else { throw Refusal.track }
    let nominal = try await track.load(.nominalFrameRate)
    guard nominal.isFinite, nominal > 0, nominal <= 60 else { throw Refusal.timing }
    report.nominal = nominal
    let length = try ticks(await track.load(.timeRange).duration)
    guard length > 0, length <= 1800 else { throw Refusal.timing }

    // Nil output settings return compressed samples (decode order); only open
    // a second, pixel-producing reader once all sample timing is admitted.
    for decode in [false, true] {
        if decode && cancelAt == "before" { throw Refusal.cancelled }
        let reader = try AVAssetReader(asset: asset)
        let settings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: decode ? settings : nil)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw Refusal.read }
        reader.add(output)
        guard reader.startReading() else { throw Refusal.read }
        defer { if reader.status == .reading { reader.cancelReading() } }
        if decode { report.startedDecode = true }
        var index = 0
        var buffers = 0
        while let sample = output.copyNextSampleBuffer() {
            buffers += 1
            guard buffers <= 16 else { throw Refusal.read }
            // AVAssetReaderOutput also returns marker-only compressed buffers.
            if !decode && sample.numSamples == 0 { continue }
            guard index < 6, sample.numSamples == 1 else { throw Refusal.read }
            let pts = try ticks(sample.presentationTimeStamp)
            if decode {
                report.decodedPTS.append(pts)
                let duration = sample.duration.isValid ? try ticks(sample.duration) : nil
                report.decodedDurations.append(duration)
                guard report.pts.indices.contains(index), pts == report.pts[index],
                      duration == nil || duration == report.durations[index] else { throw Refusal.timing }
                let center = try centerRGB(sample, report: &report)
                report.rgb.append(center)
                if index == 1 && cancelAt == "during" {
                    reader.cancelReading()
                    guard reader.status == .cancelled else { throw Refusal.read }
                    throw Refusal.cancelled
                }
            } else {
                let duration = try ticks(sample.duration)
                guard duration > 0 else { throw Refusal.timing }
                report.pts.append(pts)
                report.durations.append(duration)
            }
            index += 1
        }
        guard reader.status == .completed, index == report.pts.count, index >= 2 else { throw Refusal.read }
        let delta = report.durations[0]
        guard report.durations.allSatisfy({ $0 == delta }) else { throw Refusal.variable }
        guard report.pts.enumerated().allSatisfy({ $0.element == Int64($0.offset) * delta }),
              Int64(index) * delta == length, Float(600.0 / Double(delta)) == nominal else {
            throw Refusal.timing
        }
    }
}

@main struct Probe {
    static func main() async throws {
        var reports: [String: Observation] = [:]
        for path in CommandLine.arguments.dropFirst() {
            let url = URL(fileURLWithPath: path)
            let name = url.deletingPathExtension().lastPathComponent
            var observation = Observation()
            do {
                try await inspect(url, cancelAt: name, report: &observation)
            } catch let refusal as Refusal {
                observation.result = refusal.rawValue
            }
            reports[name] = observation
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        FileHandle.standardOutput.write(try encoder.encode(reports))
    }
}
