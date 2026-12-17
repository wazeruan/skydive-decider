import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

// Skydive-style 30 FPS macOS ScreenCaptureKit streamer.
// Writes framed JPEG packets to stdout:
//   [4B magic "SKDV"][8B timestamp_ms BE][4B width BE][4B height BE][4B payload_len BE][JPEG bytes]

struct Config {
    var fps: Int = 30
    var maxWidth: Int = 1280
    var quality: Double = 0.72
}

func parseArgs() -> Config {
    var cfg = Config()
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--fps" where i + 1 < args.count:
            cfg.fps = max(1, min(60, Int(args[i + 1]) ?? 30))
            i += 2
        case "--width" where i + 1 < args.count:
            cfg.maxWidth = max(320, min(3840, Int(args[i + 1]) ?? 1280))
            i += 2
        case "--quality" where i + 1 < args.count:
            cfg.quality = max(0.2, min(1.0, Double(args[i + 1]) ?? 0.72))
            i += 2
        default:
            i += 1
        }
    }
    return cfg
}

final class StreamOutput: NSObject, SCStreamOutput, SCStreamDelegate {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let quality: Double
    private let stdoutHandle = FileHandle.standardOutput
    private let writeLock = NSLock()
    private let magic: UInt32 = 0x534B4456 // "SKDV"

    init(quality: Double) {
        self.quality = quality
        super.init()
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen else { return }
        guard sampleBuffer.isValid,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer)
        else { return }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else { return }

        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else { return }

        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
            return
        }
        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: quality
        ]
        CGImageDestinationAddImage(dest, cgImage, options as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return }

        let tsMs = UInt64(Date().timeIntervalSince1970 * 1000.0)
        var header = Data(capacity: 24)
        var m = magic.bigEndian
        var ts = tsMs.bigEndian
        var w = UInt32(width).bigEndian
        var h = UInt32(height).bigEndian
        var len = UInt32(data.length).bigEndian
        withUnsafeBytes(of: &m) { header.append(contentsOf: $0) }
        withUnsafeBytes(of: &ts) { header.append(contentsOf: $0) }
        withUnsafeBytes(of: &w) { header.append(contentsOf: $0) }
        withUnsafeBytes(of: &h) { header.append(contentsOf: $0) }
        withUnsafeBytes(of: &len) { header.append(contentsOf: $0) }

        writeLock.lock()
        defer { writeLock.unlock() }
        do {
            try stdoutHandle.write(contentsOf: header)
            try stdoutHandle.write(contentsOf: data as Data)
        } catch {
            // Downstream closed pipe -> exit cleanly
            exit(0)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fputs("SCStream stopped with error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}

@main
struct SkydiveStreamMain {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        let cfg = parseArgs()
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first else {
                fputs("No active display found.\n", stderr)
                exit(1)
            }

            let scale = min(1.0, Double(cfg.maxWidth) / Double(display.width))
            let outW = max(2, Int((Double(display.width) * scale).rounded()) & ~1)
            let outH = max(2, Int((Double(display.height) * scale).rounded()) & ~1)

            let filter = SCContentFilter(display: display, excludingWindows: [])
            let streamCfg = SCStreamConfiguration()
            streamCfg.width = outW
            streamCfg.height = outH
            streamCfg.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(cfg.fps))
            streamCfg.queueDepth = 2
            streamCfg.pixelFormat = kCVPixelFormatType_32BGRA
            streamCfg.showsCursor = true

            let output = StreamOutput(quality: cfg.quality)
            let stream = SCStream(filter: filter, configuration: streamCfg, delegate: output)
            let queue = DispatchQueue(label: "skydive.capture.queue", qos: .userInteractive)
            try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: queue)
            try await stream.startCapture()

            fputs("READY display=\(display.width)x\(display.height) out=\(outW)x\(outH) fps=\(cfg.fps)\n", stderr)

            // Keep alive until SIGINT / SIGTERM / broken pipe
            while true {
                try await Task.sleep(nanoseconds: 1_000_000_000)
            }
        } catch {
            fputs("ERROR: \(error.localizedDescription)\n", stderr)
            fputs("Hint: Grant Screen Recording permission in System Settings -> Privacy & Security -> Screen & System Audio Recording.\n", stderr)
            exit(2)
        }
    }
}
