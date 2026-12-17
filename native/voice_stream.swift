import AVFoundation
import Foundation
import Speech

// macOS native real-time voice helper for skydive-decider.
// Emits NDJSON events to stdout:
//   Mode "speech"  (--mode speech):  on-device SFSpeechRecognizer streaming transcripts
//     {"type":"ready","mode":"speech"}
//     {"type":"partial","text":"..."}
//     {"type":"final","text":"..."}
//   Mode "vad-wav" (--mode vad-wav): AVAudioEngine RMS VAD -> 16 kHz mono 16-bit PCM WAV chunks
//     {"type":"ready","mode":"vad-wav"}
//     {"type":"utterance","duration_ms":1420,"wav_base64":"..."}

struct VoiceConfig {
    var mode: String = "vad-wav" // "vad-wav" or "speech"
    var locale: String = "en-US"
    var rmsThreshold: Float = 0.015
    var silenceMs: Double = 650.0
    var minUtteranceMs: Double = 300.0
    var maxUtteranceMs: Double = 10000.0
}

func parseArgs() -> VoiceConfig {
    var cfg = VoiceConfig()
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--mode" where i + 1 < args.count:
            cfg.mode = args[i + 1]
            i += 2
        case "--locale" where i + 1 < args.count:
            cfg.locale = args[i + 1]
            i += 2
        case "--rms-threshold" where i + 1 < args.count:
            cfg.rmsThreshold = Float(args[i + 1]) ?? 0.015
            i += 2
        case "--silence-ms" where i + 1 < args.count:
            cfg.silenceMs = Double(args[i + 1]) ?? 650.0
            i += 2
        default:
            i += 1
        }
    }
    return cfg
}

let stdoutLock = NSLock()

func emitJSON(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
          var line = String(data: data, encoding: .utf8)
    else { return }
    line.append("\n")
    stdoutLock.lock()
    defer { stdoutLock.unlock() }
    if let bytes = line.data(using: .utf8) {
        do {
            try FileHandle.standardOutput.write(contentsOf: bytes)
        } catch {
            exit(0)
        }
    }
}

func buildWav16kMono(samples: [Int16], sampleRate: UInt32 = 16000) -> Data {
    let numChannels: UInt16 = 1
    let bitsPerSample: UInt16 = 16
    let byteRate: UInt32 = sampleRate * UInt32(numChannels) * UInt32(bitsPerSample / 8)
    let blockAlign: UInt16 = numChannels * (bitsPerSample / 8)
    let dataSize: UInt32 = UInt32(samples.count * 2)
    let riffSize: UInt32 = 36 + dataSize

    var data = Data(capacity: Int(44 + dataSize))
    data.append(contentsOf: "RIFF".utf8)
    var v32 = riffSize.littleEndian
    withUnsafeBytes(of: &v32) { data.append(contentsOf: $0) }
    data.append(contentsOf: "WAVE".utf8)
    data.append(contentsOf: "fmt ".utf8)
    let fmtSize: UInt32 = 16
    v32 = fmtSize.littleEndian
    withUnsafeBytes(of: &v32) { data.append(contentsOf: $0) }
    var v16: UInt16 = 1 // PCM
    v16 = v16.littleEndian
    withUnsafeBytes(of: &v16) { data.append(contentsOf: $0) }
    v16 = numChannels.littleEndian
    withUnsafeBytes(of: &v16) { data.append(contentsOf: $0) }
    v32 = sampleRate.littleEndian
    withUnsafeBytes(of: &v32) { data.append(contentsOf: $0) }
    v32 = byteRate.littleEndian
    withUnsafeBytes(of: &v32) { data.append(contentsOf: $0) }
    v16 = blockAlign.littleEndian
    withUnsafeBytes(of: &v16) { data.append(contentsOf: $0) }
    v16 = bitsPerSample.littleEndian
    withUnsafeBytes(of: &v16) { data.append(contentsOf: $0) }
    data.append(contentsOf: "data".utf8)
    v32 = dataSize.littleEndian
    withUnsafeBytes(of: &v32) { data.append(contentsOf: $0) }

    samples.withUnsafeBufferPointer { buf in
        if let base = buf.baseAddress {
            data.append(UnsafeBufferPointer(start: UnsafeRawPointer(base).assumingMemoryBound(to: UInt8.self), count: samples.count * 2))
        }
    }
    return data
}

func runVadWavMode(_ cfg: VoiceConfig) {
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let hwFormat = input.outputFormat(forBus: 0)
    guard hwFormat.sampleRate > 0 else {
        fputs("ERROR: No microphone input device available.\n", stderr)
        exit(2)
    }

    guard let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: 16000,
        channels: 1,
        interleaved: true
    ),
    let converter = AVAudioConverter(from: hwFormat, to: targetFormat)
    else {
        fputs("ERROR: Failed to create 16kHz PCM audio converter.\n", stderr)
        exit(2)
    }

    var speaking = false
    var speechSamples: [Int16] = []
    var lastVoiceTime = Date()
    var speechStartTime = Date()

    input.installTap(onBus: 0, bufferSize: 2048, format: hwFormat) { buffer, _ in
        let ratio = 16000.0 / hwFormat.sampleRate
        let outCap = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 32)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCap) else { return }

        var error: NSError?
        var consumed = false
        converter.convert(to: outBuf, error: &error) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard error == nil, let ch = outBuf.int16ChannelData else { return }
        let count = Int(outBuf.frameLength)
        guard count > 0 else { return }

        let ptr = ch[0]
        var sumSq: Double = 0
        var chunk: [Int16] = []
        chunk.reserveCapacity(count)
        for idx in 0..<count {
            let s = ptr[idx]
            chunk.append(s)
            let norm = Double(s) / 32768.0
            sumSq += norm * norm
        }
        let rms = Float(sqrt(sumSq / Double(count)))
        let now = Date()

        if rms >= cfg.rmsThreshold {
            if !speaking {
                speaking = true
                speechStartTime = now
                speechSamples.removeAll(keepingCapacity: true)
            }
            lastVoiceTime = now
            speechSamples.append(contentsOf: chunk)
        } else if speaking {
            speechSamples.append(contentsOf: chunk)
            let silentMs = now.timeIntervalSince(lastVoiceTime) * 1000.0
            let totalMs = now.timeIntervalSince(speechStartTime) * 1000.0
            if silentMs >= cfg.silenceMs || totalMs >= cfg.maxUtteranceMs {
                speaking = false
                if totalMs >= cfg.minUtteranceMs && !speechSamples.isEmpty {
                    let wav = buildWav16kMono(samples: speechSamples)
                    emitJSON([
                        "type": "utterance",
                        "duration_ms": Int(totalMs.rounded()),
                        "wav_base64": wav.base64EncodedString(),
                    ])
                }
                speechSamples.removeAll(keepingCapacity: true)
            }
        }
    }

    do {
        try engine.start()
        emitJSON(["type": "ready", "mode": "vad-wav", "sample_rate": 16000])
        RunLoop.main.run()
    } catch {
        fputs("ERROR: Failed to start AVAudioEngine: \(error.localizedDescription)\n", stderr)
        exit(2)
    }
}

func runSpeechMode(_ cfg: VoiceConfig) {
    let sem = DispatchSemaphore(value: 0)
    var authStatus: SFSpeechRecognizerAuthorizationStatus = .notDetermined
    SFSpeechRecognizer.requestAuthorization { status in
        authStatus = status
        sem.signal()
    }
    sem.wait()
    guard authStatus == .authorized else {
        fputs("ERROR: Speech recognition permission denied (status=\(authStatus.rawValue)).\n", stderr)
        exit(2)
    }

    guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: cfg.locale)),
          recognizer.isAvailable
    else {
        fputs("ERROR: SFSpeechRecognizer unavailable for locale \(cfg.locale).\n", stderr)
        exit(2)
    }

    let engine = AVAudioEngine()
    let input = engine.inputNode
    let format = input.outputFormat(forBus: 0)
    guard format.sampleRate > 0 else {
        fputs("ERROR: No microphone input device available.\n", stderr)
        exit(2)
    }

    let stateLock = NSLock()
    var request = SFSpeechAudioBufferRecognitionRequest()
    var lastText = ""
    var lastChange = Date()
    var task: SFSpeechRecognitionTask?
    var activeGen = 0

    func startTaskLocked() {
        activeGen += 1
        let myGen = activeGen
        let oldTask = task
        task = nil
        oldTask?.cancel()

        let newReq = SFSpeechAudioBufferRecognitionRequest()
        newReq.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            newReq.requiresOnDeviceRecognition = true
        }
        request = newReq
        lastText = ""
        task = recognizer.recognitionTask(with: newReq) { result, error in
            var emitPayload: [String: Any]? = nil
            stateLock.lock()
            defer {
                stateLock.unlock()
                if let payload = emitPayload {
                    emitJSON(payload)
                }
            }
            guard myGen == activeGen else { return }

            var shouldRestart = false
            if let res = result {
                let txt = res.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                if !txt.isEmpty && txt != lastText {
                    lastText = txt
                    lastChange = Date()
                    emitPayload = [
                        "type": res.isFinal ? "final" : "partial",
                        "text": txt,
                    ]
                }
                if res.isFinal {
                    shouldRestart = true
                }
            } else if error != nil {
                shouldRestart = true
            }
            if shouldRestart {
                startTaskLocked()
            }
        }
    }

    input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
        var committedText: String? = nil
        stateLock.lock()
        request.append(buffer)
        if !lastText.isEmpty && Date().timeIntervalSince(lastChange) * 1000.0 >= cfg.silenceMs {
            committedText = lastText
            lastText = ""
            request.endAudio()
            startTaskLocked()
        }
        stateLock.unlock()
        if let committed = committedText {
            emitJSON(["type": "final", "text": committed])
        }
    }

    do {
        stateLock.lock()
        startTaskLocked()
        stateLock.unlock()
        try engine.start()
        emitJSON(["type": "ready", "mode": "speech", "locale": cfg.locale])
        RunLoop.main.run()
    } catch {
        fputs("ERROR: Failed to start speech engine: \(error.localizedDescription)\n", stderr)
        exit(2)
    }
}

@main
struct VoiceStreamMain {
    static func main() {
        signal(SIGPIPE, SIG_IGN)
        let cfg = parseArgs()
        if cfg.mode == "speech" {
            runSpeechMode(cfg)
        } else {
            runVadWavMode(cfg)
        }
    }
}
