import Foundation

/// `speaker-tags serve <diarizer dir> <voiceprint dir>`: the voice service's long-lived child. One JSON object per line.
///
/// In:  `{"op":"open","run"}`, `{"op":"audio","run","pcm"}` (base64, 16 kHz mono s16le, gapless), `{"op":"line","run","id",
///      "start","end"}` (samples of that stream), `{"op":"finish","run"}`, `{"op":"close","run"}`.
/// Out: `{"event":"ready"}` once the models are loaded, `{"event":"tag","run","id","speaker"}` (null: nobody spoke long
///      enough), `{"event":"refined","run","tags":{id: speaker}}` after `finish` (always sent, empty when the second pass
///      gave nothing) and `{"event":"failed","run","message"}`.
///
/// Speakers count from 0 in every run, and again in `refined`. Audio is held in memory only, until `refined` or `close`.
/// The process ends when its input closes, so it never outlives the voice service.
actor Server {
    private final class Run {
        let tracker: SpeakerTracker
        var spans: [Int: Range<Int>] = [:]
        /// The last question, so that answers are asked for in the lines' order (the voices learn from each).
        var last: Task<Void, Never>?
        init(_ tracker: SpeakerTracker) { self.tracker = tracker }
    }

    private struct Command: Decodable {
        let op: String
        let run: String
        let pcm: Data?
        let id: Int?
        let start: Int?
        let end: Int?
    }

    private let model: LoadedSpeakerModel
    private var runs: [String: Run] = [:]

    init(model: LoadedSpeakerModel) { self.model = model }

    static func run(_ args: [String]) async throws {
        let model = try await LoadedSpeakerModel(diarizer: URL(fileURLWithPath: args[0]),
                                                 voiceprints: URL(fileURLWithPath: args[1]))
        let server = Server(model: model)
        send(["event": "ready"])
        while let line = readLine() { await server.handle(line) }
    }

    private func handle(_ line: String) async {
        guard let command = try? JSONDecoder().decode(Command.self, from: Data(line.utf8)) else {
            Server.send(["event": "failed", "run": "", "message": "unreadable command"])
            return
        }
        let id = command.run
        switch command.op {
        case "open":
            do {
                runs[id] = Run(try await SpeakerTracker.open(model: model) { error in
                    Server.send(["event": "failed", "run": id, "message": error.localizedDescription])
                })
            } catch {
                Server.send(["event": "failed", "run": id, "message": error.localizedDescription])
            }
        case "audio":
            if let pcm = command.pcm { runs[id]?.tracker.feed(Server.samples(pcm)) }
        case "line":
            if let run = runs[id], let line = command.id, let start = command.start, let end = command.end, start >= 0, end > start {
                ask(run, id, line, start..<end)
            }
        case "finish":
            if let run = runs.removeValue(forKey: id) { finish(run, id) }
        case "close":
            runs.removeValue(forKey: id)?.tracker.close()
        default:
            Server.send(["event": "failed", "run": id, "message": "unknown op \(command.op)"])
        }
    }

    private func ask(_ run: Run, _ id: String, _ line: Int, _ span: Range<Int>) {
        run.spans[line] = span
        let (tracker, previous) = (run.tracker, run.last)
        run.last = Task {
            await previous?.value
            let speaker = await tracker.speaker(for: span)
            Server.send(["event": "tag", "run": id, "id": line, "speaker": speaker ?? NSNull()])
        }
    }

    private func finish(_ run: Run, _ id: String) {
        let (tracker, spans, last) = (run.tracker, run.spans, run.last)
        tracker.finish()
        Task {
            await last?.value
            let tags = await tracker.refine(spans)
            Server.send(["event": "refined", "run": id,
                         "tags": Dictionary(uniqueKeysWithValues: tags.map { (String($0.key), $0.value) })])
        }
    }

    private static func samples(_ pcm: Data) -> [Float] {
        pcm.withUnsafeBytes { raw in
            (0..<raw.count / 2).map { Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: Int16.self))) / 32_768 }
        }
    }

    private static let output = NSLock()

    private static func send(_ event: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: event) else { return }
        data.append(0x0A)
        output.withLock { FileHandle.standardOutput.write(data) }
    }
}
