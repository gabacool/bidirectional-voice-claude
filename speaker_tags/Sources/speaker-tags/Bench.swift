import AVFoundation
import Foundation

/// `speaker-tags bench <diarizer dir> <voiceprint dir> <wav> <lines.json> [out.json]`: tags the lines of a recording as fast as
/// the models go. `lines.json` is `[[start sample, end sample, ...], ...]`, in order.
enum Bench {
    static func run(_ args: [String]) async throws {
        let model = try await LoadedSpeakerModel(diarizer: URL(fileURLWithPath: args[0]), voiceprints: URL(fileURLWithPath: args[1]))
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: args[2]))
        let pcm = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: pcm)
        let audio = Array(UnsafeBufferPointer(start: pcm.floatChannelData![0], count: Int(pcm.frameLength)))
        let lines = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[3]))) as! [[Int]]
        let tracker = try await SpeakerTracker.open(model: model, onFailure: { print("FAILED \($0)") })
        let clock = ContinuousClock(), began = clock.now
        var asked: [Task<Int?, Never>] = [], next = 0
        for start in stride(from: 0, to: audio.count, by: 3_200) {
            tracker.feed(Array(audio[start..<min(audio.count, start + 3_200)]))
            if start % 32_000 == 0 { _ = await tracker.stats() }
            while next < lines.count, start + 3_200 >= lines[next][1] {
                let span = lines[next][0]..<lines[next][1]
                asked.append(Task { await tracker.speaker(for: span) })
                await Task.yield()
                next += 1
            }
        }
        tracker.finish()
        var live: [Int] = []
        for task in asked { live.append(await task.value ?? -1) }
        let liveTook = began.duration(to: clock.now), stats = await tracker.stats(), pause = clock.now
        let spans = Dictionary(uniqueKeysWithValues: (0..<next).map { ($0, lines[$0][0]..<lines[$0][1]) })
        let refined = await tracker.refine(spans)
        let out: [String: Any] = ["live": live, "refined": (0..<next).map { refined[$0] ?? -1 }]
        if args.count > 4 { try JSONSerialization.data(withJSONObject: out).write(to: URL(fileURLWithPath: args[4])) }
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        print("heard \(stats.heardSeconds) s, live \(liveTook), refine \(pause.duration(to: clock.now)), voices \(stats.speakers) labels \(stats.diarizerSpeakers) after \(Set(refined.values).count), peak \(usage.ru_maxrss / 1_048_576) MB, failed \(stats.failed)")
    }
}
