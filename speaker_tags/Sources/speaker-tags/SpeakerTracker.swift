import Foundation
@preconcurrency import SpeechVAD

/// Who is speaking, for one run of live translation: hears the same 16 kHz stream as `QwenSpeechEngine` (its `audioTap`)
/// and answers, per utterance span, which voice said it. Speakers are numbered in the order they first said a line of this
/// run (0 = first); the numbers mean nothing in another run.
///
/// Two models: the diarizer says who spoke when (`SpeakerAttribution.dominant`), and voiceprints check it, because it can
/// take two similar voices for one, above all through a loudspeaker. Live, each line's 2 s windows (`VoiceWindows`, at most
/// four) go through the voiceprint model and `LiveVoices` compares them with the voices so far; after Stop
/// `VoiceClustering` compares all lines at once. A window's voiceprint is kept and used again after Stop.
///
/// The audio goes to Nemotron 3's streaming session every `pushSamples` (2 s): measured on the Mac, pushes of 0.1 s cost
/// a third of real time and pushes of 2 s under a tenth, with the same answers; a speaker is then known about 2.5 s after
/// they started. `speaker(for:)` waits until the diarizer has confirmed the end of the span, or the run finished.
///
/// `refine` diarizes the whole run again after it ended, with the offline window (27 s of new audio and 3.2 s of
/// lookahead per step against 2 s and 0.56 s live), which is more accurate. For it the run's audio is held in memory
/// (16-bit, 115 MB an hour, never on disk) until `refine`, `discard` or `close`.
///
/// Taken from the iPhone app (gabacool/ultima-ios 0634402, UltimaASR/SpeakerTracker.swift); the difference is the
/// recording in memory. `SpeakerAttribution.swift` and `SpeakerVoices.swift` are its files unchanged.
///
/// Threading: everything runs on the model's serial queue (`LoadedSpeakerModel.queue`, drained per work item: Core ML's
/// outputs are autoreleased and the queue is busy as long as the microphone is open).
final class SpeakerTracker: @unchecked Sendable {
    static let pushSamples = 32_000
    /// The audio kept for `refine`: four hours, about 460 MB.
    static let recordingLimit = 4 * 3600 * 16_000

    struct Stats: Sendable, Equatable {
        /// Seconds of audio heard and seconds the diarizer spent on it.
        var heardSeconds: Double
        var computeSeconds: Double
        /// Voices the lines got live, and how many of them the diarizer alone would have told apart.
        var speakers: Int
        var diarizerSpeakers: Int
        /// Voiceprints made (live and after Stop) and the seconds they took.
        var voiceprints: Int
        var voiceprintSeconds: Double
        var failed: Bool
    }

    private struct Waiter {
        let span: Range<Int>
        let done: CheckedContinuation<Int?, Never>
    }

    private let queue: DispatchQueue
    private let session: Nemotron3StreamingSession
    private let onFailure: @Sendable (Error) -> Void
    private let model: LoadedSpeakerModel
    private let makeVoiceprint: ([Float]) throws -> [Float]
    /// The run's audio, for `refine`; nil when it could not be created (then `refine` answers nothing).
    private var recording: [Int16]? = []
    // All below: on `queue` only.
    private var buffer: [Float] = []
    private var turns: [SpeakerTurn] = []
    private var confirmed = 0
    private var waiters: [Waiter] = []
    private var closed = false
    private var failed = false
    private var heard = 0
    private var compute: Duration = .zero
    private var voices = LiveVoices()
    private var labels: Set<Int> = []
    /// The newest audio, for the voiceprints of the lines still to be asked about; `recentStart` is the stream index of its
    /// first sample.
    private var recent: [Float] = []
    private var recentStart = 0
    private static let recentSamples = 60 * 16_000
    /// Voiceprints by the first sample of their window.
    private var prints: [Int: [Float]] = [:]
    private var printing: Duration = .zero

    /// A tracker for a new run. The session is made on the model's queue without blocking the caller (the queue may be
    /// busy refining the previous run). `onFailure` is called once, on the tracker's queue, when the diarizer fails; every
    /// answer is nil from then on.
    static func open(model: LoadedSpeakerModel,
                            onFailure: @escaping @Sendable (Error) -> Void = { _ in }) async throws -> SpeakerTracker {
        try await open(model: model, voiceprint: model.voiceprint, onFailure: onFailure)
    }

    /// `voiceprint` apart from the model, so a test can make it fail.
    static func open(model: LoadedSpeakerModel, voiceprint: @escaping ([Float]) throws -> [Float],
                     onFailure: @escaping @Sendable (Error) -> Void) async throws -> SpeakerTracker {
        let session = try await withCheckedThrowingContinuation { (done: CheckedContinuation<SessionBox, Error>) in
            model.queue.async {
                do {
                    done.resume(returning: SessionBox(try model.diarizer.makeStreamingSession(
                        coreEncoderFrames: 25, rightContextEncoderFrames: 7)))
                } catch { done.resume(throwing: error) }
            }
        }
        return SpeakerTracker(model: model, session: session.session, voiceprint: voiceprint, onFailure: onFailure)
    }

    private init(model: LoadedSpeakerModel, session: Nemotron3StreamingSession,
                 voiceprint: @escaping ([Float]) throws -> [Float], onFailure: @escaping @Sendable (Error) -> Void) {
        self.model = model
        makeVoiceprint = voiceprint
        queue = model.queue
        self.session = session
        self.onFailure = onFailure
    }

    /// The next samples of the stream, in order. Called on the speech engine's queue; only queues.
    func feed(_ samples: [Float]) {
        queue.async {
            guard !self.closed, !self.failed else { return }
            self.heard += samples.count
            self.buffer.append(contentsOf: samples)
            if self.buffer.count >= Self.pushSamples { self.push() }
        }
    }

    /// The speaker of the stream's samples `span` (`QwenSpeechEngine.lastUtteranceSpan()`), once the diarizer has
    /// confirmed them; nil when nobody spoke long enough there, or the diarizer failed.
    func speaker(for span: Range<Int>) async -> Int? {
        await withCheckedContinuation { done in
            queue.async {
                if self.closed || self.failed || self.confirmed >= span.upperBound {
                    done.resume(returning: self.answer(span))
                } else {
                    self.waiters.append(Waiter(span: span, done: done))
                }
            }
        }
    }

    /// The run is over: what is buffered is diarized to its end and every waiting question answered.
    func finish() {
        queue.async {
            guard !self.closed else { return }
            self.closed = true
            guard !self.failed else { return }
            if !self.buffer.isEmpty { self.push() }
            self.run { try self.session.finish() }
            self.answerWaiters()
        }
    }

    func stats() async -> Stats {
        await onQueue {
            Stats(heardSeconds: Double(self.heard) / 16_000, computeSeconds: Self.seconds(self.compute),
                  speakers: self.voices.count, diarizerSpeakers: self.labels.count,
                  voiceprints: self.prints.count, voiceprintSeconds: Self.seconds(self.printing), failed: self.failed)
        }
    }

    // MARK: on the queue

    private func push() {
        let audio = buffer
        buffer.removeAll(keepingCapacity: true)
        record(audio)
        recent.append(contentsOf: audio)
        if recent.count > Self.recentSamples {
            recentStart += recent.count - Self.recentSamples
            recent.removeFirst(recent.count - Self.recentSamples)
        }
        run { try self.session.push(audio: audio) }
        answerWaiters()
    }

    private func run(_ step: () throws -> DiarizationResult) {
        guard !failed else { return }
        let clock = ContinuousClock()
        let began = clock.now
        do {
            let result = try step()
            turns = result.segments.map {
                SpeakerTurn(startSeconds: Double($0.startTime), endSeconds: Double($0.endTime), speaker: $0.speakerId)
            }
            confirmed = session.confirmedThroughSample
        } catch {
            fail(error)
        }
        compute += began.duration(to: clock.now)
    }

    private func fail(_ error: Error) {
        guard !failed else { return }
        failed = true
        onFailure(error)
        queue.async { self.answerWaiters() }       // nothing more will be confirmed: whoever still waits gets nil
    }

    private func record(_ audio: [Float]) {
        guard let count = recording?.count else { return }
        guard count + audio.count <= Self.recordingLimit else {
            recording = nil            // too long to hold: the live tags go on, refine answers nothing
            return
        }
        recording?.append(contentsOf: audio.map { Int16(max(-1, min(1, $0)) * 32_767) })
    }

    private func answerWaiters() {
        let ready = closed || failed
        var still: [Waiter] = []
        for waiter in waiters {
            if ready || confirmed >= waiter.span.upperBound {
                waiter.done.resume(returning: answer(waiter.span))
            } else {
                still.append(waiter)
            }
        }
        waiters = still
    }

    /// Called once per line, in the lines' order: the voices learn from each.
    private func answer(_ span: Range<Int>) -> Int? {
        guard !failed, let label = SpeakerAttribution.dominant(in: span, turns: turns) else { return nil }
        labels.insert(label)
        do {
            let lineprints = try VoiceWindows.starts(in: span, speaker: label, turns: turns).compactMap { start in
                try voiceprint(at: start) { self.recentWindow(start) }
            }
            return voices.voice(label: label, prints: lineprints)
        } catch {
            fail(error)
            return nil
        }
    }

    private func recentWindow(_ start: Int) -> [Float]? {
        let from = start - recentStart
        guard from >= 0, from + VoiceWindows.length <= recent.count else { return nil }
        return Array(recent[from..<from + VoiceWindows.length])
    }

    /// The window's voiceprint, made at most once; nil when its audio is gone.
    private func voiceprint(at start: Int, audio: () throws -> [Float]?) throws -> [Float]? {
        if let known = prints[start] { return known }
        guard let window = try audio() else { return nil }
        let clock = ContinuousClock()
        let began = clock.now
        let print = try makeVoiceprint(window)
        printing += began.duration(to: clock.now)
        prints[start] = print
        return print
    }

    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    // MARK: refining

    /// After `finish()`: the whole run diarized again with the offline window, a step at a time on the queue (a new run's
    /// live audio is served between steps), then every line's voice found from all lines at once (`VoiceClustering`). The
    /// recording is removed afterwards. Spans with no answer are left out; a failure is reported (`onFailure`) and answers
    /// nothing, so the live tags stay.
    func refine(_ spans: [Int: Range<Int>]) async -> [Int: Int] {
        defer { discard() }
        guard let refining = await onQueue({ () -> RefineRun? in
            guard self.closed, !self.failed, let recording = self.recording else { return nil }
            self.recording = nil
            return self.trying { try RefineRun(model: self.model, audio: recording) }
        }) else { return [:] }
        while await onQueue({ self.trying { try refining.step() } ?? false }) {}
        guard let turns = await onQueue({ self.trying { try refining.finish() } }) else { return [:] }
        var ids: [Int] = []
        var lines: [VoiceClustering.Line] = []
        for (id, span) in spans.sorted(by: { $0.value.lowerBound < $1.value.lowerBound }) {
            guard let label = SpeakerAttribution.dominant(in: span, turns: turns) else { continue }
            let starts = VoiceWindows.starts(in: span, speaker: label, turns: turns)
            let lineprints = await onQueue {
                self.trying { try starts.compactMap { start in try self.voiceprint(at: start) { refining.window(start) } } }
            }
            guard let lineprints else { return [:] }
            ids.append(id)
            lines.append(VoiceClustering.Line(label: label, prints: lineprints))
        }
        return Dictionary(uniqueKeysWithValues: zip(ids, VoiceClustering.voices(lines)))
    }

    /// `work`'s answer; nil after a failure, now or earlier, which is reported.
    private func trying<T>(_ work: () throws -> T) -> T? {
        guard !failed else { return nil }
        do { return try work() } catch {
            fail(error)
            return nil
        }
    }

    /// Gives the run up: everything waiting is answered and nothing more is computed.
    func close() {
        queue.async {
            self.closed = true
            self.recording = nil
            self.buffer = []
            self.answerWaiters()
        }
    }

    /// Drops the run's recording without refining.
    func discard() {
        queue.async {
            self.recording = nil
        }
    }

    private func onQueue<T>(_ work: @escaping () -> T) async -> T {
        await withCheckedContinuation { done in queue.async { done.resume(returning: work()) } }
    }
}

/// Carries a new session from the model's queue to the caller (made and then only used on that queue).
private struct SessionBox: @unchecked Sendable {
    let session: Nemotron3StreamingSession
    init(_ session: Nemotron3StreamingSession) { self.session = session }
}

/// One refine pass: the recording read 30 s at a time into an offline-window session. On the tracker's queue only.
private final class RefineRun {
    static let readSamples = 480_000
    private let session: Nemotron3StreamingSession
    private let audio: [Int16]
    private var next = 0

    init(model: LoadedSpeakerModel, audio: [Int16]) throws {
        session = try model.diarizer.makeStreamingSession(coreEncoderFrames: 340, rightContextEncoderFrames: 40)
        self.audio = audio
    }

    /// Diarizes the next 30 s; false when the recording is used up.
    func step() throws -> Bool {
        guard next < audio.count else { return false }
        let end = min(next + Self.readSamples, audio.count)
        _ = try session.push(audio: samples(next..<end))
        next = end
        return true
    }

    func finish() throws -> [SpeakerTurn] {
        try session.finish().segments.map {
            SpeakerTurn(startSeconds: Double($0.startTime), endSeconds: Double($0.endTime), speaker: $0.speakerId)
        }
    }

    /// The recording's samples of one voiceprint window; nil past its end.
    func window(_ start: Int) -> [Float]? {
        guard start >= 0, start + VoiceWindows.length <= audio.count else { return nil }
        return samples(start..<start + VoiceWindows.length)
    }

    private func samples(_ range: Range<Int>) -> [Float] { audio[range].map { Float($0) / 32_768 } }
}
