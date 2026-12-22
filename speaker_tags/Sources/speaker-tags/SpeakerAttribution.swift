import Foundation

/// One stretch of the diarizer's answer: `speaker` (arrival order within one run, 0 = the first voice) spoke from
/// `start` to `end`, in samples of the 16 kHz stream counted from the first sample the run heard.
public struct SpeakerTurn: Equatable, Sendable {
    public var start: Int
    public var end: Int
    public var speaker: Int

    public init(start: Int, end: Int, speaker: Int) {
        self.start = start
        self.end = end
        self.speaker = speaker
    }

    /// From the diarizer's seconds.
    public init(startSeconds: Double, endSeconds: Double, speaker: Int, sampleRate: Int = 16_000) {
        self.init(start: Int((startSeconds * Double(sampleRate)).rounded()),
                  end: Int((endSeconds * Double(sampleRate)).rounded()), speaker: speaker)
    }
}

/// Which speaker said an utterance. Pure: the app's tracker hands it the diarizer's turns and the utterance's span.
public enum SpeakerAttribution {
    /// Less speech than this inside the utterance (0.3 s at 16 kHz) is no answer: a breath, or the end of the previous
    /// speaker's turn that the utterance's lead-in caught.
    public static let minimumSamples = 4_800

    /// The speaker heard longest inside `span`, or nil when nobody spoke there for at least `minimum` samples. Overlapping
    /// speech counts for each voice; a tie goes to the speaker who started first.
    public static func dominant(in span: Range<Int>, turns: [SpeakerTurn], minimum: Int = minimumSamples) -> Int? {
        var heard: [Int: Int] = [:]
        var first: [Int: Int] = [:]
        for turn in turns {
            let overlap = min(turn.end, span.upperBound) - max(turn.start, span.lowerBound)
            guard overlap > 0 else { continue }
            heard[turn.speaker, default: 0] += overlap
            first[turn.speaker] = min(first[turn.speaker] ?? .max, max(turn.start, span.lowerBound))
        }
        let best = heard.max { lhs, rhs in
            lhs.value != rhs.value ? lhs.value < rhs.value : first[lhs.key, default: 0] > first[rhs.key, default: 0]
        }
        guard let best, best.value >= minimum else { return nil }
        return best.key
    }
}
