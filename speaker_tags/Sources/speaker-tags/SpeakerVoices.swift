import Foundation

/// Which stretches of a line are clean enough for a voiceprint: 2 s windows where the line's own speaker talks and nobody
/// else does. They lie on a fixed 0.5 s grid of the stream, so a window computed live can be used again after Stop.
public enum VoiceWindows {
    public static let length = 32_000
    public static let step = 8_000
    /// A line's voice is known well enough from this many windows; more only costs time.
    public static let perLine = 4
    /// Of a window: at least this much is the speaker's, and less than `othersMax` is anybody else's (0.1 s).
    static let ownMin = 27_200
    static let othersMax = 1_600

    /// The first samples of the windows of `speaker` inside `span`, not overlapping, in order.
    public static func starts(in span: Range<Int>, speaker: Int, turns: [SpeakerTurn]) -> [Int] {
        let near = turns.filter { $0.end > span.lowerBound && $0.start < span.upperBound }
        var starts: [Int] = []
        var at = (span.lowerBound + step - 1) / step * step
        while at + length <= span.upperBound, starts.count < perLine {
            if isClean(at, speaker: speaker, turns: near) {
                starts.append(at)
                at += length
            } else {
                at += step
            }
        }
        return starts
    }

    private static func isClean(_ start: Int, speaker: Int, turns: [SpeakerTurn]) -> Bool {
        var own = 0, others = 0
        for turn in turns {
            let overlap = max(0, min(turn.end, start + length) - max(turn.start, start))
            if turn.speaker == speaker { own += overlap } else { others += overlap }
        }
        return own >= ownMin && others < othersMax
    }
}

/// Arithmetic on voiceprints (one vector per window, any length; compared by cosine similarity: 1 = same direction).
enum Voiceprint {
    static func sum(_ prints: [[Float]]) -> [Float] {
        guard var total = prints.first else { return [] }
        for print in prints.dropFirst() { for i in total.indices { total[i] += print[i] } }
        return total
    }

    static func unit(_ vector: [Float]) -> [Float] {
        let norm = vector.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
        return norm > 0 ? vector.map { $0 / norm } : vector
    }

    static func dot(_ lhs: [Float], _ rhs: [Float]) -> Float {
        var total: Float = 0
        for i in 0..<min(lhs.count, rhs.count) { total += lhs[i] * rhs[i] }
        return total
    }
}

/// The voices of a running translation, line by line: the diarizer's label checked against voiceprints. The diarizer can
/// give two people one label (similar voices through one loudspeaker); a line whose voiceprint is unlike everything heard
/// under its label is then a new voice. Voices are numbered in the order they first said a line (0 = first).
///
/// Thresholds: chosen on a five-person TV panel (clean, and as played through a loudspeaker) and ten minutes each of four
/// AliMeeting and AISHELL-4 meetings (README, Speaker tags). One person against themselves is about 0.55-0.7 per window and
/// higher per line, two people about 0.2-0.35.
public struct LiveVoices: Sendable {
    /// At least this similar to a voice of the line's own label: that voice.
    static let sameLabel: Float = 0.4
    /// At least this similar to a voice of another label: the diarizer's label was wrong.
    static let otherLabel: Float = 0.55
    /// A new voice under a label that already has one needs this many windows in the line.
    static let windowsForNewVoice = 2

    private struct Voice {
        let label: Int
        var sum: [Float]?           // nil: only lines too short for a voiceprint so far
    }

    private var voices: [Voice] = []
    private var latest: [Int: Int] = [:]        // label: the voice its last line got

    public init() {}

    public var count: Int { voices.count }

    /// The voice of the next line, which the diarizer gave to `label`; `prints` are the voiceprints of its windows.
    public mutating func voice(label: Int, prints: [[Float]]) -> Int {
        let voice = choose(label: label, prints: prints)
        latest[label] = voice
        return voice
    }

    private mutating func choose(label: Int, prints: [[Float]]) -> Int {
        guard !prints.isEmpty else { return latest[label] ?? add(label, nil) }
        let sum = Voiceprint.sum(prints)
        let line = Voiceprint.unit(sum)
        let likeness = voices.map { voice in voice.sum.map { Voiceprint.dot(line, Voiceprint.unit($0)) } }
        func best(where matches: (Voice) -> Bool) -> (index: Int, likeness: Float)? {
            voices.indices.filter { matches(voices[$0]) }
                .compactMap { index in likeness[index].map { (index, $0) } }
                .max { $0.1 < $1.1 }
        }
        let own = best { $0.label == label }
        if let own, own.likeness >= Self.sameLabel { return learn(own.index, sum) }
        if let other = best(where: { $0.label != label }), other.likeness >= Self.otherLabel { return learn(other.index, sum) }
        if let blank = voices.indices.first(where: { voices[$0].label == label && voices[$0].sum == nil }) { return learn(blank, sum) }
        guard let own else { return add(label, sum) }
        // Unlike its label's voices: a new voice, or too little to say so (and then nothing to learn from either).
        return prints.count >= Self.windowsForNewVoice ? add(label, sum) : own.index
    }

    private mutating func add(_ label: Int, _ sum: [Float]?) -> Int {
        voices.append(Voice(label: label, sum: sum))
        return voices.count - 1
    }

    private mutating func learn(_ index: Int, _ sum: [Float]) -> Int {
        voices[index].sum = voices[index].sum.map { Voiceprint.sum([$0, sum]) } ?? sum
        return index
    }
}

/// The voices of a finished run, from all its lines at once: every diarizer label whose lines fall into clearly different
/// voices is split, labels with one and the same voice are joined, and a line much more like another voice moves there.
public enum VoiceClustering {
    public struct Line: Sendable {
        public var label: Int
        public var prints: [[Float]]

        public init(label: Int, prints: [[Float]]) {
            self.label = label
            self.prints = prints
        }
    }

    /// Lines of one label stay together at this average similarity or more.
    static let sameVoice: Float = 0.4
    /// A voice split off a label needs this many windows (about 10 s of clean speech): a cough or a laugh is nobody new.
    static let windowsForVoice = 5
    /// Two labels at least this similar as a whole are one person.
    static let joinLabels: Float = 0.7
    /// A line moves to another voice only when it is more like it by this much.
    static let moveMargin: Float = 0.1

    /// The voice of each line, in the lines' order; voices are numbered in the order they first said a line.
    public static func voices(_ lines: [Line]) -> [Int] {
        let sums = lines.map { Voiceprint.sum($0.prints) }
        let units = sums.map(Voiceprint.unit)
        let printed = lines.indices.filter { !lines[$0].prints.isEmpty }
        var groups: [[Int]] = []
        for label in Set(lines.map(\.label)).sorted() {
            let own = printed.filter { lines[$0].label == label }
            guard !own.isEmpty else { continue }
            let split = clusters(own, units: units).filter { cluster in
                cluster.reduce(0) { $0 + lines[$1].prints.count } >= windowsForVoice
            }
            groups += split.isEmpty ? [own] : split
        }
        func center(_ group: [Int]) -> [Float] { Voiceprint.unit(Voiceprint.sum(group.map { sums[$0] })) }
        join(&groups, center: center)

        let centers = groups.map(center)
        var home = [Int?](repeating: nil, count: lines.count)
        for (index, group) in groups.enumerated() { for line in group { home[line] = index } }
        for line in printed {
            let likeness = centers.map { Voiceprint.dot(units[line], $0) }
            guard let best = likeness.indices.max(by: { likeness[$0] < likeness[$1] }) else { continue }
            if let own = home[line], likeness[best] <= likeness[own] + moveMargin { continue }
            home[line] = best
        }
        return numbered(lines, home: home, printed: printed, groups: groups.count)
    }

    /// Lines too short for a voiceprint go with the nearest line of their label; a label with none keeps a voice of its own.
    private static func numbered(_ lines: [Line], home: [Int?], printed: [Int], groups: Int) -> [Int] {
        var numbers: [Int: Int] = [:]
        return lines.indices.map { line in
            let nearest = printed.filter { lines[$0].label == lines[line].label }.min { abs($0 - line) < abs($1 - line) }
            let voice = home[line] ?? nearest.flatMap { home[$0] } ?? groups + lines[line].label
            if let number = numbers[voice] { return number }
            numbers[voice] = numbers.count
            return numbers.count - 1
        }
    }

    private static func join(_ groups: inout [[Int]], center: ([Int]) -> [Float]) {
        while groups.count > 1 {
            let centers = groups.map(center)
            var closest = joinLabels.nextDown
            var pair: (keep: Int, drop: Int)?
            for drop in groups.indices { for keep in 0..<drop {
                let likeness = Voiceprint.dot(centers[keep], centers[drop])
                if likeness > closest { (closest, pair) = (likeness, (keep, drop)) }
            } }
            guard let pair else { return }
            groups[pair.keep] += groups[pair.drop]
            groups.remove(at: pair.drop)
        }
    }

    /// Average-linkage clustering by nearest-neighbor chains (quadratic, the same tree as merging the closest pair each
    /// time), cut at `sameVoice`.
    static func clusters(_ items: [Int], units: [[Float]]) -> [[Int]] {
        let n = items.count
        guard n > 1 else { return [items] }
        var likeness = [Float](repeating: 0, count: n * n)
        for i in 0..<n { for j in 0..<i {
            let value = Voiceprint.dot(units[items[i]], units[items[j]])
            likeness[i * n + j] = value
            likeness[j * n + i] = value
        } }
        var members = items.map { [$0] }
        var active = Set(0..<n)
        var done: [[Int]] = []
        var chain: [Int] = []
        while let first = active.min() {
            if chain.isEmpty { chain.append(first) }
            let tip = chain[chain.count - 1]
            let previous = chain.count > 1 ? chain[chain.count - 2] : nil
            var next = previous
            for other in active.sorted() where other != tip {
                if next.map({ likeness[tip * n + other] > likeness[tip * n + $0] }) ?? true { next = other }
            }
            // The nearest neighbor of a chain only gets nearer: a tip with nobody near enough will never be merged.
            guard let next, likeness[tip * n + next] >= sameVoice else {
                done.append(members[tip])
                active.remove(tip)
                chain.removeLast()
                continue
            }
            guard next == previous else {
                chain.append(next)
                continue
            }
            let (a, b) = (Float(members[tip].count), Float(members[next].count))
            for other in active where other != tip && other != next {
                let value = (a * likeness[tip * n + other] + b * likeness[next * n + other]) / (a + b)
                likeness[next * n + other] = value
                likeness[other * n + next] = value
            }
            members[next] += members[tip]
            active.remove(tip)
            chain.removeLast(2)
        }
        return done
    }
}
