import Foundation
@preconcurrency import SpeechVAD

/// The two loaded models: NVIDIA's Nemotron 3 Diarization (who spoke when) and WeSpeaker ResNet34 (voiceprints that catch
/// two people the diarizer took for one). Both Core ML, on the Neural Engine and CPU, so the GPU stays free for speech.
final class LoadedSpeakerModel: @unchecked Sendable {
    let diarizer: Nemotron3Diarizer
    private let voiceprints: WeSpeakerModel
    /// One step at a time: the Core ML models are shared by every run. Drained per work item, or Core ML's autoreleased
    /// outputs pile up without end.
    let queue = DispatchQueue(label: "speaker-tags.models", qos: .userInitiated, autoreleaseFrequency: .workItem)

    init(diarizer: URL, voiceprints: URL) async throws {
        self.voiceprints = try await WeSpeakerModel.fromPretrained(engine: .coreml, cacheDir: voiceprints, offlineMode: true)
        self.diarizer = try Nemotron3Diarizer.fromCoreMLDirectory(diarizer, computeUnits: .cpuAndNeuralEngine)
    }

    /// The voiceprint of one window (`VoiceWindows.length` samples). On `queue` only.
    func voiceprint(_ window: [Float]) throws -> [Float] {
        let print = voiceprints.embed(audio: window, sampleRate: 16_000)
        // speech-swift answers a failed prediction with zeros.
        guard print.contains(where: { $0 != 0 }), print.allSatisfy(\.isFinite) else { throw SpeakerModelError.voiceprintFailed }
        return print
    }
}

enum SpeakerModelError: LocalizedError {
    case voiceprintFailed
    var errorDescription: String? { "The voiceprint model gave no answer." }
}
