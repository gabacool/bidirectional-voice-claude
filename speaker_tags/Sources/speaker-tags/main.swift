import Foundation

let arguments = CommandLine.arguments.dropFirst()
let rest = Array(arguments.dropFirst())
switch (arguments.first, rest.count) {
case ("serve", 2): try await Server.run(rest)
case ("bench", 4...5): try await Bench.run(rest)
default:
    FileHandle.standardError.write(Data("""
        usage: speaker-tags serve <diarizer dir> <voiceprint dir>
               speaker-tags bench <diarizer dir> <voiceprint dir> <wav> <lines.json> [out.json]\n
        """.utf8))
    exit(2)
}
