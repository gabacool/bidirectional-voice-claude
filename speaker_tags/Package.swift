// swift-tools-version: 6.0
import PackageDescription

// speaker-tags: the voice service's helper that says who spoke each line of a live translation.
let package = Package(
    name: "speaker-tags",
    platforms: [.macOS(.v15)],
    dependencies: [.package(url: "https://github.com/soniqo/speech-swift.git", exact: "0.0.30")],
    targets: [
        .executableTarget(name: "speaker-tags", dependencies: [
            .product(name: "SpeechVAD", package: "speech-swift"),
            .product(name: "AudioCommon", package: "speech-swift"),
        ]),
    ]
)
