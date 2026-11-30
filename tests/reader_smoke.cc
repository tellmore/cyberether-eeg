#include "../src/brainvision.hh"
#include <iostream>
int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    eeg::Recording recording(argv[1]);
    std::vector<float> samples(recording.channels.size() * 1000);
    auto read = recording.read(0, 1000, samples.data());
    if (recording.markers.empty() || recording.markers.front().channel != 0 || !read) return 1;
    std::cout << "PASS: " << recording.channels.size() << " channels, " << recording.frames
              << " frames, " << recording.markers.size() << " markers; global first marker and samples loaded.\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
