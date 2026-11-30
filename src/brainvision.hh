#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace eeg {
struct Channel {
    std::string name, reference;
    double microvoltsPerUnit;
};
struct Marker {
    std::string label, type, description, date; // date: BrainVision YYYYMMDDhhmmssuuuuuu, if any
    uint64_t first, length, channel; // Zero-based frame. BrainVision channel 0 means all.
};

class Recording {
  public:
    explicit Recording(const std::filesystem::path &header);
    size_t read(uint64_t first, size_t width, float *channelMajor);
    std::vector<Channel> channels;
    std::vector<Marker> markers;
    double rate;
    uint64_t frames;

  private:
    std::ifstream data;
    std::vector<float> scratch;
};
} // namespace eeg
