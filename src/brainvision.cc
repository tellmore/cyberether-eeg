#include "brainvision.hh"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace eeg {
namespace {
using Fields = std::map<std::string, std::string>;
using Sections = std::map<std::string, Fields>;
std::string trim(std::string s) {
    auto a = s.find_first_not_of(" \t\r\n");
    return a == s.npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}
// Byte-wise Latin-1 to UTF-8. Windows-1252 differs only in 0x80–0x9F (typographic punctuation),
// which BrainVision fields rarely use; those bytes become the matching C1 code points.
std::string latin1(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c < 0x80) {
            out += char(c);
        } else {
            out += char(0xC0 | (c >> 6));
            out += char(0x80 | (c & 0x3F));
        }
    }
    return out;
}
Sections parse(const std::filesystem::path &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open " + path.string());
    }
    Sections sections;
    std::string line, section;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.starts_with('[') && line.ends_with(']')) {
            section = line.substr(1, line.size() - 2);
        } else if (!section.empty() && !line.starts_with(';')) {
            auto eq = line.find('=');
            if (eq != line.npos) {
                sections[section][trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
            }
        }
    }
    if (in.bad()) {
        throw std::runtime_error("Read error in " + path.string());
    }
    // BrainVision files declare Codepage=UTF-8 or ANSI (Windows-1252). Convert ANSI text to UTF-8 so
    // channel names, units such as µV, and marker descriptions compare and display the same either way.
    auto common = sections.find("Common Infos");
    if (common != sections.end()) {
        auto codepage = common->second.find("Codepage");
        if (codepage != common->second.end() && codepage->second == "ANSI") {
            Sections converted;
            for (auto &[name, fields] : sections) {
                for (auto &[key, value] : fields) converted[latin1(name)][latin1(key)] = latin1(value);
            }
            return converted;
        }
    }
    return sections;
}
const std::string &field(const Fields &f, const std::string &key) {
    auto it = f.find(key);
    if (it == f.end() || it->second.empty()) {
        throw std::runtime_error("Missing BrainVision field " + key);
    }
    return it->second;
}
std::vector<std::string> split(const std::string &s) {
    std::vector<std::string> values;
    size_t start = 0;
    for (;;) {
        auto end = s.find(',', start);
        auto value = trim(s.substr(start, end - start));
        for (size_t i = 0; (i = value.find("\\1", i)) != value.npos; ++i) {
            value.replace(i, 2, ",");
        }
        values.push_back(value);
        if (end == s.npos) {
            return values;
        }
        start = end + 1;
    }
}
uint64_t integer(const std::string &s) {
    uint64_t n;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (error != std::errc{} || end != s.data() + s.size()) {
        throw std::runtime_error("Invalid integer: " + s);
    }
    return n;
}
double number(const std::string &s) {
    size_t end;
    double result = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(result)) {
        throw std::runtime_error("Invalid number: " + s);
    }
    return result;
}
double unitScale(const std::string &unit) {
    if (unit == "µV" || unit == "μV" || unit == "uV") {
        return 1;
    }
    if (unit == "mV") {
        return 1e3;
    }
    if (unit == "V") {
        return 1e6;
    }
    if (unit == "nV") {
        return 1e-3;
    }
    throw std::runtime_error("Unsupported voltage unit: " + unit);
}
} // namespace

Recording::Recording(const std::filesystem::path &selected) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    auto header = selected;
    auto ext = selected.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext == ".eeg" || ext == ".vmrk") {
        header.replace_extension(".vhdr");
    } else if (ext != ".vhdr") {
        throw std::runtime_error("Selected " + selected.filename().string() +
                                 ". In Recording, choose a BrainVision .vhdr header.");
    }
    auto sections = parse(header);
    auto &common = sections["Common Infos"];
    auto &binary = sections["Binary Infos"];
    if (!common.contains("DataFormat") || common.at("DataFormat").empty()) {
        throw std::runtime_error(header.string() + ": [Common Infos] has no DataFormat. "
                                 "Choose the original BrainVision .vhdr header.");
    }
    if (ext != ".vhdr" && !std::filesystem::equivalent(
            selected, header.parent_path() / field(common, ext == ".eeg" ? "DataFile" : "MarkerFile"))) {
        throw std::runtime_error("The matching header references a different companion. Choose the .vhdr directly.");
    }
    if (field(common, "DataFormat") != "BINARY" || field(common, "DataOrientation") != "MULTIPLEXED" ||
        field(binary, "BinaryFormat") != "IEEE_FLOAT_32" ||
        (binary.contains("UseBigEndianOrder") && binary.at("UseBigEndianOrder") != "NO")) {
        throw std::runtime_error(
            "Supported BrainVision layout: little-endian multiplexed IEEE_FLOAT_32.");
    }
    auto count = integer(field(common, "NumberOfChannels"));
    double interval = number(field(common, "SamplingInterval"));
    rate = 1e6 / interval;
    if (!count || count > 4096 || interval <= 0 || !std::isfinite(rate)) {
        throw std::runtime_error("Invalid sampling interval or channel count.");
    }
    for (size_t i = 1; i <= count; ++i) {
        auto fields = split(field(sections["Channel Infos"], "Ch" + std::to_string(i)));
        if (fields[0].empty()) {
            throw std::runtime_error("Incomplete channel description.");
        }
        // Format: Name,Reference,Resolution,Unit. A blank or missing resolution means 1, and a
        // blank or missing unit means µV.
        const bool hasResolution = fields.size() > 2 && !fields[2].empty();
        const bool hasUnit = fields.size() > 3 && !fields[3].empty();
        double scale = (hasResolution ? number(fields[2]) : 1.0) * (hasUnit ? unitScale(fields[3]) : 1.0);
        if (scale <= 0 || !std::isfinite(scale)) {
            throw std::runtime_error("Invalid channel resolution.");
        }
        channels.push_back({fields[0], fields.size() > 1 ? fields[1] : "", scale});
    }
    auto dataPath = header.parent_path() / field(common, "DataFile");
    data.open(dataPath, std::ios::binary);
    if (!data) {
        throw std::runtime_error("Cannot open " + dataPath.string());
    }
    auto bytes = std::filesystem::file_size(dataPath);
    if (!bytes || bytes % (count * sizeof(float))) {
        throw std::runtime_error("Empty or truncated EEG frame.");
    }
    frames = bytes / (count * sizeof(float));
    auto annotations = parse(header.parent_path() / field(common, "MarkerFile"));
    for (const auto &[key, value] : annotations["Marker Infos"]) {
        if (!key.starts_with("Mk")) {
            continue;
        }
        auto fields = split(value);
        if (fields.size() < 5) {
            throw std::runtime_error("Incomplete marker " + key);
        }
        auto markerInteger = [&](size_t index, const char* name) {
            try {
                return integer(fields[index]);
            } catch (const std::exception&) {
                throw std::runtime_error("Invalid marker " + key + " " + name + ": " + fields[index]);
            }
        };
        auto position = markerInteger(2, "position");
        auto len = markerInteger(3, "size");
        // Some BrainVision exporters use -1 for an unspecified/global channel.
        // Internally 0 denotes all channels; positions and lengths remain unsigned.
        auto channel = fields[4] == "-1" ? uint64_t{0} : markerInteger(4, "channel");
        if (!position || position > frames || channel > count) {
            throw std::runtime_error("Invalid marker " + key);
        }
        auto label = fields[0] + (fields[1].empty() ? "" : " " + fields[1]);
        markers.push_back({label, fields[0], fields[1], fields.size() > 5 ? fields[5] : "", position - 1,
                           std::min(std::max<uint64_t>(1, len), frames - position + 1), channel});
    }
    std::stable_sort(markers.begin(), markers.end(), [](auto &a, auto &b) { return a.first < b.first; });
}

size_t Recording::read(uint64_t first, size_t width, float *output) {
    if (first > frames || width > (1u << 25) / channels.size()) {
        throw std::runtime_error("EEG window out of range.");
    }
    size_t valid = std::min<uint64_t>(frames - first, width);
    scratch.resize(valid * channels.size());
    data.clear();
    data.seekg(static_cast<std::streamoff>(first * channels.size() * sizeof(float)));
    if (!data.read(reinterpret_cast<char *>(scratch.data()), scratch.size() * sizeof(float))) {
        throw std::runtime_error(
            "Cannot read EEG window. Check that the data file is available locally.");
    }
    for (size_t c = 0; c < channels.size(); ++c) {
        float *row = output + c * width;
        for (size_t t = 0; t < valid; ++t) {
            row[t] = scratch[t * channels.size() + c] * channels[c].microvoltsPerUnit;
        }
        std::fill(row + valid, row + width, std::numeric_limits<float>::quiet_NaN());
    }
    return valid;
}
} // namespace eeg
