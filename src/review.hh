#pragma once
// Review of detected sleep events (spindle candidates and slow waves): accept/reject decisions, saved
// next to the recording as <stem>-review.csv after every decision, and an export of the accepted events
// as BrainVision markers (<stem>-reviewed.vhdr/.vmrk, pointing at the original .eeg).
//
// A decision is keyed by event kind, row label and the event's exact start and length in recording
// frames. The detectors are deterministic, so with the same montage every decision finds its event
// again; decisions whose event is no longer detected are kept in the file (and returned by stale()).
//
// Events the detectors missed can be added by hand: they are accepted rows with Source "manual", so a
// version without manual events reads them as accepted decisions whose event is no longer detected,
// keeps them and exports them.
#include <algorithm>
#include <cctype>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace EEG {

enum class Verdict : uint8_t { Unreviewed, Accepted, Rejected };

inline const char *verdictName(Verdict v) {
    return v == Verdict::Accepted ? "accepted" : v == Verdict::Rejected ? "rejected" : "unreviewed";
}

struct ReviewKey {
    std::string kind, row;
    uint64_t first = 0, length = 0;
    auto operator<=>(const ReviewKey &) const = default;
};

// One CSV row: the key, the verdict, and the other columns by name (times, stage, measurements).
struct ReviewRecord {
    ReviewKey key;
    Verdict verdict = Verdict::Unreviewed;
    std::map<std::string, std::string> values;
};

// Whether a record is an event added by hand rather than a decision on a detected one.
inline bool isManual(const ReviewRecord &record) {
    auto it = record.values.find("Source");
    return it != record.values.end() && it->second == "manual";
}

// Column order of the review file. StartFrame and LengthFrames identify the event; the rest describe it.
inline const std::vector<std::string> &reviewColumns() {
    static const std::vector<std::string> columns{
        "Kind",     "Row",         "Status",      "Source",  "Start",   "End",        "Duration",   "Stage",
        "Frequency", "Amplitude",  "RelPower",    "Peak",    "NegPeak", "MidCrossing", "PosPeak",   "ValNegPeak",
        "ValPosPeak", "PTP",       "Slope",       "SigmaPeak", "PhaseAtSigmaPeak", "ndPAC", "Spindle",
        "StartFrame", "LengthFrames"};
    return columns;
}

inline std::string csvField(const std::string &value) {
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string quoted = "\"";
    for (char c : value) {
        if (c == '"') quoted += '"';
        quoted += c;
    }
    return quoted + "\"";
}

// Splits one CSV line (RFC 4180 quoting, no embedded newlines).
inline std::vector<std::string> csvSplit(const std::string &line) {
    std::vector<std::string> fields(1);
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                fields.back() += '"';
                ++i;
            } else if (c == '"') {
                quoted = false;
            } else {
                fields.back() += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            fields.emplace_back();
        } else if (c != '\r') {
            fields.back() += c;
        }
    }
    return fields;
}

// The header a recording was opened from (a chosen .eeg or .vmrk maps to its .vhdr, as the reader does).
inline std::filesystem::path reviewHeader(const std::filesystem::path &selected) {
    auto header = selected;
    auto ext = selected.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".eeg" || ext == ".vmrk") header.replace_extension(".vhdr");
    return header;
}
inline std::filesystem::path reviewFile(const std::filesystem::path &selected) {
    const auto header = reviewHeader(selected);
    return header.parent_path() / (header.stem().string() + "-review.csv");
}

class ReviewStore {
  public:
    // Reads a review file; a missing file is an empty review. Returns an error message or "".
    std::string load(const std::filesystem::path &path) {
        decided.clear();
        std::ifstream in(path, std::ios::binary);
        if (!in) return std::filesystem::exists(path) ? "cannot read " + path.filename().string() : "";
        std::string line;
        if (!std::getline(in, line)) return "";
        const auto header = csvSplit(line);
        std::map<std::string, size_t> at;
        for (size_t i = 0; i < header.size(); ++i) at[header[i]] = i;
        for (const char *need : {"Kind", "Row", "Status", "StartFrame", "LengthFrames"}) {
            if (!at.contains(need)) return path.filename().string() + " has no " + need + " column";
        }
        while (std::getline(in, line)) {
            if (line.empty() || line == "\r") continue;
            const auto fields = csvSplit(line);
            auto get = [&](const std::string &name) { return at[name] < fields.size() ? fields[at[name]] : ""; };
            ReviewRecord record;
            try {
                record.key = {get("Kind"), get("Row"), std::stoull(get("StartFrame")), std::stoull(get("LengthFrames"))};
            } catch (const std::exception &) {
                return path.filename().string() + " has an unreadable row";
            }
            const auto status = get("Status");
            record.verdict = status == "accepted" ? Verdict::Accepted : status == "rejected" ? Verdict::Rejected
                                                                                            : Verdict::Unreviewed;
            if (record.verdict == Verdict::Unreviewed) continue;
            for (const auto &[name, index] : at) {
                if (index < fields.size()) record.values[name] = fields[index];
            }
            decided[record.key] = std::move(record);
        }
        return "";
    }
    Verdict verdict(const ReviewKey &key) const {
        auto it = decided.find(key);
        return it == decided.end() ? Verdict::Unreviewed : it->second.verdict;
    }
    // Records a decision for an event described by `record` (its verdict is replaced by `v`).
    void set(ReviewRecord record, Verdict v) {
        if (v == Verdict::Unreviewed) {
            decided.erase(record.key);
            return;
        }
        record.verdict = v;
        decided[record.key] = std::move(record);
    }
    // Adds an event marked by hand (accepted, Source "manual").
    void add(ReviewRecord record) {
        record.values["Source"] = "manual";
        set(std::move(record), Verdict::Accepted);
    }
    bool remove(const ReviewKey &key) { return decided.erase(key) > 0; }
    const ReviewRecord *find(const ReviewKey &key) const {
        auto it = decided.find(key);
        return it == decided.end() ? nullptr : &it->second;
    }
    // The events added by hand, in key order.
    std::vector<ReviewRecord> manual() const {
        std::vector<ReviewRecord> out;
        for (const auto &[key, record] : decided) {
            if (isManual(record)) out.push_back(record);
        }
        return out;
    }
    bool empty() const { return decided.empty(); }
    // Decisions whose event is not among `current`.
    std::vector<ReviewRecord> stale(const std::set<ReviewKey> &current) const {
        std::vector<ReviewRecord> out;
        for (const auto &[key, record] : decided) {
            if (!current.contains(key)) out.push_back(record);
        }
        return out;
    }
    // Writes every current event with its verdict, then the stale decisions, sorted by start, through a
    // temporary file so a failed write leaves the previous review intact. Returns an error or "".
    std::string save(const std::filesystem::path &path, std::vector<ReviewRecord> current) const {
        std::set<ReviewKey> keys;
        for (auto &record : current) {
            record.verdict = verdict(record.key);
            keys.insert(record.key);
        }
        for (auto &record : stale(keys)) current.push_back(record);
        std::stable_sort(current.begin(), current.end(), [](const auto &a, const auto &b) {
            return a.key.first != b.key.first ? a.key.first < b.key.first : a.key < b.key;
        });
        auto temporary = path;
        temporary += ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) return "cannot write in " + path.parent_path().string();
            const auto &columns = reviewColumns();
            for (size_t i = 0; i < columns.size(); ++i) out << (i ? "," : "") << columns[i];
            out << "\n";
            for (const auto &record : current) {
                auto values = record.values;
                values["Kind"] = record.key.kind;
                values["Row"] = record.key.row;
                values["Status"] = verdictName(record.verdict);
                values["StartFrame"] = std::to_string(record.key.first);
                values["LengthFrames"] = std::to_string(record.key.length);
                for (size_t i = 0; i < columns.size(); ++i) {
                    auto it = values.find(columns[i]);
                    out << (i ? "," : "") << csvField(it == values.end() ? "" : it->second);
                }
                out << "\n";
            }
            if (!out) return "cannot write " + temporary.filename().string();
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (error) return "cannot replace " + path.filename().string() + ": " + error.message();
        return "";
    }

  private:
    std::map<ReviewKey, ReviewRecord> decided;
};

// A span marker for the reviewed recording, in zero-based recording frames.
struct ReviewMarker {
    std::string description;
    uint64_t first = 0, length = 1;
};

// Writes <stem>-reviewed.vhdr and .vmrk next to the header: the header with MarkerFile pointing at the
// new marker file (the data file is shared), and the original markers followed by `markers` as Comment
// markers on all channels. Line endings follow the original files. Returns an error or "".
inline std::string exportReviewed(const std::filesystem::path &selected, const std::vector<ReviewMarker> &markers,
                                  std::filesystem::path *written = nullptr) {
    namespace fs = std::filesystem;
    const auto header = reviewHeader(selected);
    auto readLines = [](const fs::path &path, std::vector<std::string> &lines, std::string &newline) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        std::stringstream buffer;
        buffer << in.rdbuf();
        const std::string text = buffer.str();
        newline = text.find("\r\n") != std::string::npos ? "\r\n" : "\n";
        std::string line;
        std::istringstream stream(text);
        while (std::getline(stream, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(line);
        }
        return true;
    };
    std::vector<std::string> vhdr;
    std::string vhdrNewline;
    if (!readLines(header, vhdr, vhdrNewline)) return "cannot read " + header.filename().string();
    const std::string stem = header.stem().string() + "-reviewed";
    const fs::path outHeader = header.parent_path() / (stem + ".vhdr");
    const fs::path outMarkers = header.parent_path() / (stem + ".vmrk");
    if (fs::exists(outHeader) && fs::equivalent(outHeader, header)) return "the reviewed copy is the open recording";

    // Header: point MarkerFile at the new marker file (adding it after DataFile when missing).
    std::string originalMarkers, dataFile;
    bool common = false, replaced = false;
    size_t dataLine = vhdr.size();
    for (size_t i = 0; i < vhdr.size(); ++i) {
        const auto &line = vhdr[i];
        if (line.starts_with("[")) common = line.starts_with("[Common Infos]");
        if (!common) continue;
        if (line.starts_with("DataFile=")) {
            dataFile = line.substr(9);
            dataLine = i;
        } else if (line.starts_with("MarkerFile=")) {
            originalMarkers = line.substr(11);
            vhdr[i] = "MarkerFile=" + stem + ".vmrk";
            replaced = true;
        }
    }
    if (!replaced) {
        if (dataLine == vhdr.size()) return header.filename().string() + " has no DataFile";
        vhdr.insert(vhdr.begin() + long(dataLine) + 1, "MarkerFile=" + stem + ".vmrk");
    }

    // Markers: the original file, or a new one, with the reviewed markers after its last marker.
    std::vector<std::string> vmrk;
    std::string vmrkNewline = vhdrNewline;
    if (originalMarkers.empty() || !readLines(header.parent_path() / originalMarkers, vmrk, vmrkNewline)) {
        vmrk = {"Brain Vision Data Exchange Marker File, Version 1.0", "", "[Common Infos]", "Codepage=UTF-8",
                "DataFile=" + dataFile, "", "[Marker Infos]"};
    }
    size_t section = vmrk.size(), insertAt = vmrk.size(), highest = 0;
    for (size_t i = 0; i < vmrk.size(); ++i) {
        const auto &line = vmrk[i];
        if (line.starts_with("[")) {
            if (section != vmrk.size() && insertAt == vmrk.size()) insertAt = i;
            if (line.starts_with("[Marker Infos]")) {
                section = i;
                insertAt = vmrk.size();
            }
        }
        if (line.starts_with("Mk")) {
            const auto eq = line.find('=');
            try {
                highest = std::max<size_t>(highest, std::stoul(line.substr(2, eq - 2)));
            } catch (const std::exception &) {
            }
        }
    }
    if (section == vmrk.size()) {
        vmrk.push_back("[Marker Infos]");
        insertAt = vmrk.size();
    }
    // Insert after the section's last non-blank line.
    while (insertAt > section + 1 && vmrk[insertAt - 1].empty()) --insertAt;
    std::vector<std::string> added;
    for (const auto &marker : markers) {
        std::string description = marker.description;
        for (size_t p; (p = description.find(',')) != std::string::npos;) description.replace(p, 1, "\\1");
        added.push_back("Mk" + std::to_string(++highest) + "=Comment," + description + "," +
                        std::to_string(marker.first + 1) + "," + std::to_string(std::max<uint64_t>(1, marker.length)) +
                        ",0");
    }
    vmrk.insert(vmrk.begin() + long(insertAt), added.begin(), added.end());

    auto writeLines = [](const fs::path &path, const std::vector<std::string> &lines, const std::string &newline) {
        auto temporary = path;
        temporary += ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) return std::string("cannot write in ") + path.parent_path().string();
            for (const auto &line : lines) out << line << newline;
            if (!out) return std::string("cannot write ") + temporary.filename().string();
        }
        std::error_code error;
        fs::rename(temporary, path, error);
        return error ? "cannot replace " + path.filename().string() + ": " + error.message() : std::string();
    };
    if (auto error = writeLines(outMarkers, vmrk, vmrkNewline); !error.empty()) return error;
    if (auto error = writeLines(outHeader, vhdr, vhdrNewline); !error.empty()) return error;
    if (written) *written = outHeader;
    return "";
}

// Merges overlapping spans (frames, length) of one description into single markers.
inline std::vector<ReviewMarker> mergeMarkers(std::vector<ReviewMarker> spans) {
    std::sort(spans.begin(), spans.end(), [](const auto &a, const auto &b) {
        return a.description != b.description ? a.description < b.description : a.first < b.first;
    });
    std::vector<ReviewMarker> out;
    for (const auto &s : spans) {
        if (!out.empty() && out.back().description == s.description && s.first < out.back().first + out.back().length) {
            out.back().length = std::max(out.back().first + out.back().length, s.first + s.length) - out.back().first;
        } else {
            out.push_back(s);
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    return out;
}

} // namespace EEG
