#pragma once
// Recording-event colouring and filtering, and sleep stages. Platform-neutral; unit-tested in tests/dsp_test.cc.
#include "montage.hh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace EEG {
struct Color {
    double r, g, b;
};

// Qualitative colours readable on the dark plot background and distinct from trace colours.
// Amber comes first, so a recording's first event kind keeps the original marker colour.
inline const std::vector<Color> &eventPalette() {
    static const std::vector<Color> palette{
        {.95, .67, .26}, {.42, .70, 1.0}, {.95, .45, .63}, {.64, .86, .36},
        {.72, .56, .96}, {.98, .52, .36}, {.86, .76, .55}, {.95, .36, .36},
    };
    return palette;
}

// Line colours for overlaid series (PSD curves), starting with the trace cyan.
inline const std::vector<Color> &seriesPalette() {
    static const std::vector<Color> palette{
        {.43, .86, .81}, {.98, .60, .30}, {.55, .65, 1.0}, {.95, .45, .63}, {.70, .88, .38}, {.86, .62, .98},
        {.98, .85, .35}, {.40, .78, .98}, {.98, .45, .42}, {.75, .75, .75}, {.55, .92, .62}, {.98, .70, .82},
    };
    return palette;
}

// One colour per event kind, in order of first appearance. A kind is the type plus description
// (T0/T1/T2, S 1/S 2) unless a type has too many descriptions to tell apart; then the type alone.
// New Segment markers are neutral grey.
inline std::vector<Color> markerColors(const std::vector<std::string> &types,
                                       const std::vector<std::string> &descriptions) {
    std::map<std::string, std::set<std::string>> perType;
    for (size_t i = 0; i < types.size(); ++i) {
        perType[types[i]].insert(descriptions[i]);
    }
    std::map<std::string, size_t> assigned;
    std::vector<Color> colors;
    const auto &palette = eventPalette();
    for (size_t i = 0; i < types.size(); ++i) {
        if (types[i] == "New Segment") {
            colors.push_back({.62, .66, .70});
            continue;
        }
        const auto key = perType[types[i]].size() <= palette.size() ? types[i] + '\n' + descriptions[i] : types[i];
        auto [it, fresh] = assigned.try_emplace(key, assigned.size());
        colors.push_back(palette[it->second % palette.size()]);
    }
    return colors;
}

// Scored sleep stages, in hypnogram order from top to bottom. R&K stage 4 is merged into N3.
enum class Stage { None = -1, W, R, N1, N2, N3, Unscored };
constexpr int stageLevels = 5; // W, R, N1, N2, N3

// Recognises stage markers such as "Sleep stage N2" (EDF+/HMC), "Sleep stage 4" and "Sleep stage ?"
// (Sleep-EDF), "Stage 2", "Sleep_stage_R", or bare W, Wake, N1–N4, S1–S4, R or REM. Bare digits
// need a stage prefix. The description is used, or the type when the description is empty.
// Stimulus and Response markers are never stages.
inline Stage sleepStage(const std::string &type, const std::string &description) {
    if (type == "Stimulus" || type == "Response" || type == "New Segment") {
        return Stage::None;
    }
    std::string t = lower(trim(description.empty() ? type : description));
    bool prefixed = false;
    for (const char *prefix : {"sleep stage", "sleep_stage_", "sleepstage", "stage"}) {
        if (t.rfind(prefix, 0) == 0) {
            t = trim(t.substr(std::string(prefix).size()));
            prefixed = true;
            break;
        }
    }
    if (t == "w" || t == "wake") return Stage::W;
    if (t == "r" || t == "rem") return Stage::R;
    if (t == "n1" || t == "s1" || (prefixed && t == "1")) return Stage::N1;
    if (t == "n2" || t == "s2" || (prefixed && t == "2")) return Stage::N2;
    if (t == "n3" || t == "n4" || t == "s3" || t == "s4" || (prefixed && (t == "3" || t == "4"))) return Stage::N3;
    if ((prefixed && (t == "?" || t == "unknown" || t == "unscored" || t == "mt" || t == "movement")) ||
        t == "movement time" || t == "unscored") {
        return Stage::Unscored;
    }
    return Stage::None;
}
inline const char *stageName(Stage s) {
    switch (s) {
    case Stage::W: return "W";
    case Stage::R: return "R";
    case Stage::N1: return "N1";
    case Stage::N2: return "N2";
    case Stage::N3: return "N3";
    case Stage::Unscored: return "?";
    default: return "";
    }
}
// Fixed stage colours, used for the hypnogram and for stage spans in the traces.
inline Color stageColor(Stage s) {
    switch (s) {
    case Stage::W: return {.98, .78, .30};
    case Stage::R: return {.96, .40, .45};
    case Stage::N1: return {.55, .88, .95};
    case Stage::N2: return {.38, .62, 1.0};
    case Stage::N3: return {.62, .48, .98};
    default: return {.55, .58, .62};
    }
}

struct StageSpan {
    uint64_t start, length;
    Stage stage;
};
// Hypnogram spans from stage markers (zero-based positions), sorted by onset and clipped to the
// recording. A span ends at the next stage's onset at the latest; a point marker (size ≤ 1) lasts
// until the next stage marker, or `epoch` frames if it is the last. Touching spans of the same
// stage are merged.
inline std::vector<StageSpan> stageSpans(const std::vector<Stage> &stages, const std::vector<uint64_t> &positions,
                                         const std::vector<uint64_t> &lengths, uint64_t frames, uint64_t epoch) {
    std::vector<StageSpan> marks;
    for (size_t i = 0; i < stages.size(); ++i) {
        if (stages[i] != Stage::None && positions[i] < frames) {
            marks.push_back({positions[i], lengths[i], stages[i]});
        }
    }
    std::stable_sort(marks.begin(), marks.end(), [](auto &a, auto &b) { return a.start < b.start; });
    std::vector<StageSpan> spans;
    for (size_t i = 0; i < marks.size(); ++i) {
        const uint64_t next = i + 1 < marks.size() ? marks[i + 1].start : frames;
        uint64_t end = marks[i].length <= 1 ? (i + 1 < marks.size() ? next : marks[i].start + epoch)
                                            : marks[i].start + marks[i].length;
        end = std::min({end, next, frames});
        if (end <= marks[i].start) {
            continue;
        }
        if (!spans.empty() && spans.back().stage == marks[i].stage &&
            spans.back().start + spans.back().length == marks[i].start) {
            spans.back().length = end - spans.back().start;
        } else {
            spans.push_back({marks[i].start, end - marks[i].start, marks[i].stage});
        }
    }
    return spans;
}
// The stage scored at a frame, or None outside every span.
inline Stage stageAt(const std::vector<StageSpan> &spans, uint64_t frame) {
    auto it = std::upper_bound(spans.begin(), spans.end(), frame, [](uint64_t f, auto &s) { return f < s.start; });
    if (it == spans.begin()) return Stage::None;
    --it;
    return frame < it->start + it->length ? it->stage : Stage::None;
}

// BrainVision marker dates are YYYYMMDDhhmmssuuuuuu (New Segment). Returns false if malformed.
struct ClockDate {
    int year = 0, month = 0, day = 0;
    double secondsOfDay = 0;
};
inline bool parseMarkerDate(const std::string &text, ClockDate &out) {
    if (text.size() < 14 || text.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    auto num = [&](size_t at, size_t len) { return std::stoi(text.substr(at, len)); };
    out.year = num(0, 4), out.month = num(4, 2), out.day = num(6, 2);
    const int h = num(8, 2), m = num(10, 2), sec = num(12, 2);
    const double micro = text.size() >= 20 ? std::stod(text.substr(14, 6)) * 1e-6 : 0;
    if (out.month < 1 || out.month > 12 || out.day < 1 || out.day > 31 || h > 23 || m > 59 || sec > 60) {
        return false;
    }
    out.secondsOfDay = h * 3600.0 + m * 60.0 + sec + micro;
    return true;
}
// hh:mm:ss wall-clock text for seconds since midnight (wraps past midnight).
inline std::string clockText(double secondsOfDay) {
    long total = long(std::floor(secondsOfDay + 1e-6));
    total = ((total % 86400) + 86400) % 86400;
    char buffer[16];
    std::snprintf(buffer, sizeof buffer, "%02ld:%02ld:%02ld", total / 3600, total / 60 % 60, total % 60);
    return buffer;
}

// Comma-separated, case-insensitive tokens matched against type, description or full label.
// Inner spaces are significant ("R  1"); surrounding spaces are not. Empty shows everything.
inline std::vector<bool> markerFilter(const std::string &selection, const std::vector<std::string> &types,
                                      const std::vector<std::string> &descriptions,
                                      const std::vector<std::string> &labels) {
    std::vector<std::string> tokens;
    std::stringstream stream(selection);
    for (std::string item; std::getline(stream, item, ',');) {
        auto a = item.find_first_not_of(" \t"), b = item.find_last_not_of(" \t");
        if (a != std::string::npos) {
            tokens.push_back(lower(item.substr(a, b - a + 1)));
        }
    }
    std::vector<bool> shown(types.size(), tokens.empty());
    for (size_t i = 0; i < types.size() && !tokens.empty(); ++i) {
        for (const auto &t : tokens) {
            if (t == lower(types[i]) || t == lower(descriptions[i]) || t == lower(labels[i])) {
                shown[i] = true;
            }
        }
    }
    return shown;
}
} // namespace EEG
