#pragma once
// Recording-event colouring and filtering. Platform-neutral; unit-tested in tests/dsp_test.cc.
#include "montage.hh"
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
