#pragma once
// Channel kinds and display rows. Platform-neutral; unit-tested in tests/dsp_test.cc.
#include "dsp.hh"
#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace EEG {
enum class Kind { EEG, EOG, EMG, ECG, Misc };

inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}
inline const char *kindName(Kind k) {
    switch (k) {
    case Kind::EOG: return "eog";
    case Kind::EMG: return "emg";
    case Kind::ECG: return "ecg";
    case Kind::Misc: return "misc";
    default: return "eeg";
    }
}
inline bool parseKind(const std::string &tag, Kind &kind) {
    for (Kind k : {Kind::EEG, Kind::EOG, Kind::EMG, Kind::ECG, Kind::Misc}) {
        if (lower(tag) == kindName(k)) {
            kind = k;
            return true;
        }
    }
    return false;
}
// Common sleep/ERP naming conventions. Unknown names are EEG; tag a row to override.
inline Kind inferKind(const std::string &name) {
    const auto n = lower(name);
    auto has = [&](const char *part) { return n.find(part) != std::string::npos; };
    if (has("eog") || n == "loc" || n == "roc" || n == "e1" || n == "e2" || n == "le" || n == "re") {
        return Kind::EOG;
    }
    if (has("emg") || has("chin") || has("ment")) {
        return Kind::EMG;
    }
    if (has("ecg") || has("ekg")) {
        return Kind::ECG;
    }
    if (n.starts_with("aux") || has("resp") || has("sao2") || has("spo2") || has("trig") || has("status")) {
        return Kind::Misc;
    }
    return Kind::EEG;
}

// Display filter presets. Sleep follows AASM recommended bands per signal type.
inline FilterSpec presetFilter(const std::string &preset, Kind kind, const FilterSpec &custom) {
    if (preset == "sleep") {
        switch (kind) {
        case Kind::EMG: return {10, 100, custom.notchHz};
        case Kind::ECG: return {0.3, 70, custom.notchHz};
        case Kind::Misc: return {0, 0, 0};
        default: return {0.3, 35, custom.notchHz};
        }
    }
    if (preset == "erp") {
        return kind == Kind::Misc ? FilterSpec{} : FilterSpec{0.1, 30, custom.notchHz};
    }
    if (preset == "custom") {
        return custom;
    }
    return {}; // raw
}
} // namespace EEG
