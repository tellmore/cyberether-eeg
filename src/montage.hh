#pragma once
// Channel kinds and display rows. Platform-neutral; unit-tested in tests/dsp_test.cc.
#include "dsp.hh"
#include <algorithm>
#include <cctype>
#include <optional>
#include <sstream>
#include <stdexcept>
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

// One displayed row: a weighted sum of recording channels, optionally minus the common
// average of all EEG channels.
struct RowSpec {
    std::string label;
    std::vector<std::pair<size_t, double>> terms;
    bool minusAverage = false;
    Kind kind = Kind::EEG;
};

inline std::string trim(const std::string &s) {
    auto a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// Parses a Channels string: comma-separated items, each `Name`, `A-B` (bipolar), `A-avg`
// (common average of EEG channels), or `A-(B+C)/2` (mean of several, e.g. linked mastoids),
// optionally tagged `:eog`, `:emg`, `:ecg`, `:eeg` or `:misc`. Names containing '-' are
// matched whole first. Empty selects the first eight channels.
inline std::vector<RowSpec> parseMontage(const std::string &text, const std::vector<std::string> &names) {
    auto find = [&](const std::string &name) -> std::optional<size_t> {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == name) return i;
        }
        return std::nullopt;
    };
    std::vector<RowSpec> rows;
    if (trim(text).empty()) {
        for (size_t i = 0; i < std::min<size_t>(8, names.size()); ++i) {
            rows.push_back({names[i], {{i, 1.0}}, false, inferKind(names[i])});
        }
        return rows;
    }
    // Right-hand side of a derivation: a channel, avg, or (A+B+...)/n with n = count.
    auto reference = [&](const std::string &rhs, RowSpec &row) {
        if (lower(rhs) == "avg") {
            row.minusAverage = true;
            return true;
        }
        if (auto c = find(rhs)) {
            row.terms.push_back({*c, -1.0});
            return true;
        }
        if (rhs.size() > 2 && rhs.front() == '(') {
            auto close = rhs.find(')');
            if (close == std::string::npos) return false;
            std::vector<size_t> parts;
            std::stringstream inner(rhs.substr(1, close - 1));
            for (std::string part; std::getline(inner, part, '+');) {
                auto c = find(trim(part));
                if (!c) return false;
                parts.push_back(*c);
            }
            auto divisor = trim(rhs.substr(close + 1));
            if (parts.empty() || divisor != "/" + std::to_string(parts.size())) return false;
            for (size_t c : parts) row.terms.push_back({c, -1.0 / double(parts.size())});
            return true;
        }
        return false;
    };
    std::stringstream stream(text);
    for (std::string item; std::getline(stream, item, ',');) {
        item = trim(item);
        if (item.empty()) continue;
        RowSpec row;
        std::optional<Kind> tagged;
        if (auto colon = item.rfind(':'); colon != std::string::npos) {
            Kind k;
            if (parseKind(trim(item.substr(colon + 1)), k)) {
                tagged = k;
                item = trim(item.substr(0, colon));
            }
        }
        row.label = item;
        std::string primary;
        if (auto c = find(item)) {
            row.terms.push_back({*c, 1.0});
            primary = item;
        } else {
            for (size_t dash = item.find('-'); dash != std::string::npos; dash = item.find('-', dash + 1)) {
                auto lhs = trim(item.substr(0, dash)), rhs = trim(item.substr(dash + 1));
                auto c = find(lhs);
                RowSpec candidate = row;
                if (c && reference(rhs, candidate)) {
                    candidate.terms.insert(candidate.terms.begin(), {*c, 1.0});
                    row = candidate;
                    primary = lhs;
                    break;
                }
            }
        }
        if (primary.empty()) {
            throw std::runtime_error("Unknown EEG channel or derivation: " + item +
                                     ". Use Name, A-B, A-avg or A-(B+C)/2, optionally with :eog, :emg, :ecg or :misc.");
        }
        row.kind = tagged ? *tagged : inferKind(primary);
        rows.push_back(row);
    }
    if (rows.empty() || rows.size() > 24) {
        throw std::runtime_error("Select between 1 and 24 channels per view.");
    }
    return rows;
}

// Montage presets, resolved against the recording's electrode names. Missing electrodes are
// skipped; mastoid references fall back to the other side (AASM backup derivations), then to
// unreferenced channels.
inline std::string presetMontage(const std::string &preset, const std::vector<std::string> &names) {
    auto pick = [&](std::initializer_list<const char *> options) -> std::string {
        for (const char *o : options) {
            for (const auto &n : names) {
                if (lower(n) == lower(o)) return n;
            }
        }
        return "";
    };
    std::vector<std::string> items;
    auto add = [&](const std::string &item) {
        if (!item.empty()) items.push_back(item);
    };
    if (preset == "aasm") {
        const auto m1 = pick({"M1", "A1", "TP9", "T9"}), m2 = pick({"M2", "A2", "TP10", "T10"});
        auto derive = [&](const std::string &e, const std::string &ref) { return e.empty() ? "" : ref.empty() ? e : e + "-" + ref; };
        if (!m1.empty() || m2.empty()) {
            for (auto e : {pick({"F4"}), pick({"C4"}), pick({"O2"})}) add(derive(e, m1));
        } else {
            for (auto e : {pick({"F3"}), pick({"C3"}), pick({"O1"})}) add(derive(e, m2));
        }
        const auto eogRef = m2.empty() ? m1 : m2;
        add(derive(pick({"E1", "LOC", "EOG1", "LEOG", "HEOGL"}), eogRef));
        add(derive(pick({"E2", "ROC", "EOG2", "REOG", "HEOGR"}), eogRef));
        const auto chin1 = pick({"Chin1", "EMG1"}), chin2 = pick({"Chin2", "EMG2"});
        add(!chin1.empty() && !chin2.empty() ? chin1 + "-" + chin2 : pick({"EMG", "Chin", "ChinEMG", "EMG Chin"}));
    } else if (preset == "1020") {
        for (auto alts : std::vector<std::vector<const char *>>{
                 {"Fp1"}, {"Fp2"}, {"F7"}, {"F3"}, {"Fz"}, {"F4"}, {"F8"}, {"T7", "T3"}, {"C3"}, {"Cz"},
                 {"C4"}, {"T8", "T4"}, {"P7", "T5"}, {"P3"}, {"Pz"}, {"P4"}, {"P8", "T6"}, {"O1"}, {"O2"}}) {
            for (const char *a : alts) {
                if (auto n = pick({a}); !n.empty()) {
                    add(n);
                    break;
                }
            }
        }
    } else if (preset == "frontal") {
        for (const char *e : {"F3", "Fz", "F4", "FC1", "FCz", "FC2", "C3", "Cz", "C4", "Pz"}) {
            if (auto n = pick({e}); !n.empty()) add(n + "-avg");
        }
    }
    std::string text;
    for (const auto &item : items) text += (text.empty() ? "" : ", ") + item;
    return text;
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
    if (preset == "mi") { // motor imagery: mu (8–12 Hz) and beta (13–30 Hz) sensorimotor rhythms
        return kind == Kind::Misc ? FilterSpec{} : FilterSpec{8, 30, custom.notchHz};
    }
    if (preset == "custom") {
        return custom;
    }
    return {}; // raw
}
} // namespace EEG
