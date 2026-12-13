#pragma once
// Whole-night summary of spindles and slow oscillations: per EEG row and pooled over rows, the count,
// the density per minute of the chosen sleep stages, the mean and SD of each measurement, and for slow
// waves the coupling with sigma activity (circular mean phase at the sigma peak, its consistency R,
// the share with significant ndPAC and the share carrying a spindle).
//
// Follows YASA's summary(grp_chan=True, grp_stage=True): an event's stage is the stage at its start
// (spindles) or negative peak (slow waves), and the density is the count per minute of the stages
// counted. SDs are sample SDs (ddof 1), as pandas computes them.
#include "events.hh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <set>
#include <string>
#include <vector>

namespace EEG {

// Mean and sample SD of the finite values (sd is NaN below two values).
struct Stat {
    size_t n = 0;
    double mean = NAN, sd = NAN;
};
inline Stat describe(const std::vector<double> &values) {
    Stat s;
    double sum = 0;
    for (double v : values) {
        if (!std::isfinite(v)) continue;
        ++s.n;
        sum += v;
    }
    if (!s.n) return s;
    s.mean = sum / double(s.n);
    if (s.n > 1) {
        double squares = 0;
        for (double v : values) {
            if (std::isfinite(v)) squares += (v - s.mean) * (v - s.mean);
        }
        s.sd = std::sqrt(squares / double(s.n - 1));
    }
    return s;
}

// Circular mean direction and resultant length R of angles in radians (R 1: all equal, 0: spread).
struct Circular {
    size_t n = 0;
    double mean = 0, r = 0;
};
inline Circular circular(const std::vector<double> &angles) {
    Circular c;
    double x = 0, y = 0;
    for (double a : angles) {
        if (!std::isfinite(a)) continue;
        ++c.n;
        x += std::cos(a);
        y += std::sin(a);
    }
    if (c.n) {
        c.mean = std::atan2(y, x);
        c.r = std::hypot(x, y) / double(c.n);
    }
    return c;
}

// Counts of angles in `bins` equal sectors from -π, for a phase histogram.
inline std::vector<size_t> angleHistogram(const std::vector<double> &angles, size_t bins) {
    std::vector<size_t> counts(bins, 0);
    for (double a : angles) {
        if (!std::isfinite(a) || !bins) continue;
        double t = std::remainder(a, 2 * std::numbers::pi); // [-π, π]
        if (t >= std::numbers::pi) t -= 2 * std::numbers::pi; // π and -π are one angle
        size_t i = size_t((t + std::numbers::pi) / (2 * std::numbers::pi) * double(bins));
        ++counts[std::min(i, bins - 1)];
    }
    return counts;
}

// One event of the reviewed set. Events added by hand have a duration but no detector measurements
// (NaN), and no coupling.
struct SummaryEvent {
    size_t row = 0;
    Stage stage = Stage::None;
    std::vector<double> measures; // in the kind's measure order
    bool coupling = false;        // slow waves: phase and ndPAC are known
    double phase = 0, ndPAC = 0;
    bool withSpindle = false;
};

// The stages a summary covers. Unstaged recordings are summarised over every event and the whole
// recording; "All" counts every event and the time of the stages searched.
struct StageChoice {
    std::string key, label;
    std::set<Stage> stages; // empty: every event
};
inline const std::vector<StageChoice> &stageChoices() {
    static const std::vector<StageChoice> choices{
        {"n2n3", "N2+N3", {Stage::N2, Stage::N3}}, {"n2", "N2", {Stage::N2}},       {"n3", "N3", {Stage::N3}},
        {"n1", "N1", {Stage::N1}},                 {"all", "All stages", {}}};
    return choices;
}
inline const StageChoice &stageChoice(const std::string &key) {
    for (const auto &c : stageChoices()) {
        if (c.key == key) return c;
    }
    return stageChoices().front();
}

// Minutes of `stages` in the scoring (all of `searched` when `stages` is empty), or of the whole
// recording when it is not scored.
inline double stageMinutes(const std::vector<StageSpan> &spans, const std::set<Stage> &stages,
                           const std::set<Stage> &searched, uint64_t frames, double rate) {
    if (spans.empty()) return double(frames) / rate / 60;
    const auto &counted = stages.empty() ? searched : stages;
    uint64_t total = 0;
    for (const auto &s : spans) {
        if (counted.contains(s.stage)) total += s.length;
    }
    return double(total) / rate / 60;
}

struct SummaryLine {
    std::string row; // a row label, or "All rows"
    size_t count = 0;
    double density = NAN; // per minute of the stages counted; for all rows, the mean over rows
    std::vector<Stat> measures;
    Circular phase;          // slow waves with coupling
    size_t significant = 0;  // of those, with ndPAC > 0 (significant at p 0.05)
    size_t withSpindle = 0;
};

// One line per row label, then "All rows" pooling every event, over the events in `stages` (all
// events when empty, or when `staged` is false). `minutes` is the time those stages cover.
inline std::vector<SummaryLine> summarize(const std::vector<SummaryEvent> &events, const std::vector<std::string> &rows,
                                          size_t measureCount, const std::set<Stage> &stages, bool staged,
                                          double minutes) {
    auto line = [&](const std::string &label, auto &&take) {
        SummaryLine out;
        out.row = label;
        std::vector<std::vector<double>> values(measureCount);
        std::vector<double> phases;
        for (const auto &e : events) {
            if (!take(e) || (staged && !stages.empty() && !stages.contains(e.stage))) continue;
            ++out.count;
            for (size_t m = 0; m < measureCount; ++m) values[m].push_back(m < e.measures.size() ? e.measures[m] : NAN);
            if (e.coupling) {
                phases.push_back(e.phase);
                out.significant += e.ndPAC > 0;
            }
            out.withSpindle += e.withSpindle;
        }
        for (const auto &v : values) out.measures.push_back(describe(v));
        out.phase = circular(phases);
        if (minutes > 0) out.density = double(out.count) / minutes;
        return out;
    };
    std::vector<SummaryLine> lines;
    for (size_t r = 0; r < rows.size(); ++r) {
        lines.push_back(line(rows[r], [&](const SummaryEvent &e) { return e.row == r; }));
    }
    auto all = line("All rows", [](const SummaryEvent &) { return true; });
    if (!rows.empty() && minutes > 0) all.density = double(all.count) / minutes / double(rows.size());
    lines.push_back(all);
    return lines;
}

} // namespace EEG
