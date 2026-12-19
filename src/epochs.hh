#pragma once
// Event-locked averages of the recording (event-related potentials), as MNE's Epochs(...).average():
// each event's window of every row, filtered with the display filter, baseline-corrected and
// averaged per condition (the events sharing one label). An epoch is dropped when it does not fit in
// the recording, holds missing samples, or when any EEG row's peak-to-peak amplitude in it exceeds
// the rejection threshold (MNE's reject=dict(eeg=...)).
//
// A background job reads the recording in chunks of neighbouring epochs, so a chunk is filtered once
// with real data around it, and keeps only running sums, so memory does not grow with the number of
// events.
#include "averages.hh"
#include "brainvision.hh"
#include "dsp.hh"
#include "montage.hh"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace EEG {

struct EpochSpec {
    double startS = -0.2, endS = 0.8;          // window around each event
    double baselineStartS = -0.2, baselineEndS = 0; // mean subtracted from each epoch; empty: none
    double rejectUV = 150;                      // peak-to-peak limit on EEG rows; 0: none
    // Samples from the event, as MNE: round(t * rate), both ends included.
    int64_t first(double rate) const { return int64_t(std::llround(startS * rate)); }
    int64_t last(double rate) const { return int64_t(std::llround(endS * rate)); }
    size_t size(double rate) const { return last(rate) >= first(rate) ? size_t(last(rate) - first(rate) + 1) : 0; }
    // Baseline sample indices [a, b) within the epoch, as MNE's rescale: times >= start and <= end.
    std::pair<size_t, size_t> baseline(double rate) const {
        const size_t m = size(rate);
        size_t a = m, b = 0;
        for (size_t i = 0; i < m; ++i) {
            const double t = double(first(rate) + int64_t(i)) / rate;
            if (t >= baselineStartS - 1e-9 && t <= baselineEndS + 1e-9) {
                a = std::min(a, i);
                b = i + 1;
            }
        }
        return a < b ? std::pair{a, b} : std::pair{size_t(0), size_t(0)};
    }
};

struct EpochCondition {
    std::string name;
    std::vector<uint64_t> onsets; // recording frames
};

// One condition's outcome: how many epochs were used and why the others were not, and the average
// of each row with the global field power (the SD over rows at each sample, as MNE).
struct ConditionAverage {
    std::string name;
    size_t events = 0, kept = 0, rejected = 0, outside = 0;
    std::vector<Average> rows;
    std::vector<double> gfp;
};

// Population SD over rows at each sample (MNE's GFP for EEG).
inline std::vector<double> globalFieldPower(const std::vector<Average> &rows) {
    std::vector<double> gfp;
    if (rows.empty() || rows.front().mean.empty() || rows.front().n == 0) return gfp;
    const size_t m = rows.front().mean.size();
    gfp.assign(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double sum = 0, squares = 0;
        for (const auto &r : rows) sum += r.mean[i];
        const double mean = sum / double(rows.size());
        for (const auto &r : rows) squares += (r.mean[i] - mean) * (r.mean[i] - mean);
        gfp[i] = std::sqrt(squares / double(rows.size()));
    }
    return gfp;
}

// Baseline-corrects one row of an epoch in place.
inline void subtractBaseline(std::vector<double> &x, std::pair<size_t, size_t> baseline) {
    if (baseline.second <= baseline.first || baseline.second > x.size()) return;
    double sum = 0;
    for (size_t i = baseline.first; i < baseline.second; ++i) sum += x[i];
    const double mean = sum / double(baseline.second - baseline.first);
    for (auto &v : x) v -= mean;
}

class EpochJob {
  public:
    // filters: one per row; rejects: whether each row counts for rejection (EEG rows).
    EpochJob(std::string path, std::vector<RowSpec> rows, std::vector<size_t> averaged, std::vector<FilterSpec> filters,
             std::vector<bool> rejects, std::vector<EpochCondition> conditions, EpochSpec spec)
        : path(std::move(path)), rows(std::move(rows)), averaged(std::move(averaged)), filters(std::move(filters)),
          rejects(std::move(rejects)), conditions(std::move(conditions)), spec(spec) {
        worker = std::thread([this] { run(); });
    }
    EpochJob(const EpochJob &) = delete;
    EpochJob &operator=(const EpochJob &) = delete;
    ~EpochJob() {
        cancel = true;
        if (worker.joinable()) worker.join();
    }
    double progress() const { return fraction.load(); }
    bool finished() const { return complete.load(); }
    std::string error() const {
        std::lock_guard lock(mutex);
        return failure;
    }
    // Complete once finished(), in condition order.
    std::vector<ConditionAverage> results() const {
        std::lock_guard lock(mutex);
        return out;
    }

  private:
    struct Event {
        size_t condition;
        int64_t first; // first frame of the epoch
    };
    void run() {
        try {
            eeg::Recording recording(path);
            const double rate = recording.rate;
            const int64_t frames = int64_t(recording.frames);
            const size_t m = spec.size(rate), channels = recording.channels.size();
            const auto baseline = spec.baseline(rate);
            size_t pad = 0;
            std::vector<std::vector<Biquad>> designs;
            for (const auto &f : filters) {
                designs.push_back(design(f, rate));
                pad = std::max(pad, settlingSamples(f, rate));
            }
            // Running sums per condition and row.
            std::vector<ConditionAverage> results(conditions.size());
            std::vector<std::vector<std::vector<double>>> sums(conditions.size()), squares(conditions.size());
            std::vector<Event> events;
            for (size_t c = 0; c < conditions.size(); ++c) {
                results[c].name = conditions[c].name;
                results[c].events = conditions[c].onsets.size();
                sums[c].assign(rows.size(), std::vector<double>(m, 0.0));
                squares[c].assign(rows.size(), std::vector<double>(m, 0.0));
                for (uint64_t onset : conditions[c].onsets) {
                    const int64_t first = int64_t(onset) + spec.first(rate);
                    if (m == 0 || first < 0 || first + int64_t(m) > frames) {
                        ++results[c].outside;
                        continue;
                    }
                    events.push_back({c, first});
                }
            }
            std::sort(events.begin(), events.end(), [](const Event &a, const Event &b) { return a.first < b.first; });
            const int64_t maxChunk = std::max<int64_t>(int64_t(120 * rate), int64_t(m) + 2 * int64_t(pad));
            std::vector<float> chunk;
            std::vector<std::vector<double>> derived(rows.size());
            std::vector<std::vector<bool>> finite(rows.size());
            for (size_t k = 0; k < events.size() && !cancel;) {
                // Neighbouring epochs whose padded spans overlap, read and filtered together.
                const int64_t start = events[k].first;
                int64_t end = start + int64_t(m);
                size_t last = k + 1;
                while (last < events.size() && events[last].first <= end + int64_t(2 * pad) &&
                       events[last].first + int64_t(m) - start <= maxChunk) {
                    end = std::max(end, events[last].first + int64_t(m));
                    ++last;
                }
                const int64_t a = std::max<int64_t>(0, start - int64_t(pad)), b = std::min<int64_t>(frames, end + int64_t(pad));
                const size_t width = size_t(b - a);
                chunk.resize(width * channels);
                recording.read(uint64_t(a), width, chunk.data());
                std::vector<double> average;
                if (!averaged.empty() && std::any_of(rows.begin(), rows.end(), [](const RowSpec &r) { return r.minusAverage; })) {
                    average.assign(width, 0.0);
                    for (size_t j = 0; j < width; ++j) {
                        double sum = 0;
                        for (size_t ch : averaged) sum += chunk[ch * width + j];
                        average[j] = sum / double(averaged.size());
                    }
                }
                for (size_t r = 0; r < rows.size(); ++r) {
                    auto &x = derived[r];
                    x.assign(width, 0.0);
                    finite[r].assign(width, true);
                    double previous = 0;
                    for (size_t j = 0; j < width; ++j) {
                        double sum = 0;
                        for (auto [ch, weight] : rows[r].terms) sum += weight * chunk[ch * width + j];
                        if (rows[r].minusAverage && !average.empty()) sum -= average[j];
                        // Hold the last finite value across gaps so they do not ring through the filter.
                        finite[r][j] = std::isfinite(sum);
                        x[j] = finite[r][j] ? (previous = sum) : previous;
                    }
                    if (!designs[r].empty()) {
                        filtfilt(designs[r], x, size_t(std::max<int64_t>(0, int64_t(pad) - (start - a))),
                                 size_t(std::max<int64_t>(0, int64_t(pad) - (b - end))));
                    }
                }
                std::vector<std::vector<double>> epoch(rows.size());
                for (size_t g = k; g < last; ++g) {
                    const auto &e = events[g];
                    auto &result = results[e.condition];
                    const size_t offset = size_t(e.first - a);
                    bool usable = true, rejected = false;
                    for (size_t r = 0; r < rows.size() && usable; ++r) {
                        epoch[r].assign(derived[r].begin() + long(offset), derived[r].begin() + long(offset + m));
                        usable = std::all_of(finite[r].begin() + long(offset), finite[r].begin() + long(offset + m),
                                             [](bool f) { return f; });
                        subtractBaseline(epoch[r], baseline);
                        if (spec.rejectUV > 0 && r < rejects.size() && rejects[r]) {
                            const auto [lo, hi] = std::minmax_element(epoch[r].begin(), epoch[r].end());
                            if (*hi - *lo > spec.rejectUV) rejected = true;
                        }
                    }
                    if (!usable) {
                        ++result.outside;
                        continue;
                    }
                    if (rejected) {
                        ++result.rejected;
                        continue;
                    }
                    ++result.kept;
                    for (size_t r = 0; r < rows.size(); ++r) {
                        for (size_t i = 0; i < m; ++i) {
                            sums[e.condition][r][i] += epoch[r][i];
                            squares[e.condition][r][i] += epoch[r][i] * epoch[r][i];
                        }
                    }
                }
                k = last;
                fraction = double(k) / double(events.size());
            }
            for (size_t c = 0; c < results.size(); ++c) {
                auto &result = results[c];
                const double n = double(result.kept);
                result.rows.resize(rows.size());
                for (size_t r = 0; r < rows.size() && result.kept; ++r) {
                    auto &avg = result.rows[r];
                    avg.n = result.kept;
                    avg.mean.resize(m);
                    avg.sd.assign(m, NAN);
                    avg.sem.assign(m, NAN);
                    for (size_t i = 0; i < m; ++i) {
                        avg.mean[i] = sums[c][r][i] / n;
                        if (result.kept > 1) {
                            const double variance = std::max(0.0, (squares[c][r][i] - n * avg.mean[i] * avg.mean[i]) / (n - 1));
                            avg.sd[i] = std::sqrt(variance);
                            avg.sem[i] = avg.sd[i] / std::sqrt(n);
                        }
                    }
                }
                result.gfp = globalFieldPower(result.rows);
            }
            std::lock_guard lock(mutex);
            out = std::move(results);
        } catch (const std::exception &e) {
            std::lock_guard lock(mutex);
            failure = e.what();
        }
        fraction = 1.0;
        complete = true;
    }

    std::string path;
    std::vector<RowSpec> rows;
    std::vector<size_t> averaged;
    std::vector<FilterSpec> filters;
    std::vector<bool> rejects;
    std::vector<EpochCondition> conditions;
    EpochSpec spec;
    std::thread worker;
    mutable std::mutex mutex;
    std::vector<ConditionAverage> out;
    std::string failure;
    std::atomic<double> fraction{0};
    std::atomic<bool> complete{false}, cancel{false};
};

} // namespace EEG
