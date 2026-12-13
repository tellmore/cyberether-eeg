#pragma once
// Event-locked averages of spindles and slow waves, as YASA's get_sync_events and plot_average: the
// unfiltered signal of each event's row (its montage derivation) at the recording's own rate, from
// time_before to time_after around a landmark (a spindle's most prominent peak, a slow wave's negative
// peak), averaged per row. Windows that would leave the recording are dropped, as in YASA.
//
// A background job reads only the windows, merging those that overlap. Events added by hand have no
// detector landmark; the job finds it in the signal: for a spindle the most prominent peak of the
// linearly detrended 1-30 Hz signal over the span (YASA's rule), for a slow wave the most negative
// point of the 0.3-1.5 Hz signal over the span.
#include "brainvision.hh"
#include "dsp.hh"
#include "montage.hh"
#include "spindles.hh"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace EEG {

// Samples before and after the landmark, as YASA: int(rate * seconds) each side, both ends included.
struct SyncWindow {
    double beforeS = 1, afterS = 1;
    size_t before(double rate) const { return size_t(rate * beforeS); }
    size_t after(double rate) const { return size_t(rate * afterS); }
    size_t size(double rate) const { return before(rate) + after(rate) + 1; }
};
inline SyncWindow spindleWindow() { return {1, 1}; }    // YASA SpindlesResults defaults, centred on Peak
inline SyncWindow slowWaveWindow() { return {0.4, 0.8}; } // SWResults defaults, centred on NegPeak

// One window to read. With `find` set, the landmark is found in [spanFirst, spanFirst + spanLength).
struct WindowRequest {
    size_t row = 0;           // index into the job's row specs
    uint64_t landmark = 0;    // recording frame, when known
    enum class Find { None, SpindlePeak, SlowWaveTrough } find = Find::None;
    uint64_t spanFirst = 0, spanLength = 0;
    SyncWindow window;
};
struct WindowResult {
    bool ok = false;          // false: too close to an edge, unreadable or not finite
    uint64_t landmark = 0;
    std::vector<float> samples;
};

// Mean, sample SD and standard error per sample over windows of one length.
struct Average {
    size_t n = 0;
    std::vector<double> mean, sd, sem;
};
inline Average averageWindows(const std::vector<const std::vector<float> *> &windows) {
    Average a;
    if (windows.empty()) return a;
    const size_t m = windows.front()->size();
    a.n = windows.size();
    a.mean.assign(m, 0.0);
    a.sd.assign(m, NAN);
    a.sem.assign(m, NAN);
    for (const auto *w : windows) {
        for (size_t i = 0; i < m; ++i) a.mean[i] += (*w)[i];
    }
    for (auto &v : a.mean) v /= double(a.n);
    if (a.n > 1) {
        for (size_t i = 0; i < m; ++i) {
            double squares = 0;
            for (const auto *w : windows) squares += ((*w)[i] - a.mean[i]) * ((*w)[i] - a.mean[i]);
            a.sd[i] = std::sqrt(squares / double(a.n - 1));
            a.sem[i] = a.sd[i] / std::sqrt(double(a.n));
        }
    }
    return a;
}

// The landmark of an event added by hand, as an index into x, whose span starts at `first` and has
// `length` samples; x already holds real signal around the span for the filter to settle.
inline size_t findLandmark(std::vector<double> x, size_t first, size_t length, double rate, WindowRequest::Find find) {
    if (length == 0 || first + length > x.size()) return first;
    if (find == WindowRequest::Find::SlowWaveTrough) {
        filtfilt(bandpass(0.3, 1.5, rate, 2), x, 0, 0);
        return first + size_t(std::min_element(x.begin() + long(first), x.begin() + long(first + length)) - (x.begin() + long(first)));
    }
    // The detector's 1-30 Hz broadband filter (band edges as in detectSpindles).
    const double nyquist = rate / 2, high = std::min(30.0, nyquist - 1);
    filtfilt(bandpass(0.5, high + std::min(std::max(0.25 * high, 2.0), nyquist - high) / 2, rate), x, 0, 0);
    // Linear detrend over the span, then the most prominent peak.
    const double mx = (double(length) - 1) / 2;
    double my = 0, sxy = 0, sxx = 0;
    for (size_t j = 0; j < length; ++j) my += x[first + j];
    my /= double(length);
    for (size_t j = 0; j < length; ++j) {
        sxy += (double(j) - mx) * (x[first + j] - my);
        sxx += (double(j) - mx) * (double(j) - mx);
    }
    const double slope = sxx > 0 ? sxy / sxx : 0;
    std::vector<double> detrended(length);
    for (size_t j = 0; j < length; ++j) detrended[j] = x[first + j] - my - slope * (double(j) - mx);
    return first + mostProminentPeak(detrended, spindlePeakDistance(rate));
}

class WindowJob {
  public:
    WindowJob(std::string path, std::vector<RowSpec> rows, std::vector<size_t> averaged, std::vector<WindowRequest> requests)
        : path(std::move(path)), rows(std::move(rows)), averaged(std::move(averaged)), requests(std::move(requests)) {
        worker = std::thread([this] { run(); });
    }
    WindowJob(const WindowJob &) = delete;
    WindowJob &operator=(const WindowJob &) = delete;
    ~WindowJob() {
        cancel = true;
        if (worker.joinable()) worker.join();
    }
    double progress() const { return fraction.load(); }
    bool finished() const { return complete.load(); }
    std::string error() const {
        std::lock_guard lock(mutex);
        return failure;
    }
    // In request order; complete once finished().
    std::vector<WindowResult> results() const {
        std::lock_guard lock(mutex);
        return out;
    }

  private:
    // Reads [first, first + width) of one row's derivation into x.
    void readRow(eeg::Recording &recording, size_t row, uint64_t first, size_t width, std::vector<double> &x,
                 std::vector<float> &chunk) {
        const size_t channels = recording.channels.size();
        chunk.resize(width * channels);
        recording.read(first, width, chunk.data());
        x.assign(width, 0.0);
        for (auto [ch, weight] : rows[row].terms) {
            for (size_t j = 0; j < width; ++j) x[j] += weight * chunk[ch * width + j];
        }
        if (rows[row].minusAverage && !averaged.empty()) {
            for (size_t j = 0; j < width; ++j) {
                double sum = 0;
                for (size_t ch : averaged) sum += chunk[ch * width + j];
                x[j] -= sum / double(averaged.size());
            }
        }
    }
    void run() {
        try {
            eeg::Recording recording(path);
            const double rate = recording.rate;
            const uint64_t frames = recording.frames;
            const uint64_t pad = uint64_t(std::ceil(2 * rate)); // filter settling around a span
            std::vector<WindowResult> results(requests.size());
            // Requests whose landmark is known, by row and window start, so neighbours share one read.
            std::vector<size_t> order;
            for (size_t i = 0; i < requests.size(); ++i) order.push_back(i);
            auto startOf = [&](const WindowRequest &r) -> int64_t {
                return r.find == WindowRequest::Find::None ? int64_t(r.landmark) - int64_t(r.window.before(rate))
                                                           : int64_t(r.spanFirst) - int64_t(r.window.before(rate) + pad);
            };
            auto endOf = [&](const WindowRequest &r) -> int64_t { // exclusive
                return r.find == WindowRequest::Find::None
                           ? int64_t(r.landmark) + int64_t(r.window.after(rate)) + 1
                           : int64_t(r.spanFirst + r.spanLength) + int64_t(r.window.after(rate) + pad) + 1;
            };
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return requests[a].row != requests[b].row ? requests[a].row < requests[b].row
                                                          : startOf(requests[a]) < startOf(requests[b]);
            });
            std::vector<double> x;
            std::vector<float> chunk;
            const int64_t maxRead = int64_t(30 * rate);
            for (size_t k = 0; k < order.size() && !cancel;) {
                // A group of requests on one row whose windows overlap or nearly touch, up to 30 s.
                const size_t row = requests[order[k]].row;
                const int64_t groupStart = std::max<int64_t>(0, startOf(requests[order[k]]));
                int64_t groupEnd = std::min<int64_t>(int64_t(frames), endOf(requests[order[k]]));
                size_t last = k + 1;
                while (last < order.size() && requests[order[last]].row == row &&
                       startOf(requests[order[last]]) <= groupEnd + int64_t(rate) &&
                       endOf(requests[order[last]]) - groupStart <= maxRead) {
                    groupEnd = std::max(groupEnd, std::min<int64_t>(int64_t(frames), endOf(requests[order[last]])));
                    ++last;
                }
                if (groupEnd > groupStart && row < rows.size()) {
                    readRow(recording, row, uint64_t(groupStart), size_t(groupEnd - groupStart), x, chunk);
                    for (size_t g = k; g < last; ++g) {
                        const auto &r = requests[order[g]];
                        auto &result = results[order[g]];
                        int64_t landmark = int64_t(r.landmark);
                        if (r.find != WindowRequest::Find::None) {
                            const int64_t a = std::max<int64_t>(int64_t(r.spanFirst) - int64_t(pad), groupStart);
                            const int64_t b = std::min<int64_t>(int64_t(r.spanFirst + r.spanLength) + int64_t(pad), groupEnd);
                            if (int64_t(r.spanFirst) < a || int64_t(r.spanFirst + r.spanLength) > b) continue;
                            std::vector<double> part(x.begin() + (a - groupStart), x.begin() + (b - groupStart));
                            landmark = a + int64_t(findLandmark(std::move(part), size_t(int64_t(r.spanFirst) - a),
                                                                size_t(r.spanLength), rate, r.find));
                        }
                        result.landmark = uint64_t(std::max<int64_t>(0, landmark));
                        const int64_t first = landmark - int64_t(r.window.before(rate));
                        const int64_t end = landmark + int64_t(r.window.after(rate)) + 1;
                        if (first < 0 || end > int64_t(frames) || first < groupStart || end > groupEnd) continue;
                        result.samples.resize(size_t(end - first));
                        std::transform(x.begin() + (first - groupStart), x.begin() + (end - groupStart),
                                       result.samples.begin(), [](double v) { return float(v); });
                        result.ok = std::all_of(result.samples.begin(), result.samples.end(),
                                                [](float v) { return std::isfinite(v); });
                    }
                }
                k = last;
                fraction = double(k) / double(order.size());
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
    std::vector<WindowRequest> requests;
    std::thread worker;
    mutable std::mutex mutex;
    std::vector<WindowResult> out;
    std::string failure;
    std::atomic<double> fraction{0};
    std::atomic<bool> complete{false}, cancel{false};
};

} // namespace EEG
