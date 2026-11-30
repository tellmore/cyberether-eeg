#pragma once
// Whole-recording spectrogram computed in the background for the overview strip.
// Platform-neutral: std::thread, its own read-only eeg::Recording, and RowEstimator.
#include "brainvision.hh"
#include "montage.hh"
#include "spectral.hh"
#include <atomic>
#include <bit>
#include <cmath>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace EEG {
class Overview {
  public:
    static constexpr double windowSeconds = 4, topHz = 25;

    // Starts computing at once. `rows` are averaged in power; `averaged` lists the channels of the
    // common average used by any `-avg` row.
    Overview(std::string path, std::vector<RowSpec> rows, std::vector<size_t> averaged)
        : path(std::move(path)), rows(std::move(rows)), averaged(std::move(averaged)) {
        worker = std::thread([this] { run(); });
    }
    Overview(const Overview &) = delete;
    Overview &operator=(const Overview &) = delete;
    ~Overview() {
        cancel = true;
        if (worker.joinable()) worker.join();
    }

    // Geometry, valid once ready() (set before the first column is published).
    bool ready() const { return prepared.load(); }
    size_t columns() const { return columnCount; }
    size_t bins() const { return binCount; }
    size_t hop() const { return hopFrames; }
    size_t length() const { return windowFrames; }
    double binHz() const { return binWidth; }
    size_t done() const { return completed.load(); }
    bool finished() const { return complete.load(); }
    std::string error() const {
        std::lock_guard lock(mutex);
        return failure;
    }
    // Copies the dB cells computed so far, column-major [column][bin]; unfinished columns are NaN.
    std::vector<float> snapshot() const {
        std::lock_guard lock(mutex);
        return cells;
    }

  private:
    void run() {
        try {
            eeg::Recording recording(path);
            const double rate = recording.rate;
            const size_t target = size_t(std::max(64.0, windowSeconds * rate));
            const size_t n = std::max<size_t>(64, std::bit_floor(target));
            RowEstimator estimate(RowEstimator::Method::Multitaper, n);
            windowFrames = n;
            hopFrames = n / 2;
            binWidth = estimate.binHz(rate);
            binCount = std::min(estimate.bins(), size_t(std::floor(std::min(topHz, rate / 2) / binWidth)) + 1);
            columnCount = recording.frames >= n ? (recording.frames - n) / hopFrames + 1 : 0;
            {
                std::lock_guard lock(mutex);
                cells.assign(columnCount * binCount, NAN);
            }
            prepared = true;
            const size_t channels = recording.channels.size();
            const size_t perChunk = 64;
            std::vector<float> chunk, derived(n);
            std::vector<double> average, power(binCount);
            std::vector<float> column(binCount);
            for (size_t c0 = 0; c0 < columnCount && !cancel; c0 += perChunk) {
                const size_t count = std::min(perChunk, columnCount - c0);
                const uint64_t start = uint64_t(c0) * hopFrames;
                const size_t width = (count - 1) * hopFrames + n;
                chunk.resize(width * channels);
                recording.read(start, width, chunk.data());
                if (!averaged.empty()) {
                    average.assign(width, 0.0);
                    for (size_t ch : averaged) {
                        for (size_t j = 0; j < width; ++j) average[j] += chunk[ch * width + j];
                    }
                    for (auto &v : average) v /= double(averaged.size());
                }
                for (size_t i = 0; i < count && !cancel; ++i) {
                    std::fill(power.begin(), power.end(), 0.0);
                    size_t used = 0;
                    for (const auto &row : rows) {
                        for (size_t j = 0; j < n; ++j) {
                            const size_t at = i * hopFrames + j;
                            double sum = 0;
                            for (auto [ch, weight] : row.terms) sum += weight * chunk[ch * width + at];
                            if (row.minusAverage && !average.empty()) sum -= average[at];
                            derived[j] = float(sum);
                        }
                        auto psd = estimate(derived.data(), rate);
                        if (psd.empty()) continue;
                        for (size_t k = 0; k < binCount; ++k) power[k] += psd[k];
                        ++used;
                    }
                    for (size_t k = 0; k < binCount; ++k) {
                        column[k] = used ? float(10 * std::log10(std::max(1e-20, power[k] / double(used)))) : NAN;
                    }
                    std::lock_guard lock(mutex);
                    std::copy(column.begin(), column.end(), cells.begin() + (c0 + i) * binCount);
                    completed = c0 + i + 1;
                }
            }
        } catch (const std::exception &e) {
            std::lock_guard lock(mutex);
            failure = e.what();
        }
        complete = true;
    }

    std::string path;
    std::vector<RowSpec> rows;
    std::vector<size_t> averaged;
    std::thread worker;
    std::atomic<bool> cancel{false}, prepared{false}, complete{false};
    std::atomic<size_t> completed{0};
    size_t columnCount = 0, binCount = 0, hopFrames = 0, windowFrames = 0;
    double binWidth = 1;
    mutable std::mutex mutex;
    std::vector<float> cells;
    std::string failure;
};
} // namespace EEG
