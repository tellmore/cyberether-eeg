#pragma once
// Sleep spindle candidates. Platform-neutral (std::thread, its own read-only eeg::Recording);
// unit-tested in tests/dsp_test.cc and scored against the DREAMS experts with tests/spindle_detect.cc.
//
// detectSpindles() follows YASA's spindles_detect (Vallat & Walker 2021; YASA 0.8.1), which is
// itself based on the A7 algorithm (Lacourse et al. 2019). A sample is a spindle candidate when, after
// smoothing over 100 ms, three criteria hold together:
//   - sigma (12-15 Hz) power is at least 20% of 1-30 Hz power (2 s Hann STFT every 0.2 s),
//   - the sigma-filtered and broadband signals correlate at r >= 0.65 (0.3 s windows every 0.1 s),
//   - the sigma RMS (same windows) exceeds its mean + 1.5 x 10%-trimmed SD, capped at 10 uV.
// Runs closer than 0.5 s are merged, and candidates must last more than 0.5 s and less than 2 s.
// Differences from YASA: zero-phase Butterworth band-passes with the same -6 dB points instead of FIR
// filters, and the signal downsampled to about 100 Hz first
// (YASA recommends that too). Frequency comes from zero crossings rather than the Hilbert transform.
#include "brainvision.hh"
#include "dsp.hh"
#include "events.hh"
#include "fft.hh"
#include "montage.hh"
#include "coupling.hh"
#include "slowwaves.hh"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace EEG {
struct SpindleSettings {
    double sigmaLowHz = 12, sigmaHighHz = 15, broadLowHz = 1, broadHighHz = 30;
    double relativePower = 0.20, correlation = 0.65, rmsSD = 1.5, rmsCapUV = 10;
    double minSeconds = 0.5, maxSeconds = 2, mergeSeconds = 0.5;
};
struct Spindle {
    size_t first = 0, last = 0; // samples of the signal it was detected in (last included)
    size_t peak = 0;            // sample of its most prominent peak (YASA's Peak), first <= peak <= last
    double peakToPeakUV = 0, rmsUV = 0, frequencyHz = 0, relativePower = 0;
};

// Zero-phase band-pass for filtfilt with its -6 dB points at lowHz and highHz (a fourth-order
// Butterworth each way, -3 dB at the cutoff for one pass, so -6 dB forward and backward).
inline std::vector<Biquad> bandpass(double lowHz, double highHz, double rate, int order = 4) {
    auto sections = butterworth(order, lowHz, rate, true);
    auto lp = butterworth(order, std::min(highHz, 0.45 * rate), rate, false);
    sections.insert(sections.end(), lp.begin(), lp.end());
    return sections;
}

// Sample standard deviation after dropping `cut` of the values at each end (YASA's trimbothstd).
inline double trimmedSD(std::vector<double> v, double cut) {
    const size_t n = v.size(), lower = size_t(cut * double(n)), upper = n - lower;
    if (upper <= lower + 1) return 0;
    std::sort(v.begin(), v.end());
    double mean = 0, sum = 0;
    for (size_t i = lower; i < upper; ++i) mean += v[i];
    mean /= double(upper - lower);
    for (size_t i = lower; i < upper; ++i) sum += (v[i] - mean) * (v[i] - mean);
    return std::sqrt(sum / double(upper - lower - 1));
}

// Linear interpolation of (t, y) at sample times i / rate; zero outside [t.front(), t.back()].
inline std::vector<double> interpolate(const std::vector<double> &t, const std::vector<double> &y, size_t n,
                                       double rate) {
    std::vector<double> out(n, 0.0);
    size_t k = 0;
    for (size_t i = 0; i < n && !t.empty(); ++i) {
        const double x = double(i) / rate;
        if (x < t.front() || x > t.back()) continue;
        while (k + 1 < t.size() && t[k + 1] < x) ++k;
        if (k + 1 >= t.size()) {
            out[i] = y.back();
            continue;
        }
        const double span = t[k + 1] - t[k];
        out[i] = span > 0 ? y[k] + (y[k + 1] - y[k]) * (x - t[k]) / span : y[k];
    }
    return out;
}

// Candidates in one signal in µV. `mask` (empty for all samples) marks the samples where spindles
// may be detected; the RMS threshold is computed over those samples only, as YASA does with a hypnogram.
// Index of the most prominent peak of x, as YASA picks a spindle's Peak: scipy.signal.find_peaks(x,
// distance) local maxima (a plateau counts at its middle), thinned to `distance` samples from the
// highest down, then the first with the largest prominence. Returns x.size() / 2 when there is none.
inline size_t mostProminentPeak(const std::vector<double> &x, size_t distance) {
    const size_t n = x.size();
    std::vector<size_t> peaks;
    for (size_t i = 1; i + 1 < n; ++i) {
        if (!(x[i - 1] < x[i])) continue;
        size_t ahead = i + 1;
        while (ahead + 1 < n && x[ahead] == x[i]) ++ahead;
        if (x[ahead] < x[i]) {
            peaks.push_back((i + ahead - 1) / 2);
            i = ahead - 1;
        }
    }
    if (peaks.empty()) return n / 2;
    if (distance > 1) {
        std::vector<size_t> order(peaks.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return x[peaks[a]] < x[peaks[b]]; });
        std::vector<uint8_t> keep(peaks.size(), 1);
        for (size_t o = order.size(); o-- > 0;) {
            const size_t j = order[o];
            if (!keep[j]) continue;
            for (size_t k = j; k-- > 0 && peaks[j] - peaks[k] < distance;) keep[k] = 0;
            for (size_t k = j + 1; k < peaks.size() && peaks[k] - peaks[j] < distance; ++k) keep[k] = 0;
        }
        std::vector<size_t> kept;
        for (size_t j = 0; j < peaks.size(); ++j) {
            if (keep[j]) kept.push_back(peaks[j]);
        }
        peaks = std::move(kept);
    }
    size_t best = peaks.front();
    double bestProminence = -INFINITY;
    for (size_t p : peaks) {
        double leftMin = x[p], rightMin = x[p];
        for (size_t i = p + 1; i-- > 0 && x[i] <= x[p];) leftMin = std::min(leftMin, x[i]);
        for (size_t i = p; i < n && x[i] <= x[p]; ++i) rightMin = std::min(rightMin, x[i]);
        const double prominence = x[p] - std::max(leftMin, rightMin);
        if (prominence > bestProminence) {
            bestProminence = prominence;
            best = p;
        }
    }
    return best;
}
// YASA's minimum distance between a spindle's peaks: 60 ms, rounded up to whole samples.
inline size_t spindlePeakDistance(double rate) { return size_t(std::ceil(60 * rate / 1000)); }

inline std::vector<Spindle> detectSpindles(const std::vector<float> &signal, double rate,
                                           const std::vector<uint8_t> &mask = {},
                                           const SpindleSettings &s = {}) {
    const size_t n = signal.size();
    if (n < size_t(4 * rate) || rate < 2.2 * s.sigmaHighHz) return {};
    auto allowed = [&](size_t i) { return mask.empty() || mask[i]; };
    {
        // YASA skips channels whose 5%-trimmed SD is outside 0.1-1000 uV (wrong units or flat).
        std::vector<double> values(signal.begin(), signal.end());
        const double sd = trimmedSD(std::move(values), 0.05);
        if (!(sd > 0.1 && sd < 1e3)) return {};
    }
    // Band edges as YASA's FIR filters place them: -6 dB 0.75 Hz outside the sigma band, and for the
    // broadband filter at half of MNE's automatic transition widths.
    const double nyquist = rate / 2, broadHigh = std::min(s.broadHighHz, nyquist - 1);
    const double broadLowEdge = s.broadLowHz - std::min(std::max(0.25 * s.broadLowHz, 2.0), s.broadLowHz) / 2;
    const double broadHighEdge = broadHigh + std::min(std::max(0.25 * broadHigh, 2.0), nyquist - broadHigh) / 2;
    std::vector<double> broad(signal.begin(), signal.end()), sigma(broad);
    const size_t reflect = std::min(n - 1, size_t(3 * rate));
    filtfilt(bandpass(broadLowEdge, broadHighEdge, rate), broad, reflect, reflect);
    filtfilt(bandpass(s.sigmaLowHz - 0.75, s.sigmaHighHz + 0.75, rate, 8), sigma, reflect, reflect);

    // Relative sigma power: 2 s periodic Hann frames centred every 0.2 s on the zero-padded signal.
    const size_t segment = size_t(2 * rate), hop = std::max<size_t>(1, segment - size_t(segment - 0.2 * rate));
    // Only the 1-30 Hz bins of a segment-length DFT are needed (59 at 100 Hz), so they are computed
    // directly from a table rather than with a zero-padded FFT, keeping YASA's 0.5 Hz bins.
    std::vector<size_t> bins;
    std::vector<uint8_t> inSigma;
    for (size_t k = 0; k <= segment / 2; ++k) {
        const double f = double(k) * rate / double(segment);
        if (f >= s.broadLowHz && f <= broadHigh) {
            bins.push_back(k);
            inSigma.push_back(f >= s.sigmaLowHz && f <= s.sigmaHighHz);
        }
    }
    std::vector<float> cosTable(bins.size() * segment), sinTable(bins.size() * segment), frame(segment);
    for (size_t b = 0; b < bins.size(); ++b) {
        for (size_t j = 0; j < segment; ++j) {
            const double hann = 0.5 - 0.5 * std::cos(2 * std::numbers::pi * double(j) / double(segment));
            const double angle = 2 * std::numbers::pi * double(bins[b] * j % segment) / double(segment);
            cosTable[b * segment + j] = float(hann * std::cos(angle));
            sinTable[b * segment + j] = float(hann * std::sin(angle));
        }
    }
    std::vector<double> frameTime, relCoarse;
    for (size_t centre = 0; centre <= n; centre += hop) {
        for (size_t j = 0; j < segment; ++j) {
            const long at = long(centre) - long(segment / 2) + long(j);
            frame[j] = at >= 0 && at < long(n) ? float(broad[size_t(at)]) : 0.f;
        }
        double band = 0, sp = 0;
        for (size_t b = 0; b < bins.size(); ++b) {
            const float *c = &cosTable[b * segment], *sn = &sinTable[b * segment];
            float re = 0, im = 0;
            for (size_t j = 0; j < segment; ++j) {
                re += frame[j] * c[j];
                im += frame[j] * sn[j];
            }
            const double p = double(re) * re + double(im) * im;
            band += p;
            if (inSigma[b]) sp += p;
        }
        frameTime.push_back(double(centre) / rate);
        relCoarse.push_back(band > 0 ? sp / band : 0);
    }
    const auto relative = interpolate(frameTime, relCoarse, n, rate);

    // Moving RMS of sigma and its correlation with the broadband signal, from prefix sums.
    std::vector<double> cs(n + 1, 0), cb(n + 1, 0), css(n + 1, 0), cbb(n + 1, 0), csb(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        cs[i + 1] = cs[i] + sigma[i];
        cb[i + 1] = cb[i] + broad[i];
        css[i + 1] = css[i] + sigma[i] * sigma[i];
        cbb[i + 1] = cbb[i] + broad[i] * broad[i];
        csb[i + 1] = csb[i] + sigma[i] * broad[i];
    }
    std::vector<double> windowTime, rmsCoarse, corrCoarse;
    for (size_t k = 0; double(k) * 0.1 < double(n) / rate; ++k) {
        const double t = double(k) * 0.1;
        long b = long((t - 0.15) * rate), e = long((t + 0.15) * rate); // truncation, as numpy's astype(int)
        b = std::max(b, 0L);
        if (e > long(n) - 1) e = long(n);
        const double m = double(e - b);
        windowTime.push_back((double(b) + double(e)) / 2 / rate);
        if (m < 2) {
            rmsCoarse.push_back(m > 0 ? std::sqrt((css[e] - css[b]) / m) : NAN);
            corrCoarse.push_back(NAN);
            continue;
        }
        rmsCoarse.push_back(std::sqrt((css[e] - css[b]) / m));
        const double sx = cs[e] - cs[b], sy = cb[e] - cb[b];
        const double vx = (css[e] - css[b]) - sx * sx / m, vy = (cbb[e] - cbb[b]) - sy * sy / m;
        const double cov = (csb[e] - csb[b]) - sx * sy / m;
        corrCoarse.push_back(vx > 0 && vy > 0 ? cov / std::sqrt(vx * vy) : NAN);
    }
    const auto rms = interpolate(windowTime, rmsCoarse, n, rate);
    const auto corr = interpolate(windowTime, corrCoarse, n, rate);
    std::vector<double> inMask;
    for (size_t i = 0; i < n; ++i) {
        if (allowed(i) && std::isfinite(rms[i])) inMask.push_back(rms[i]);
    }
    if (inMask.empty()) return {};
    const double meanRms = std::accumulate(inMask.begin(), inMask.end(), 0.0) / double(inMask.size());
    const double rmsThreshold = std::min(meanRms + s.rmsSD * trimmedSD(std::move(inMask), 0.10), s.rmsCapUV);

    // Criteria met per sample, smoothed over 100 ms (numpy convolve 'same'); all three must hold.
    std::vector<int> met(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (!allowed(i)) continue;
        met[i] = (relative[i] >= s.relativePower) + (corr[i] >= s.correlation) + (rms[i] >= rmsThreshold);
    }
    const long w = std::max(1L, long(0.1 * rate));
    std::vector<long> prefix(n + 1, 0);
    for (size_t i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + met[i];
    std::vector<size_t> where;
    for (size_t i = 0; i < n; ++i) {
        const long a = std::max(0L, long(i) - w / 2), b = std::min(long(n), long(i) + (w - 1) / 2 + 1);
        if (prefix[b] - prefix[a] > 2 * w) where.push_back(i); // mean over w samples above 2
    }
    // Runs separated by less than mergeSeconds are joined; then durations are checked.
    std::vector<std::pair<size_t, size_t>> runs;
    const double gap = s.mergeSeconds * rate;
    for (size_t i = 0; i < where.size(); ++i) {
        if (!runs.empty() && (where[i] == runs.back().second + 1 || double(where[i] - runs.back().second) < gap)) {
            runs.back().second = where[i];
        } else {
            runs.push_back({where[i], where[i]});
        }
    }
    std::vector<Spindle> found;
    for (auto [a, b] : runs) {
        const double duration = double(b - a) / rate;
        if (!(duration > s.minSeconds && duration < s.maxSeconds)) continue;
        Spindle sp;
        sp.first = a, sp.last = b;
        // Peak-to-peak and RMS of the linearly detrended broadband signal.
        const size_t m = b - a + 1;
        double mx = (double(m) - 1) / 2, my = 0, sxy = 0, sxx = 0;
        for (size_t j = 0; j < m; ++j) my += broad[a + j];
        my /= double(m);
        for (size_t j = 0; j < m; ++j) {
            sxy += (double(j) - mx) * (broad[a + j] - my);
            sxx += (double(j) - mx) * (double(j) - mx);
        }
        const double slope = sxx > 0 ? sxy / sxx : 0;
        double lo = INFINITY, hi = -INFINITY, sq = 0;
        std::vector<double> detrended(m);
        for (size_t j = 0; j < m; ++j) {
            const double v = broad[a + j] - my - slope * (double(j) - mx);
            detrended[j] = v;
            lo = std::min(lo, v), hi = std::max(hi, v), sq += v * v;
        }
        sp.peak = a + mostProminentPeak(detrended, spindlePeakDistance(rate));
        sp.peakToPeakUV = hi - lo;
        sp.rmsUV = std::sqrt(sq / double(m));
        // Frequency from the zero crossings of the sigma signal between the first and last crossing.
        std::vector<double> crossings;
        for (size_t i = a + 1; i <= b; ++i) {
            if ((sigma[i - 1] < 0) != (sigma[i] < 0)) {
                crossings.push_back(double(i - 1) + sigma[i - 1] / (sigma[i - 1] - sigma[i]));
            }
        }
        if (crossings.size() >= 3) {
            sp.frequencyHz = double(crossings.size() - 1) / 2 / ((crossings.back() - crossings.front()) / rate);
        }
        std::vector<double> rel;
        for (size_t k = 0; k < frameTime.size(); ++k) {
            if (frameTime[k] >= double(a) / rate && frameTime[k] <= double(b) / rate) rel.push_back(relCoarse[k]);
        }
        if (!rel.empty()) {
            std::nth_element(rel.begin(), rel.begin() + rel.size() / 2, rel.end());
            sp.relativePower = rel[rel.size() / 2];
        }
        found.push_back(sp);
    }
    return found;
}

// Downsampling factor that keeps at least 100 Hz.
inline size_t spindleDecimation(double rate) { return std::max<size_t>(1, size_t(std::floor(rate / 100))); }

// One display row to search, with its index in the trace view.
struct SpindleRow {
    size_t display = 0;
    RowSpec spec;
};
// A candidate in recording frames, on display row `display`.
struct SpindleCandidate {
    size_t display = 0;
    uint64_t first = 0, length = 0;
    Spindle spindle;
    uint64_t peak = 0; // recording frame of spindle.peak
};
// A slow wave in recording frames (start to closing zero crossing), on display row `display`.
struct SlowWaveCandidate {
    size_t display = 0;
    uint64_t first = 0, length = 0;
    uint64_t negPeak = 0, mid = 0, posPeak = 0;
    SlowWave wave;
    uint64_t sigmaPeak = 0;   // recording frame of wave.sigmaPeak, when wave.coupling
    bool withSpindle = false; // a spindle on the same row overlaps ±1 s around the negative peak
};

// Candidates (spindles or slow waves) that overlap in time on any rows form one group, so an event
// seen on C3 and C4 is one step. Frames are of the recording; last is excluded.
struct SpindleGroup {
    uint64_t first = 0, last = 0;
    double centre() const { return 0.5 * double(first + last); }
};

template <typename Candidate> std::vector<SpindleGroup> groupEvents(std::vector<Candidate> candidates) {
    std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<SpindleGroup> groups;
    for (const auto &c : candidates) {
        if (!groups.empty() && c.first < groups.back().last) {
            groups.back().last = std::max(groups.back().last, c.first + c.length);
        } else {
            groups.push_back({c.first, c.first + c.length});
        }
    }
    return groups;
}

inline std::vector<SpindleGroup> groupSpindles(std::vector<SpindleCandidate> candidates) {
    return groupEvents(std::move(candidates));
}

// Whether a group shows in the window [first, first + length).
inline bool spindleGroupVisible(const SpindleGroup &g, uint64_t first, uint64_t length) {
    return g.first < first + length && g.last > first;
}

// The group to step to. From a current group still in view, the one after or before it; otherwise
// the first group whose centre lies after (or before) the window's centre. None past either end.
inline std::optional<size_t> stepSpindleGroup(const std::vector<SpindleGroup> &groups, std::optional<size_t> current,
                                              uint64_t first, uint64_t length, bool forward) {
    if (current && *current < groups.size() && spindleGroupVisible(groups[*current], first, length)) {
        if (forward) return *current + 1 < groups.size() ? std::optional<size_t>(*current + 1) : std::nullopt;
        return *current > 0 ? std::optional<size_t>(*current - 1) : std::nullopt;
    }
    const double centre = double(first) + 0.5 * double(length);
    if (forward) {
        for (size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].centre() > centre) return i;
        }
    } else {
        for (size_t i = groups.size(); i-- > 0;) {
            if (groups[i].centre() < centre) return i;
        }
    }
    return std::nullopt;
}

// Density bins for the whole-recording strip: the narrowest of 10 s, 30 s, 1, 2, 5, 10 or 20 min
// that gives the recording at most 250 bins (2 min for nights up to 8 h).
inline uint64_t spindleBinFrames(uint64_t frames, double rate) {
    uint64_t bin = 1;
    for (double seconds : {10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0}) {
        bin = std::max<uint64_t>(1, uint64_t(std::llround(seconds * rate)));
        if ((frames + bin - 1) / bin <= 250) break;
    }
    return bin;
}

// Groups whose centre falls in each bin, and the frames of the bin that were searched: N1-N3 (or N2-N3
// without N1, as for slow waves) when there are stage spans, otherwise the whole bin, as in
// SleepEventJob. The last bin may be partial.
struct SpindleBin {
    size_t count = 0;
    uint64_t searched = 0;
    double perMinute(double rate) const { return searched ? count / (double(searched) / rate / 60) : 0; }
};

inline std::vector<SpindleBin> spindleDensity(const std::vector<SpindleGroup> &groups,
                                              const std::vector<StageSpan> &stages, uint64_t frames,
                                              uint64_t binFrames, bool withN1 = true) {
    if (!frames || !binFrames) return {};
    std::vector<SpindleBin> bins((frames + binFrames - 1) / binFrames);
    if (stages.empty()) {
        for (size_t i = 0; i < bins.size(); ++i) bins[i].searched = std::min(frames, (i + 1) * binFrames) - i * binFrames;
    } else {
        for (const auto &span : stages) {
            if (span.stage != Stage::N2 && span.stage != Stage::N3 && !(withN1 && span.stage == Stage::N1)) continue;
            const uint64_t a = std::min(span.start, frames), b = std::min(span.start + span.length, frames);
            for (uint64_t at = a; at < b;) {
                const size_t i = size_t(at / binFrames);
                const uint64_t end = std::min(b, (i + 1) * binFrames);
                bins[i].searched += end - at;
                at = end;
            }
        }
    }
    for (const auto &g : groups) {
        const size_t i = std::min(bins.size() - 1, size_t(g.centre() / double(binFrames)));
        ++bins[i].count;
    }
    return bins;
}

// Reads the whole recording once in the background, keeps each row downsampled to about 100 Hz,
// then detects spindle candidates and slow waves in every row.
class SleepEventJob {
  public:
    SleepEventJob(std::string path, std::vector<SpindleRow> rows, std::vector<size_t> averaged,
                  std::vector<StageSpan> stages, SpindleSettings settings = {}, SlowWaveSettings waveSettings = {})
        : path(std::move(path)), rows(std::move(rows)), averaged(std::move(averaged)), stages(std::move(stages)),
          settings(settings), waveSettings(waveSettings) {
        worker = std::thread([this] { run(); });
    }
    SleepEventJob(const SleepEventJob &) = delete;
    SleepEventJob &operator=(const SleepEventJob &) = delete;
    ~SleepEventJob() {
        cancel = true;
        if (worker.joinable()) worker.join();
    }
    // 0-1: the read pass is the first 90%, detection the rest.
    double progress() const { return fraction.load(); }
    bool finished() const { return complete.load(); }
    bool staged() const { return !stages.empty(); }
    double analysisRate() const { return downsampled.load(); }
    std::string error() const {
        std::lock_guard lock(mutex);
        return failure;
    }
    // Candidates sorted by onset; complete once finished(). Spindles are searched in N1-N3 and slow
    // waves in N2-N3 when there are stage spans (YASA's defaults), otherwise everywhere.
    std::vector<SpindleCandidate> spindles() const {
        std::lock_guard lock(mutex);
        return found;
    }
    std::vector<SlowWaveCandidate> slowWaves() const {
        std::lock_guard lock(mutex);
        return waves;
    }

  private:
    void run() {
        try {
            eeg::Recording recording(path);
            const double rate = recording.rate;
            const size_t q = spindleDecimation(rate), channels = recording.channels.size();
            downsampled = rate / double(q);
            const uint64_t frames = recording.frames;
            std::vector<Biquad> antialias;
            if (q > 1) antialias = butterworth(8, 0.4 * rate / double(q), rate, false);
            // 60 s chunks with 2 s of real context each side, so the zero-phase anti-alias filter is
            // continuous across chunk boundaries.
            const uint64_t chunkFrames = uint64_t(60 * rate), margin = uint64_t(2 * rate);
            std::vector<std::vector<float>> night(rows.size());
            for (auto &row : night) row.reserve(size_t(frames / q + 1));
            std::vector<float> chunk;
            std::vector<double> x, average;
            std::vector<double> previous(rows.size(), 0.0);
            for (uint64_t start = 0; start < frames && !cancel; start += chunkFrames) {
                const uint64_t count = std::min(chunkFrames, frames - start);
                const uint64_t before = std::min(margin, start), after = std::min(margin, frames - start - count);
                const size_t width = size_t(before + count + after);
                chunk.resize(width * channels);
                recording.read(start - before, width, chunk.data());
                if (!averaged.empty()) {
                    average.assign(width, 0.0);
                    for (size_t ch : averaged) {
                        for (size_t j = 0; j < width; ++j) average[j] += chunk[ch * width + j];
                    }
                    for (auto &v : average) v /= double(averaged.size());
                }
                for (size_t r = 0; r < rows.size(); ++r) {
                    x.resize(width);
                    for (size_t j = 0; j < width; ++j) {
                        double sum = 0;
                        for (auto [ch, weight] : rows[r].spec.terms) sum += weight * chunk[ch * width + j];
                        if (rows[r].spec.minusAverage && !average.empty()) sum -= average[j];
                        x[j] = std::isfinite(sum) ? (previous[r] = sum) : previous[r];
                    }
                    if (!antialias.empty()) {
                        filtfilt(antialias, x, size_t(margin - before), size_t(margin - after));
                    }
                    // Keep frames that are multiples of q, so chunks join without gaps or repeats.
                    for (uint64_t f = (start + q - 1) / q * q; f < start + count; f += q) {
                        night[r].push_back(float(x[size_t(f - start + before)]));
                    }
                }
                fraction = 0.9 * double(start + count) / double(frames);
            }
            if (cancel) {
                complete = true;
                return;
            }
            const double analysis = rate / double(q);
            auto stageMask = [&](bool withN1) {
                std::vector<uint8_t> mask;
                if (stages.empty()) return mask;
                const size_t n = night.empty() ? 0 : night.front().size();
                mask.assign(n, 0);
                for (const auto &span : stages) {
                    if (span.stage != Stage::N2 && span.stage != Stage::N3 && !(withN1 && span.stage == Stage::N1)) continue;
                    const size_t a = size_t((span.start + q - 1) / q), b = size_t(std::min<uint64_t>((span.start + span.length + q - 1) / q, n));
                    for (size_t i = a; i < b; ++i) mask[i] = 1;
                }
                return mask;
            };
            const auto spindleMask = stageMask(true), waveMask = stageMask(false);
            std::vector<SpindleCandidate> all;
            std::vector<SlowWaveCandidate> slow;
            for (size_t r = 0; r < rows.size() && !cancel; ++r) {
                const auto rowSpindles = detectSpindles(night[r], analysis, spindleMask, settings);
                for (const auto &sp : rowSpindles) {
                    all.push_back({rows[r].display, uint64_t(sp.first) * q, uint64_t(sp.last - sp.first + 1) * q, sp,
                                   uint64_t(sp.peak) * q});
                }
                std::vector<double> filtered;
                auto rowWaves = detectSlowWaves(night[r], analysis, waveMask, waveSettings, &filtered);
                coupleSlowWaves(night[r], filtered, analysis, rowWaves);
                const double window = std::round(CouplingSettings{}.windowS * analysis);
                for (const auto &w : rowWaves) {
                    SlowWaveCandidate c{rows[r].display, uint64_t(w.start) * q, uint64_t(w.end - w.start) * q,
                                        uint64_t(w.negPeak) * q, uint64_t(w.mid) * q, uint64_t(w.posPeak) * q, w};
                    c.sigmaPeak = uint64_t(w.sigmaPeak) * q;
                    for (const auto &sp : rowSpindles) {
                        c.withSpindle |= double(sp.first) <= double(w.negPeak) + window &&
                                         double(sp.last) >= double(w.negPeak) - window;
                    }
                    slow.push_back(c);
                }
                fraction = 0.9 + 0.1 * double(r + 1) / double(rows.size());
            }
            std::sort(all.begin(), all.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            std::sort(slow.begin(), slow.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            std::lock_guard lock(mutex);
            found = std::move(all);
            waves = std::move(slow);
        } catch (const std::exception &e) {
            std::lock_guard lock(mutex);
            failure = e.what();
        }
        fraction = 1.0;
        complete = true;
    }

    std::string path;
    std::vector<SpindleRow> rows;
    std::vector<size_t> averaged;
    std::vector<StageSpan> stages;
    SpindleSettings settings;
    SlowWaveSettings waveSettings;
    std::thread worker;
    std::atomic<bool> cancel{false}, complete{false};
    std::atomic<double> fraction{0.0}, downsampled{0.0};
    mutable std::mutex mutex;
    std::vector<SpindleCandidate> found;
    std::vector<SlowWaveCandidate> waves;
    std::string failure;
};
} // namespace EEG
