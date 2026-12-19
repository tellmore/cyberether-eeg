#pragma once
// Event-related spectral perturbation (ERSP) and inter-trial coherence (ITC) by Morlet wavelets, as
// MNE's tfr_array_morlet(..., output="avg_power_itc") followed by rescale(): each epoch of every
// row is convolved with complex Morlet wavelets, power |w|² is averaged over the epochs of a
// condition, and the ITC is the length of the mean unit phasor w/|w|. The ERSP is that average
// power against its mean over the baseline interval, in dB (10·log10 of MNE's "logratio") or percent
// (100 × MNE's "percent").
//
// Each epoch is read with half a wavelet of real data on either side, so the window itself has no
// edge effects; epochs without that margin in the recording are dropped. The same filter and
// peak-to-peak rejection as the epoch average apply.
#include "epochs.hh"
#include "fft.hh"
#include <bit>
#include <complex>
#include <numbers>

namespace EEG {

struct TfrSpec {
    double startS = -1, endS = 4;                    // window around each event
    double baselineStartS = -1, baselineEndS = 0;    // power reference; empty: none
    double rejectUV = 150;                           // peak-to-peak limit on EEG rows; 0: none
    double freqMinHz = 2, freqMaxHz = 40;            // wavelet frequencies, in 1 Hz steps
    double cyclesPerHz = 0.5;                        // n_cycles = cyclesPerHz × f (MNE's freqs / 2)
    EpochSpec window() const { return {startS, endS, baselineStartS, baselineEndS, rejectUV}; }
    std::vector<double> frequencies(double rate) const {
        std::vector<double> f;
        for (double v = freqMinHz; v <= freqMaxHz + 1e-9 && v < rate / 2; v += 1) f.push_back(v);
        return f;
    }
    // Output every step-th sample, on multiples of step from the event so time 0 is included: about
    // 100 per second, and at most 600 per epoch.
    size_t step(double rate) const {
        const size_t m = window().size(rate);
        return std::max<size_t>({1, size_t(std::lround(rate / 100)), (m + 599) / 600});
    }
};

// MNE's morlet(sfreq, f, n_cycles, zero_mean=True): a Gaussian of SD n_cycles / (2πf) out to 5 SD
// (with a sample at exactly 0), minus the offset that makes its real part zero-mean, scaled so its
// norm is √2.
inline std::vector<std::complex<double>> morletWavelet(double rate, double f, double cycles) {
    const double sigma = cycles / (2 * std::numbers::pi * f);
    const size_t half = size_t(std::max(1.0, std::ceil(5 * sigma * rate))) - 1;
    const double offset = std::exp(-2 * std::pow(std::numbers::pi * f * sigma, 2));
    std::vector<std::complex<double>> w(2 * half + 1);
    double norm = 0;
    for (size_t k = 0; k < w.size(); ++k) {
        const double t = (double(k) - double(half)) / rate;
        w[k] = (std::polar(1.0, 2 * std::numbers::pi * f * t) - offset) * std::exp(-t * t / (2 * sigma * sigma));
        norm += std::norm(w[k]);
    }
    const double scale = std::sqrt(0.5) * std::sqrt(norm);
    for (auto &v : w) v /= scale;
    return w;
}

// One condition's result: power (µV²) and ITC per row, as [frequency][time] flattened, with each
// row's mean baseline power per frequency.
struct ConditionTfr {
    std::string name;
    size_t events = 0, kept = 0, rejected = 0, outside = 0;
    std::vector<std::vector<double>> power, itc, baseline;
};

// The ERSP of power p against baseline power b: dB, or percent change; NaN without a baseline.
inline double erspValue(double p, double b, bool percent) {
    if (!(b > 0) || !(p > 0)) return NAN;
    return percent ? 100 * (p - b) / b : 10 * std::log10(p / b);
}

class TfrJob {
  public:
    TfrJob(std::string path, std::vector<RowSpec> rows, std::vector<size_t> averaged, std::vector<FilterSpec> filters,
           std::vector<bool> rejects, std::vector<EpochCondition> conditions, TfrSpec spec)
        : path(std::move(path)), rows(std::move(rows)), averaged(std::move(averaged)), filters(std::move(filters)),
          rejects(std::move(rejects)), conditions(std::move(conditions)), spec(spec) {
        worker = std::thread([this] { run(); });
    }
    TfrJob(const TfrJob &) = delete;
    TfrJob &operator=(const TfrJob &) = delete;
    ~TfrJob() {
        cancel = true;
        if (worker.joinable()) worker.join();
    }
    double progress() const { return fraction.load(); }
    bool finished() const { return complete.load(); }
    std::string error() const {
        std::lock_guard lock(mutex);
        return failure;
    }
    // Complete once finished(): frequencies, output times (s) and each condition in order.
    std::vector<double> frequencies() const {
        std::lock_guard lock(mutex);
        return freqs;
    }
    std::vector<double> times() const {
        std::lock_guard lock(mutex);
        return outTimes;
    }
    std::vector<ConditionTfr> results() const {
        std::lock_guard lock(mutex);
        return out;
    }

  private:
    void run() {
        try {
            eeg::Recording recording(path);
            const double rate = recording.rate;
            const auto window = spec.window();
            const size_t m = window.size(rate);
            const auto f = spec.frequencies(rate);
            if (f.empty()) throw std::runtime_error("no wavelet frequency below the Nyquist frequency");
            // Output samples: window indices on multiples of the step from the event.
            const size_t step = spec.step(rate);
            const int64_t first = window.first(rate);
            std::vector<size_t> picks;
            std::vector<double> times;
            for (size_t i = 0; i < m; ++i) {
                if ((first + int64_t(i)) % int64_t(step) == 0) {
                    picks.push_back(i);
                    times.push_back(double(first + int64_t(i)) / rate);
                }
            }
            // Baseline output samples, as MNE's rescale on the decimated times.
            std::vector<size_t> base;
            for (size_t j = 0; j < times.size(); ++j) {
                if (window.baselineEndS > window.baselineStartS && times[j] >= window.baselineStartS - 1e-9 &&
                    times[j] <= window.baselineEndS + 1e-9) {
                    base.push_back(j);
                }
            }
            // Wavelets, all spanning at most `half` samples each side; their FFTs, placed so the
            // circular convolution is centred.
            std::vector<std::vector<std::complex<double>>> wavelets;
            size_t half = 0;
            for (double v : f) {
                wavelets.push_back(morletWavelet(rate, v, spec.cyclesPerHz * v));
                half = std::max(half, wavelets.back().size() / 2);
            }
            const size_t span = m + 2 * half, n = std::bit_ceil(std::max<size_t>(span, 2));
            FFT fft(n);
            std::vector<std::vector<float>> wr(f.size(), std::vector<float>(n, 0.f)), wi = wr;
            for (size_t q = 0; q < f.size(); ++q) {
                const auto &w = wavelets[q];
                const long h = long(w.size() / 2);
                for (long k = -h; k <= h; ++k) {
                    const size_t at = size_t((k + long(n)) % long(n));
                    wr[q][at] = float(w[size_t(k + h)].real());
                    wi[q][at] = float(w[size_t(k + h)].imag());
                }
                fft.forward(wr[q].data(), wi[q].data());
            }
            const size_t cells = f.size() * picks.size();
            std::vector<ConditionTfr> results(conditions.size());
            std::vector<std::vector<std::vector<double>>> phaseRe(conditions.size()), phaseIm(conditions.size());
            for (size_t c = 0; c < conditions.size(); ++c) {
                results[c].name = conditions[c].name;
                results[c].events = conditions[c].onsets.size();
                results[c].power.assign(rows.size(), std::vector<double>(cells, 0.0));
                phaseRe[c].assign(rows.size(), std::vector<double>(cells, 0.0));
                phaseIm[c].assign(rows.size(), std::vector<double>(cells, 0.0));
            }
            std::vector<float> xr(n), xi(n), yr(n), yi(n);
            std::vector<size_t> outside;
            forEachEpoch(recording, rows, averaged, filters, conditions, first, m, half, outside, cancel, fraction,
                         [&](size_t c, std::vector<std::vector<double>> &epoch) {
                             if (exceedsPeakToPeak(epoch, rejects, half, m, window.rejectUV)) {
                                 ++results[c].rejected;
                                 return;
                             }
                             ++results[c].kept;
                             for (size_t r = 0; r < rows.size(); ++r) {
                                 std::fill(xr.begin(), xr.end(), 0.f);
                                 std::fill(xi.begin(), xi.end(), 0.f);
                                 for (size_t i = 0; i < span; ++i) xr[i] = float(epoch[r][i]);
                                 fft.forward(xr.data(), xi.data());
                                 auto &power = results[c].power[r];
                                 auto &re = phaseRe[c][r], &im = phaseIm[c][r];
                                 for (size_t q = 0; q < f.size(); ++q) {
                                     // Product, then the inverse as conj(FFT(conj(Y))) / n.
                                     for (size_t i = 0; i < n; ++i) {
                                         yr[i] = xr[i] * wr[q][i] - xi[i] * wi[q][i];
                                         yi[i] = -(xr[i] * wi[q][i] + xi[i] * wr[q][i]);
                                     }
                                     fft.forward(yr.data(), yi.data());
                                     for (size_t j = 0; j < picks.size(); ++j) {
                                         // Window sample i sits at i + half in the padded epoch.
                                         const size_t at = picks[j] + half;
                                         const double a = double(yr[at]) / double(n), b = -double(yi[at]) / double(n);
                                         const double p = a * a + b * b, magnitude = std::sqrt(p);
                                         const size_t cell = q * picks.size() + j;
                                         power[cell] += p;
                                         if (magnitude > 0) {
                                             re[cell] += a / magnitude;
                                             im[cell] += b / magnitude;
                                         }
                                     }
                                 }
                             }
                         });
            for (size_t c = 0; c < results.size(); ++c) {
                auto &result = results[c];
                result.outside = outside[c];
                result.itc.assign(rows.size(), std::vector<double>(cells, 0.0));
                result.baseline.assign(rows.size(), std::vector<double>(f.size(), NAN));
                if (!result.kept) {
                    result.power.assign(rows.size(), {});
                    result.itc.assign(rows.size(), {});
                    continue;
                }
                const double k = double(result.kept);
                for (size_t r = 0; r < rows.size(); ++r) {
                    for (size_t cell = 0; cell < cells; ++cell) {
                        result.power[r][cell] /= k;
                        result.itc[r][cell] = std::hypot(phaseRe[c][r][cell], phaseIm[c][r][cell]) / k;
                    }
                    for (size_t q = 0; q < f.size() && !base.empty(); ++q) {
                        double sum = 0;
                        for (size_t j : base) sum += result.power[r][q * picks.size() + j];
                        result.baseline[r][q] = sum / double(base.size());
                    }
                }
            }
            std::lock_guard lock(mutex);
            freqs = f;
            outTimes = std::move(times);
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
    TfrSpec spec;
    std::thread worker;
    mutable std::mutex mutex;
    std::vector<double> freqs, outTimes;
    std::vector<ConditionTfr> out;
    std::string failure;
    std::atomic<double> fraction{0};
    std::atomic<bool> complete{false}, cancel{false};
};

} // namespace EEG
