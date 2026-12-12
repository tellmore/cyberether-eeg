#pragma once
// Slow-oscillation (slow-wave) detection after YASA 0.8.1's sw_detect (Vallat & Walker 2021), with its
// default thresholds:
//   - the signal is band-passed 0.3-1.5 Hz with the same zero-phase FIR filter MNE builds for YASA
//     (Hamming-windowed, -6 dB at 0.2 and 1.6 Hz, 16.5 s long, odd-reflection padding);
//   - negative peaks of -40 to -200 uV are paired with the next positive peak of 10 to 150 uV, and
//     the pair must reach 75-350 uV peak to peak;
//   - the wave runs from the zero crossing before the negative peak to the one after the positive
//     peak; the negative half lasts 0.3-1.5 s and the positive half 0.1-1 s, sharing the middle
//     crossing;
//   - waves sharing a start or an end with another are all dropped, as YASA's drop_duplicates does.
// With a mask, only peaks on masked samples count (YASA's N2/N3 hypnogram gating).
#include "fft.hh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numbers>
#include <vector>

namespace EEG {

struct SlowWaveSettings {
    double lowHz = 0.3, highHz = 1.5, transitionHz = 0.2;
    double negMinUV = 40, negMaxUV = 200, posMinUV = 10, posMaxUV = 150, ptpMinUV = 75, ptpMaxUV = 350;
    double negMinS = 0.3, negMaxS = 1.5, posMinS = 0.1, posMaxS = 1.0;
};

// Sample indices of the analysed signal; end is the closing zero crossing.
struct SlowWave {
    size_t start = 0, negPeak = 0, mid = 0, posPeak = 0, end = 0;
    double negUV = 0, posUV = 0, ptpUV = 0, slope = 0; // slope in uV/s, from the negative peak to mid
    double frequencyHz = 0;
    // Coupling with sigma activity (src/coupling.hh), when its ±1 s window fits in the signal.
    bool coupling = false;
    size_t sigmaPeak = 0;    // sample of the largest sigma envelope within ±1 s of the negative peak
    double phase = 0;        // slow-wave phase there, in radians (0 = positive peak, ±π = trough)
    double ndPAC = 0;        // normalized direct PAC over the window; 0 when not significant (p 0.05)
};

// scipy.signal.firwin(n, cutoff, window="hamming") low-pass, cutoff as a fraction of Nyquist.
inline std::vector<double> firwinLowpass(size_t n, double cutoff) {
    std::vector<double> h(n);
    const double centre = 0.5 * double(n - 1);
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        const double m = double(i) - centre, x = cutoff * m;
        const double sinc = x == 0 ? 1.0 : std::sin(std::numbers::pi * x) / (std::numbers::pi * x);
        const double window = 0.54 - 0.46 * std::cos(2 * std::numbers::pi * double(i) / double(n - 1));
        sum += h[i] = cutoff * sinc * window;
    }
    for (auto &v : h) v /= sum;
    return h;
}

// MNE's firwin band-pass for l_freq/h_freq with the given transition widths: a low-pass at each -6 dB
// edge, each as long as its transition needs (3.3 / transition s), centred in the longest.
inline std::vector<double> mneBandpass(double lowHz, double highHz, double lowTransHz, double highTransHz,
                                       double rate) {
    auto odd = [](double samples) {
        size_t n = size_t(std::llround(samples));
        return n + 1 - n % 2;
    };
    const size_t nLow = odd(3.3 * rate / lowTransHz), nHigh = odd(3.3 * rate / highTransHz);
    const size_t n = std::max(nLow, nHigh);
    std::vector<double> h(n, 0.0);
    const double nyquist = rate / 2;
    auto add = [&](size_t length, double edgeHz, double sign) {
        const auto lp = firwinLowpass(length, edgeHz / nyquist);
        const size_t offset = (n - length) / 2;
        for (size_t i = 0; i < length; ++i) h[offset + i] += sign * lp[i];
    };
    add(nHigh, highHz + highTransHz / 2, 1);
    add(nLow, lowHz - lowTransHz / 2, -1);
    return h;
}

// Zero-phase FIR filtering as MNE's overlap-add filter does it: odd-reflection padding of len(h) - 1
// samples each side, linear convolution by FFT blocks, and the centred output.
inline std::vector<double> firZeroPhase(const std::vector<double> &x, const std::vector<double> &h) {
    const size_t n = x.size(), taps = h.size();
    if (!n || taps < 2) return x;
    const size_t edge = std::min(taps, n) - 1;
    std::vector<double> padded;
    padded.reserve(n + 2 * edge);
    for (size_t k = edge; k >= 1; --k) padded.push_back(k < n ? 2 * x[0] - x[k] : 0.0);
    padded.insert(padded.end(), x.begin(), x.end());
    for (size_t k = 1; k <= edge; ++k) padded.push_back(k < n ? 2 * x[n - 1] - x[n - 1 - k] : 0.0);
    // Block length: a power of two of at least four times the filter.
    size_t size = 1;
    while (size < 4 * taps) size <<= 1;
    const size_t step = size - taps + 1;
    FFT fft(size);
    std::vector<float> hr(size, 0.0f), hi(size, 0.0f), br(size), bi(size);
    for (size_t i = 0; i < taps; ++i) hr[i] = float(h[i]);
    fft.forward(hr.data(), hi.data());
    std::vector<double> full(padded.size() + taps - 1, 0.0);
    for (size_t at = 0; at < padded.size(); at += step) {
        const size_t count = std::min(step, padded.size() - at);
        std::fill(br.begin(), br.end(), 0.0f);
        std::fill(bi.begin(), bi.end(), 0.0f);
        for (size_t i = 0; i < count; ++i) br[i] = float(padded[at + i]);
        fft.forward(br.data(), bi.data());
        // Multiply, then invert as conj(FFT(conj(X))) / size.
        for (size_t i = 0; i < size; ++i) {
            const double r = double(br[i]) * hr[i] - double(bi[i]) * hi[i];
            const double im = double(br[i]) * hi[i] + double(bi[i]) * hr[i];
            br[i] = float(r);
            bi[i] = float(-im);
        }
        fft.forward(br.data(), bi.data());
        for (size_t i = 0; i < count + taps - 1 && at + i < full.size(); ++i) full[at + i] += double(br[i]) / double(size);
    }
    // The filter's centre is at (taps - 1) / 2; the data start edge samples into the padded signal.
    std::vector<double> y(n);
    const size_t shift = edge + (taps - 1) / 2;
    for (size_t i = 0; i < n; ++i) y[i] = full[i + shift];
    return y;
}

// scipy.signal.find_peaks(x, height=(lo, hi)) without other conditions: local maxima (the middle of a
// flat top), with lo <= height <= hi.
inline std::vector<size_t> findPeaks(const std::vector<double> &x, double lo, double hi) {
    std::vector<size_t> peaks;
    const size_t n = x.size();
    if (n < 3) return peaks;
    for (size_t i = 1; i + 1 < n; ++i) {
        if (x[i - 1] < x[i]) {
            size_t ahead = i + 1;
            while (ahead < n - 1 && x[ahead] == x[i]) ++ahead;
            if (x[ahead] < x[i]) {
                const size_t peak = (i + ahead - 1) / 2;
                if (x[peak] >= lo && x[peak] <= hi) peaks.push_back(peak);
                i = ahead;
            }
        }
    }
    return peaks;
}

// The filtered signal is returned through `filtered` when given, for display or tests.
inline std::vector<SlowWave> detectSlowWaves(const std::vector<float> &signal, double rate,
                                             const std::vector<uint8_t> &mask = {}, const SlowWaveSettings &s = {},
                                             std::vector<double> *filtered = nullptr) {
    const size_t n = signal.size();
    if (n < size_t(10 * rate) || rate < 4 * (s.highHz + s.transitionHz)) return {};
    std::vector<double> x(signal.begin(), signal.end());
    {
        // YASA skips channels whose 5%-trimmed SD is outside 0.1-1000 uV (wrong units or flat).
        std::vector<double> sorted(x);
        std::sort(sorted.begin(), sorted.end());
        const size_t lower = size_t(0.05 * double(n)), upper = n - lower;
        double mean = 0, sum = 0;
        for (size_t i = lower; i < upper; ++i) mean += sorted[i];
        mean /= double(upper - lower);
        for (size_t i = lower; i < upper; ++i) sum += (sorted[i] - mean) * (sorted[i] - mean);
        const double sd = upper > lower + 1 ? std::sqrt(sum / double(upper - lower - 1)) : 0;
        if (!(sd > 0.1 && sd < 1e3)) return {};
    }
    const auto f = firZeroPhase(x, mneBandpass(s.lowHz, s.highHz, s.transitionHz, s.transitionHz, rate));
    if (filtered) *filtered = f;
    auto allowed = [&](size_t i) { return mask.empty() || (i < mask.size() && mask[i]); };

    std::vector<double> negated(n);
    for (size_t i = 0; i < n; ++i) negated[i] = -f[i];
    std::vector<size_t> negs, poss;
    for (size_t p : findPeaks(negated, s.negMinUV, s.negMaxUV)) if (allowed(p)) negs.push_back(p);
    for (size_t p : findPeaks(f, s.posMinUV, s.posMaxUV)) if (allowed(p)) poss.push_back(p);
    if (negs.empty() || poss.empty()) return {};
    if (poss.back() < negs.back()) poss.push_back(negs.back() + 1);

    // Each negative peak with the first positive peak at or after it, kept when peak to peak fits.
    std::vector<size_t> neg, pos;
    for (size_t p : negs) {
        const size_t q = *std::lower_bound(poss.begin(), poss.end(), p);
        const double ptp = std::abs(f[p]) + f[q];
        if (ptp > s.ptpMinUV && ptp < s.ptpMaxUV) {
            neg.push_back(p);
            pos.push_back(q);
        }
    }
    if (neg.empty()) return {};
    std::vector<int64_t> zc;
    for (size_t i = 0; i + 1 < n; ++i) {
        if (std::signbit(f[i]) != std::signbit(f[i + 1])) zc.push_back(int64_t(i));
    }
    if (zc.empty()) return {};
    const int64_t last = int64_t(std::max(pos.back(), neg.back()));
    if (zc.back() < last) zc.push_back(last);
    // numpy's zc[i - 1] wraps to the last crossing when i is 0; kept for identical results.
    auto around = [&](size_t peak, int64_t &previous, int64_t &following) {
        const size_t k = size_t(std::lower_bound(zc.begin(), zc.end(), int64_t(peak)) - zc.begin());
        previous = zc[k == 0 ? zc.size() - 1 : k - 1] - int64_t(peak);
        following = zc[std::min(k, zc.size() - 1)] - int64_t(peak);
    };
    auto round4 = [](double v) { return std::nearbyint(v * 1e4) / 1e4; };
    std::vector<SlowWave> waves;
    for (size_t i = 0; i < neg.size(); ++i) {
        int64_t pn, fn, pp, fp;
        around(neg[i], pn, fn);
        around(pos[i], pp, fp);
        const double negDur = double(std::llabs(pn) + fn) / rate, posDur = double(std::llabs(pp) + fp) / rate;
        const double start = double(int64_t(neg[i]) + pn) / rate, end = double(int64_t(pos[i]) + fp) / rate;
        const double mid = double(int64_t(neg[i]) + fn) / rate, negAt = double(neg[i]) / rate;
        const double dur = round4(end - start), both = round4(posDur + negDur);
        const double trough = std::abs(f[neg[i]]), slope = trough / (mid - negAt);
        const bool good = pn != 0 && fn != 0 && pp != 0 && fp != 0 && dur == both &&
                          dur <= s.negMaxS + s.posMaxS && dur >= s.negMinS + s.posMinS && negDur > s.negMinS &&
                          negDur < s.negMaxS && posDur > s.posMinS && posDur < s.posMaxS && mid > start &&
                          mid < end && std::isfinite(slope) && slope > 0;
        if (!good) continue;
        SlowWave w;
        w.start = size_t(int64_t(neg[i]) + pn);
        w.negPeak = neg[i];
        w.mid = size_t(int64_t(neg[i]) + fn);
        w.posPeak = pos[i];
        w.end = size_t(int64_t(pos[i]) + fp);
        w.negUV = f[neg[i]];
        w.posUV = f[pos[i]];
        w.ptpUV = trough + f[pos[i]];
        w.slope = slope;
        w.frequencyHz = 1 / dur;
        waves.push_back(w);
    }
    // drop_duplicates(keep=False) on Start, then on End.
    auto dropShared = [&](auto key) {
        std::map<size_t, int> counts;
        for (const auto &w : waves) ++counts[key(w)];
        std::erase_if(waves, [&](const SlowWave &w) { return counts[key(w)] > 1; });
    };
    dropShared([](const SlowWave &w) { return w.start; });
    dropShared([](const SlowWave &w) { return w.end; });
    return waves;
}

} // namespace EEG
