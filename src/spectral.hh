#pragma once
// Power spectral density estimates in µV²/Hz (one-sided), shared by the waterfall, PSD and
// overview displays. Uses EEG::FFT (Accelerate on Mac, portable radix-2 elsewhere).
#include "fft.hh"
#include <memory>
#include <numeric>
#include <vector>

namespace EEG {
struct Band {
    const char *symbol;
    double lo, hi;
};
// Conventional sleep/resting-state bands. Sigma (spindles) overlaps the top of alpha.
inline const std::vector<Band> &bands() {
    static const std::vector<Band> table{
        {"δ", 0.5, 4}, {"θ", 4, 8}, {"α", 8, 12}, {"σ", 11, 16}, {"β", 16, 30}};
    return table;
}
// Frequencies where a guide line is drawn between bands.
inline const std::vector<double> &bandEdges() {
    static const std::vector<double> edges{4, 8, 12, 16, 30};
    return edges;
}

// Periodogram of one segment with a given taper. `segment` must have the taper's length.
class Periodogram {
  public:
    explicit Periodogram(size_t n) : n(n), fft(n), real(n), imag(n) {}
    size_t size() const { return n; }
    // Adds this segment's one-sided PSD (mean removed) times `weight` into `psd` (n/2+1 bins).
    // Returns false if the segment contains non-finite samples.
    template <typename T>
    bool accumulate(const T *segment, const std::vector<float> &taper, double energy, double rate, double weight,
                    std::vector<double> &psd) {
        double mean = 0;
        for (size_t j = 0; j < n; ++j) mean += segment[j];
        mean /= double(n);
        if (!std::isfinite(mean)) return false;
        for (size_t j = 0; j < n; ++j) real[j] = float((segment[j] - mean) * taper[j]);
        std::fill(imag.begin(), imag.end(), 0.f);
        fft.forward(real.data(), imag.data());
        for (size_t k = 0; k <= n / 2; ++k) {
            const double scale = (k == 0 || k == n / 2 ? 1. : 2.) / (rate * energy);
            psd[k] += weight * scale * (double(real[k]) * real[k] + double(imag[k]) * imag[k]);
        }
        return true;
    }

  private:
    size_t n;
    FFT fft;
    std::vector<float> real, imag;
};

inline std::vector<float> hann(size_t n) {
    std::vector<float> w(n);
    for (size_t i = 0; i < n; ++i) w[i] = float(0.5 - 0.5 * std::cos(2 * std::numbers::pi * i / n));
    return w;
}
inline double energy(const std::vector<float> &w) {
    return std::accumulate(w.begin(), w.end(), 0.0, [](double a, float b) { return a + double(b) * b; });
}

// Welch average of Hann periodograms with 50% overlap over x[0, count). Empty if count < n.
template <typename T>
std::vector<double> welch(const T *x, size_t count, size_t n, double rate) {
    if (count < n || n < 2) return {};
    Periodogram p(n);
    const auto taper = hann(n);
    const double e = energy(taper);
    std::vector<double> psd(n / 2 + 1, 0.0);
    size_t segments = 0;
    for (size_t start = 0; start + n <= count; start += n / 2) {
        segments += p.accumulate(x + start, taper, e, rate, 1.0, psd);
    }
    if (!segments) return {};
    for (auto &v : psd) v /= double(segments);
    return psd;
}
} // namespace EEG
