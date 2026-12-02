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

// Discrete prolate spheroidal (Slepian) tapers of length n, time-half-bandwidth product nw,
// unit energy, as in scipy.signal.windows.dpss up to sign. They are the eigenvectors of the
// classic tridiagonal matrix (Percival & Walden 1993) with the k largest eigenvalues, found by
// Sturm-sequence bisection and inverse iteration with a partially pivoted tridiagonal solve.
inline std::vector<std::vector<float>> dpss(size_t n, double nw, size_t k) {
    std::vector<double> d(n), e(n > 0 ? n - 1 : 0);
    const double w = nw / double(n), c = std::cos(2 * std::numbers::pi * w);
    for (size_t i = 0; i < n; ++i) {
        const double a = (double(n) - 1) / 2 - double(i);
        d[i] = a * a * c;
    }
    for (size_t i = 0; i + 1 < n; ++i) e[i] = double(i + 1) * double(n - 1 - i) / 2;
    // Number of eigenvalues below x.
    auto below = [&](double x) {
        size_t count = 0;
        double q = d[0] - x;
        count += q < 0;
        for (size_t i = 1; i < n; ++i) {
            q = d[i] - x - e[i - 1] * e[i - 1] / (q != 0 ? q : 1e-300);
            count += q < 0;
        }
        return count;
    };
    double lo = INFINITY, hi = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        const double r = (i ? std::abs(e[i - 1]) : 0) + (i + 1 < n ? std::abs(e[i]) : 0);
        lo = std::min(lo, d[i] - r);
        hi = std::max(hi, d[i] + r);
    }
    std::vector<std::vector<float>> tapers;
    for (size_t j = 0; j < k && j < n; ++j) {
        // The (n-1-j)-th smallest eigenvalue: exactly n-1-j eigenvalues lie below it.
        double a = lo, b = hi;
        for (int it = 0; it < 200 && b - a > 1e-12 * std::max(1.0, std::abs(b)); ++it) {
            const double mid = (a + b) / 2;
            (below(mid) > n - 1 - j ? b : a) = mid;
        }
        const double lambda = (a + b) / 2 + 1e-10 * std::max(1.0, std::abs(b));
        // Inverse iteration: solve (T - lambda I) y = x with partial pivoting (fill-in u2).
        std::vector<double> x(n, 1.0 / std::sqrt(double(n)));
        for (size_t i = 0; i < n; ++i) x[i] += 1e-3 * std::sin(0.7 * double(i) * double(j + 1)); // avoid symmetry traps
        for (int iteration = 0; iteration < 3; ++iteration) {
            std::vector<double> diag(n), up(n, 0), up2(n, 0), low(n, 0), rhs = x;
            for (size_t i = 0; i < n; ++i) diag[i] = d[i] - lambda;
            for (size_t i = 0; i + 1 < n; ++i) up[i] = low[i] = e[i];
            for (size_t i = 0; i + 1 < n; ++i) {
                if (std::abs(low[i]) > std::abs(diag[i])) { // swap rows i and i+1
                    std::swap(diag[i], low[i]);
                    std::swap(up[i], diag[i + 1]);
                    up2[i] = up[i + 1];
                    up[i + 1] = 0;
                    std::swap(rhs[i], rhs[i + 1]);
                }
                const double m = low[i] / (diag[i] != 0 ? diag[i] : 1e-300);
                diag[i + 1] -= m * up[i];
                up[i + 1] -= m * up2[i];
                rhs[i + 1] -= m * rhs[i];
            }
            std::vector<double> y(n);
            for (size_t i = n; i-- > 0;) {
                double v = rhs[i];
                if (i + 1 < n) v -= up[i] * y[i + 1];
                if (i + 2 < n) v -= up2[i] * y[i + 2];
                y[i] = v / (diag[i] != 0 ? diag[i] : 1e-300);
            }
            double norm = 0;
            for (double v : y) norm += v * v;
            norm = std::sqrt(norm);
            for (size_t i = 0; i < n; ++i) x[i] = y[i] / norm;
        }
        // Sign convention: symmetric tapers have positive sum, antisymmetric a positive first lobe.
        double sum = 0, lobe = 0;
        for (size_t i = 0; i < n; ++i) {
            sum += x[i];
            lobe += i < n / 2 ? x[i] * double(n / 2 - i) : 0;
        }
        const double sign = (j % 2 == 0 ? sum : lobe) < 0 ? -1 : 1;
        std::vector<float> taper(n);
        for (size_t i = 0; i < n; ++i) taper[i] = float(sign * x[i]);
        tapers.push_back(std::move(taper));
    }
    return tapers;
}

// One spectrum per waterfall row from n samples: a single Hann taper, Welch over three
// half-length Hann segments, or the multitaper average of K = 2NW - 1 DPSS tapers (NW = 2).
class RowEstimator {
  public:
    enum class Method { Hann, Welch, Multitaper };
    static Method parse(const std::string &name) {
        return name == "hann" ? Method::Hann : name == "welch" ? Method::Welch : Method::Multitaper;
    }
    RowEstimator(Method method, size_t n) : method(method), n(n) {
        if (method == Method::Multitaper) {
            tapers = dpss(n, 2.0, 3);
        } else {
            tapers = {hann(method == Method::Welch ? n / 2 : n)};
        }
        for (const auto &t : tapers) energies.push_back(energy(t));
        periodogram = std::make_unique<Periodogram>(tapers.front().size());
    }
    // Frequency spacing of the returned bins.
    double binHz(double rate) const { return rate / double(tapers.front().size()); }
    size_t bins() const { return tapers.front().size() / 2 + 1; }
    // PSD of x[0, n) in µV²/Hz; empty if the samples are not finite.
    std::vector<double> operator()(const float *x, double rate) {
        std::vector<double> psd(bins(), 0.0);
        bool ok = true;
        if (method == Method::Welch) {
            const size_t m = n / 2;
            for (size_t start = 0; start + m <= n && ok; start += m / 2) {
                ok = periodogram->accumulate(x + start, tapers[0], energies[0], rate, 1.0 / 3, psd);
            }
        } else {
            for (size_t t = 0; t < tapers.size() && ok; ++t) {
                ok = periodogram->accumulate(x, tapers[t], energies[t], rate, 1.0 / double(tapers.size()), psd);
            }
        }
        return ok ? psd : std::vector<double>{};
    }

  private:
    Method method;
    size_t n;
    std::vector<std::vector<float>> tapers;
    std::vector<double> energies;
    std::unique_ptr<Periodogram> periodogram;
};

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
