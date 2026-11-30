#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace EEG {
// Unnormalized forward complex FFT, matching vDSP_fft_zip(FFT_FORWARD).
class FFT {
    size_t n;
#ifdef __APPLE__
    FFTSetup plan;
#endif
public:
    explicit FFT(size_t size) : n(size)
#ifdef __APPLE__
        , plan(vDSP_create_fftsetup(std::countr_zero(size), kFFTRadix2))
#endif
    {
        if (n < 2 || !std::has_single_bit(n)) throw std::runtime_error("Invalid FFT size.");
#ifdef __APPLE__
        if (!plan) throw std::runtime_error("Unable to initialize waterfall FFT.");
#endif
    }
    FFT(const FFT&) = delete;
    FFT& operator=(const FFT&) = delete;
    ~FFT() {
#ifdef __APPLE__
        vDSP_destroy_fftsetup(plan);
#endif
    }
    void forward(float* real, float* imag) const {
#ifdef __APPLE__
        DSPSplitComplex data{real, imag};
        vDSP_fft_zip(plan, &data, 1, std::countr_zero(n), FFT_FORWARD);
#else
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { std::swap(real[i], real[j]); std::swap(imag[i], imag[j]); }
        }
        for (size_t length = 2; length <= n; length <<= 1) {
            const double angle = -2 * std::numbers::pi / length;
            const double wrStep = std::cos(angle), wiStep = std::sin(angle);
            for (size_t start = 0; start < n; start += length) {
                double wr = 1, wi = 0;
                for (size_t j = 0; j < length / 2; ++j) {
                    const auto a = start + j, b = a + length / 2;
                    const double r = real[b] * wr - imag[b] * wi;
                    const double im = real[b] * wi + imag[b] * wr;
                    real[b] = float(real[a] - r); imag[b] = float(imag[a] - im);
                    real[a] += float(r); imag[a] += float(im);
                    const double next = wr * wrStep - wi * wiStep;
                    wi = wr * wiStep + wi * wrStep; wr = next;
                }
            }
        }
#endif
    }
};
} // namespace EEG
