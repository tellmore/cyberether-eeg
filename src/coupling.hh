#pragma once
// Slow-oscillation / sigma coupling after YASA 0.8.1's sw_detect(coupling=True) with its default
// coupling_params ({'freq_sp': (12, 16), 'time': 1, 'p': 0.05}):
//   - the slow-wave phase is the angle of the analytic signal (Hilbert transform) of the 0.3-1.5 Hz
//     band-passed signal the detector found the waves in;
//   - the sigma amplitude is the magnitude of the analytic signal of the 12-16 Hz band-pass (MNE's
//     FIR with 1.5 Hz transitions) of the same input;
//   - for each wave, a window of ±1 s (±round(rate) samples) around its negative peak gives
//     SigmaPeak (the sample of the largest sigma amplitude), PhaseAtSigmaPeak (the phase there) and
//     ndPAC, Özkurt's normalized direct phase-amplitude coupling, set to 0 below significance.
//     Waves whose window does not fit in the signal get none, as in YASA.
// The Hilbert transform pads to a power of two where scipy pads to its next fast length; the
// difference is limited to the last few seconds of the signal.
#include "fft.hh"
#include "slowwaves.hh"
#include <cmath>
#include <complex>
#include <vector>

namespace EEG {

struct CouplingSettings {
    double lowHz = 12, highHz = 16, transitionHz = 1.5, windowS = 1;
};

// scipy.signal.hilbert(x, N)[:n] for N the next power of two: the FFT, with negative frequencies
// zeroed and positive ones doubled, inverted. Returns the phase (angle) or the amplitude (magnitude).
inline std::vector<float> analytic(const std::vector<double> &x, bool phase) {
    const size_t n = x.size();
    std::vector<float> out(n);
    if (n < 2) return out;
    size_t size = 2;
    while (size < n) size <<= 1;
    FFT fft(size);
    std::vector<float> re(size, 0.0f), im(size, 0.0f);
    for (size_t i = 0; i < n; ++i) re[i] = float(x[i]);
    fft.forward(re.data(), im.data());
    for (size_t k = 1; k < size / 2; ++k) {
        re[k] *= 2;
        im[k] *= 2;
    }
    for (size_t k = size / 2 + 1; k < size; ++k) re[k] = im[k] = 0;
    // Inverse as conj(FFT(conj(X))) / size.
    for (auto &v : im) v = -v;
    fft.forward(re.data(), im.data());
    for (size_t i = 0; i < n; ++i) {
        const double r = double(re[i]) / double(size), j = -double(im[i]) / double(size);
        out[i] = float(phase ? std::atan2(j, r) : std::hypot(r, j));
    }
    return out;
}

// Normalized direct PAC (YASA's _norm_direct_pac, after tensorpac), thresholded at p = 0.05.
inline double normDirectPAC(const float *phase, const float *amp, size_t n) {
    if (n < 2) return 0;
    double mean = 0;
    for (size_t i = 0; i < n; ++i) mean += amp[i];
    mean /= double(n);
    double ss = 0;
    for (size_t i = 0; i < n; ++i) ss += (amp[i] - mean) * (amp[i] - mean);
    const double sd = std::sqrt(ss / double(n - 1));
    if (!(sd > 0)) return 0;
    std::complex<double> sum = 0;
    for (size_t i = 0; i < n; ++i) sum += (amp[i] - mean) / sd * std::polar(1.0, double(phase[i]));
    const double pac = std::abs(sum);
    constexpr double erfinv95 = 1.3859038243496775; // scipy.special.erfinv(1 - 0.05)
    return pac * pac <= 2 * double(n) * erfinv95 * erfinv95 ? 0.0 : pac / double(n);
}

// Fills the coupling fields of waves found in signal (the detector's input) whose band-passed copy
// detectSlowWaves returned as filtered.
inline void coupleSlowWaves(const std::vector<float> &signal, const std::vector<double> &filtered, double rate,
                            std::vector<SlowWave> &waves, const CouplingSettings &s = {}) {
    const size_t n = signal.size();
    if (waves.empty() || filtered.size() != n || rate < 2 * (s.highHz + s.transitionHz)) return;
    const auto phase = analytic(filtered, true);
    const auto sigma = analytic(firZeroPhase(std::vector<double>(signal.begin(), signal.end()),
                                             mneBandpass(s.lowHz, s.highHz, s.transitionHz, s.transitionHz, rate)),
                                false);
    const size_t half = size_t(std::lround(s.windowS * rate)), width = 2 * half + 1;
    for (auto &w : waves) {
        w.coupling = false;
        if (w.negPeak < half || w.negPeak + half >= n) continue;
        const size_t a = w.negPeak - half;
        size_t best = a;
        for (size_t i = a; i < a + width; ++i) {
            if (sigma[i] > sigma[best]) best = i;
        }
        w.coupling = true;
        w.sigmaPeak = best;
        w.phase = phase[best];
        w.ndPAC = normDirectPAC(&phase[a], &sigma[a], width);
    }
}

} // namespace EEG
