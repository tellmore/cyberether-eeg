#pragma once
// Platform-neutral signal processing for the EEG display. No CyberEther or OS dependencies,
// so it builds unchanged with Apple Clang and MSVC and is unit-tested on its own.
#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <string>
#include <vector>

namespace EEG {

// One second-order section in transposed direct form II, normalized so a0 = 1.
struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    double dcGain() const { return (b0 + b1 + b2) / (1 + a1 + a2); }
};

// Bilinear-transformed Butterworth sections (even orders only) and an RBJ notch.
inline std::vector<Biquad> butterworth(int order, double cutoffHz, double rate, bool highpass) {
    std::vector<Biquad> sections;
    const double k = 2 * rate, wa = k * std::tan(std::numbers::pi * cutoffHz / rate);
    for (int i = 0; i < order / 2; ++i) {
        // Analog prototype pole pair on the unit circle; c1 = -2 Re(p) wa, c0 = wa^2.
        const double theta = std::numbers::pi * (2 * i + 1 + order) / (2. * order);
        const double c1 = -2 * std::cos(theta) * wa, c0 = wa * wa;
        const double d0 = k * k + c1 * k + c0, d1 = 2 * (c0 - k * k), d2 = k * k - c1 * k + c0;
        Biquad s;
        if (highpass) {
            s.b0 = k * k / d0, s.b1 = -2 * k * k / d0, s.b2 = k * k / d0;
        } else {
            s.b0 = c0 / d0, s.b1 = 2 * c0 / d0, s.b2 = c0 / d0;
        }
        s.a1 = d1 / d0, s.a2 = d2 / d0;
        sections.push_back(s);
    }
    return sections;
}
// Same design as scipy.signal.iirnotch: -3 dB bandwidth of centerHz / q.
inline Biquad notch(double centerHz, double rate, double q = 30) {
    const double w0 = 2 * std::numbers::pi * centerHz / rate;
    const double gain = 1 / (1 + std::tan(w0 / q / 2)), c = std::cos(w0);
    return {gain, -2 * gain * c, gain, -2 * gain * c, 2 * gain - 1};
}

struct FilterSpec {
    double highpassHz = 0, lowpassHz = 0, notchHz = 0;
    bool operator==(const FilterSpec &) const = default;
    bool active() const { return highpassHz > 0 || lowpassHz > 0 || notchHz > 0; }
};

// Cutoffs are dropped when they are not realizable at this sampling rate.
inline std::vector<Biquad> design(const FilterSpec &spec, double rate) {
    std::vector<Biquad> sections;
    const double nyquist = rate / 2;
    if (spec.highpassHz > 0 && spec.highpassHz < 0.9 * nyquist) {
        auto hp = butterworth(2, spec.highpassHz, rate, true);
        sections.insert(sections.end(), hp.begin(), hp.end());
    }
    if (spec.lowpassHz > 0 && spec.lowpassHz < 0.9 * nyquist) {
        auto lp = butterworth(4, spec.lowpassHz, rate, false);
        sections.insert(sections.end(), lp.begin(), lp.end());
    }
    if (spec.notchHz > 0 && spec.notchHz < 0.95 * nyquist) {
        sections.push_back(notch(spec.notchHz, rate));
    }
    return sections;
}
// The filter that design() actually applies, for labelling.
inline FilterSpec effective(const FilterSpec &spec, double rate) {
    const double nyquist = rate / 2;
    return {spec.highpassHz > 0 && spec.highpassHz < 0.9 * nyquist ? spec.highpassHz : 0,
            spec.lowpassHz > 0 && spec.lowpassHz < 0.9 * nyquist ? spec.lowpassHz : 0,
            spec.notchHz > 0 && spec.notchHz < 0.95 * nyquist ? spec.notchHz : 0};
}

// Samples needed on each side of the window for the edge transient to decay.
inline size_t settlingSamples(const FilterSpec &spec, double rate) {
    double seconds = spec.active() ? 1.0 : 0.0;
    if (spec.highpassHz > 0) {
        seconds = std::max(seconds, 3 / spec.highpassHz);
    }
    return size_t(std::ceil(std::min(seconds, 10.0) * rate));
}

// Runs the cascade in place, starting each section in its steady state for x[0], like
// scipy's sosfilt_zi. This removes the step transient caused by a large DC offset.
inline void cascade(const std::vector<Biquad> &sections, std::vector<double> &x) {
    if (x.empty()) {
        return;
    }
    double u = x.front();
    for (const auto &s : sections) {
        const double y = s.dcGain() * u;
        double z2 = s.b2 * u - s.a2 * y, z1 = s.b1 * u - s.a1 * y + z2;
        for (auto &v : x) {
            const double in = v, out = s.b0 * in + z1;
            z1 = s.b1 * in - s.a1 * out + z2;
            z2 = s.b2 * in - s.a2 * out;
            v = out;
        }
        u = y;
    }
}

// Zero-phase forward-backward filtering. Real neighbouring data should already be included
// in x; `reflect` adds an odd reflection at each end where no real data exists.
inline void filtfilt(const std::vector<Biquad> &sections, std::vector<double> &x, size_t reflectLeft,
                     size_t reflectRight) {
    if (sections.empty() || x.size() < 2) {
        return;
    }
    reflectLeft = std::min(reflectLeft, x.size() - 1);
    reflectRight = std::min(reflectRight, x.size() - 1);
    std::vector<double> y;
    y.reserve(x.size() + reflectLeft + reflectRight);
    for (size_t i = reflectLeft; i > 0; --i) {
        y.push_back(2 * x.front() - x[i]);
    }
    y.insert(y.end(), x.begin(), x.end());
    for (size_t i = 1; i <= reflectRight; ++i) {
        y.push_back(2 * x.back() - x[x.size() - 1 - i]);
    }
    cascade(sections, y);
    std::reverse(y.begin(), y.end());
    cascade(sections, y);
    std::reverse(y.begin(), y.end());
    std::copy(y.begin() + reflectLeft, y.begin() + reflectLeft + x.size(), x.begin());
}

// Magnitude response of a cascade, for tests.
inline double magnitude(const std::vector<Biquad> &sections, double hz, double rate) {
    const auto z = std::polar(1.0, -2 * std::numbers::pi * hz / rate);
    std::complex<double> h = 1;
    for (const auto &s : sections) {
        h *= (s.b0 + s.b1 * z + s.b2 * z * z) / (1. + s.a1 * z + s.a2 * z * z);
    }
    return std::abs(h);
}
} // namespace EEG
