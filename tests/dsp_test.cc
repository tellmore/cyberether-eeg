// Platform-neutral unit tests for src/dsp.hh and the BrainVision reader. Build with any C++20 compiler; no CyberEther needed.
//   dsp_test            run built-in checks
//   dsp_test dump DIR   also write reference vectors for tests/dsp_reference.py (SciPy comparison)
#include "../src/brainvision.hh"
#include "../src/dsp.hh"
#include "../src/events.hh"
#include "../src/montage.hh"
#include "../src/spectral.hh"
#include "../src/spindles.hh"
#include "../src/review.hh"
#include "../src/summary.hh"
#include "../src/averages.hh"
#include "../src/epochs.hh"
#include "../src/tfr.hh"
#include "../src/coupling.hh"
#include <chrono>
#include <random>
#include <thread>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string &what) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what << '\n';
    failures += !ok;
}
bool near(double a, double b, double tol) { return std::abs(a - b) <= tol; }
// Writes a two-channel, two-frame float32 BrainVision recording with the given header and marker
// text (raw bytes, so ANSI files can be expressed) and returns its .vhdr path.
std::filesystem::path recording(const std::string &name, const std::string &channels,
                                const std::string &codepage, const std::string &markers) {
    auto dir = std::filesystem::temp_directory_path() / "eeg-reader-test";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / (name + ".vhdr"), std::ios::binary)
        << "Brain Vision Data Exchange Header File Version 1.0\r\n[Common Infos]\r\nCodepage=" << codepage
        << "\r\nDataFile=" << name << ".eeg\r\nMarkerFile=" << name << ".vmrk\r\nDataFormat=BINARY\r\n"
        << "DataOrientation=MULTIPLEXED\r\nNumberOfChannels=2\r\nSamplingInterval=1000\r\n"
        << "[Binary Infos]\r\nBinaryFormat=IEEE_FLOAT_32\r\n[Channel Infos]\r\n" << channels;
    std::ofstream(dir / (name + ".vmrk"), std::ios::binary)
        << "Brain Vision Data Exchange Marker File Version 1.0\r\n[Common Infos]\r\nCodepage=" << codepage
        << "\r\nDataFile=" << name << ".eeg\r\n[Marker Infos]\r\n" << markers;
    const float samples[] = {1, 2, 3, 4};
    std::ofstream(dir / (name + ".eeg"), std::ios::binary).write(reinterpret_cast<const char *>(samples), sizeof samples);
    return dir / (name + ".vhdr");
}
// Synthetic sleep EEG in µV at `rate`: white noise (SD 8), a 1 Hz delta wave (30 µV), optional mains-like
// 120 Hz (50 µV), and 1.2 s 13 Hz spindles (30 µV, flat top with 0.3 s cosine tapers) starting at `onsets`
// seconds. YASA 0.8.1 finds all of them in a NumPy version of this signal.
std::vector<float> spindleSignal(double rate, double seconds, const std::vector<double> &onsets, bool hum = false) {
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0, 8);
    std::vector<float> x(size_t(seconds * rate));
    for (size_t i = 0; i < x.size(); ++i) {
        const double t = i / rate;
        double v = noise(rng) + 30 * std::sin(2 * std::numbers::pi * 1.0 * t);
        if (hum) v += 50 * std::sin(2 * std::numbers::pi * 120 * t);
        for (double onset : onsets) {
            if (t >= onset && t < onset + 1.2) {
                const double u = (t - onset) / 1.2, edge = std::min(u, 1 - u);
                const double envelope = edge < .25 ? .5 - .5 * std::cos(4 * std::numbers::pi * edge) : 1;
                v += 30 * envelope * std::sin(2 * std::numbers::pi * 13 * t);
            }
        }
        x[i] = float(v);
    }
    return x;
}

// White noise (SD 8 uV) only: no 1 Hz background, which would sit in the slow-wave band.
std::vector<float> noiseSignal(double rate, double seconds, unsigned seed = 5) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0, 8);
    std::vector<float> x(size_t(seconds * rate));
    for (auto &v : x) v = float(noise(rng));
    return x;
}
// Adds one 0.8 Hz cycle, trough first, at t0 seconds (trough at t0 + 0.3125 s).
void plantSlowWave(std::vector<float> &x, double rate, double t0, double amplitude) {
    for (size_t i = size_t(t0 * rate); i < x.size() && i < size_t((t0 + 1.25) * rate); ++i) {
        x[i] -= float(amplitude * std::sin(2 * std::numbers::pi * 0.8 * (double(i) / rate - t0)));
    }
}
// Planted onsets (s) found within 0.3 s by some candidate, and candidates matching none.
std::pair<int, int> spindleHits(const std::vector<double> &planted, const std::vector<double> &found) {
    int hits = 0, extra = 0;
    for (double p : planted) hits += std::any_of(found.begin(), found.end(), [&](double f) { return std::abs(f - p) < 0.3; });
    for (double f : found) extra += std::none_of(planted.begin(), planted.end(), [&](double p) { return std::abs(f - p) < 0.3; });
    return {hits, extra};
}
void write(const std::string &path, const std::vector<double> &v) {
    std::ofstream f(path);
    f.precision(17);
    for (double x : v) f << x << '\n';
}
} // namespace

int main(int argc, char **argv) {
    using namespace EEG;
    const double rate = 160;
    std::cout << "Filter design\n";
    auto hp = butterworth(2, 0.3, rate, true), lp = butterworth(4, 35, rate, false);
    check(near(magnitude(hp, 0.3, rate), std::sqrt(.5), 1e-6), "HP -3 dB at 0.3 Hz");
    check(near(magnitude(lp, 35, rate), std::sqrt(.5), 1e-6), "LP -3 dB at 35 Hz");
    check(near(magnitude(hp, 10, rate), 1, 1e-3), "HP passband at 10 Hz");
    check(near(magnitude(lp, 10, rate), 1, 1e-3), "LP passband at 10 Hz");
    check(magnitude(lp, 70, rate) < 0.02, "LP stopband at 70 Hz");
    check(magnitude(hp, 0.01, rate) < 0.002, "HP rejects 0.01 Hz drift");
    auto n = std::vector{notch(60, rate)};
    check(magnitude(n, 60, rate) < 1e-9, "notch nulls 60 Hz");
    check(magnitude(n, 50, rate) > 0.95 && magnitude(n, 70, rate) > 0.95, "notch narrow (50/70 Hz pass)");
    check(design({0.3, 100, 0}, rate).size() == 1, "unrealizable 100 Hz LP at 160 Hz is skipped");
    check(effective({0.3, 100, 60}, rate) == FilterSpec{0.3, 0, 60}, "effective() reports applied cutoffs");

    std::cout << "Zero-phase filtering\n";
    // 10 Hz tone on a large DC offset (as in some amplifier recordings, about -28 mV): the HP+LP output is the tone,
    // with no phase shift and no step transient from the offset.
    const size_t count = 1600;
    std::vector<double> x(count), tone(count);
    for (size_t i = 0; i < count; ++i) {
        double t = i / rate;
        tone[i] = 50 * std::sin(2 * std::numbers::pi * 10 * t);
        x[i] = tone[i] - 28000;
    }
    auto filtered = x;
    auto sections = design({0.3, 35, 0}, rate);
    filtfilt(sections, filtered, 2 * size_t(rate), 2 * size_t(rate));
    double worst = 0;
    // Without real neighbouring data, an artificial reflected edge needs ~3/highpass s to settle
    // (SciPy's sosfiltfilt behaves identically); the viewer avoids this by reading real padding.
    for (size_t i = 320; i < count - 640; ++i) worst = std::max(worst, std::abs(filtered[i] - tone[i]));
    check(worst < 0.1, "tone recovered within 0.1 uV in the settled interior (max " + std::to_string(worst) + ")");
    double edge = 0;
    for (size_t i = 0; i < 160; ++i) edge = std::max(edge, std::abs(filtered[i] - tone[i]));
    check(edge < 50, "no large edge transient from -28 mV offset (max " + std::to_string(edge) + ")");
    // Padding with real data must reproduce the long-signal result inside the window.
    std::vector<double> longer(6000);
    for (size_t i = 0; i < longer.size(); ++i) {
        double t = i / rate;
        longer[i] = 30 * std::sin(2 * std::numbers::pi * 1.5 * t) + 20 * std::sin(2 * std::numbers::pi * 12 * t) - 500;
    }
    auto reference = longer;
    filtfilt(sections, reference, 0, 0);
    const size_t pad = settlingSamples({0.3, 35, 0}, rate), first = 3000, width = 800;
    std::vector<double> window(longer.begin() + first - pad, longer.begin() + first + width + pad);
    filtfilt(sections, window, 0, 0);
    double diff = 0;
    for (size_t i = 0; i < width; ++i) diff = std::max(diff, std::abs(window[pad + i] - reference[first + i]));
    check(diff < 0.05, "padded window matches whole-signal filtering (max " + std::to_string(diff) + ")");

    std::cout << "Spectra (" <<
#ifdef EEG_ACCELERATE_FFT
        "Accelerate FFT"
#else
        "portable FFT"
#endif
        << ")\n";
    std::vector<double> sine(1600);
    for (size_t i = 0; i < sine.size(); ++i) sine[i] = 100 * std::sin(2 * std::numbers::pi * 10 * i / rate);
    auto psd = welch(sine.data(), sine.size(), 512, rate);
    const double binHz = rate / 512;
    double total = 0;
    for (double v : psd) total += v * binHz;
    size_t peak = std::max_element(psd.begin(), psd.end()) - psd.begin();
    check(near(peak * binHz, 10, binHz), "Welch peak at 10 Hz");
    check(near(total, 5000, 50), "Welch power integrates to the sine variance (" + std::to_string(total) + " uV^2)");
    check(welch(sine.data(), 100, 512, rate).empty(), "Welch needs one full segment");
    auto tapers = dpss(256, 2.0, 3);
    double e0 = 0, cross = 0;
    for (size_t i = 0; i < 256; ++i) { e0 += double(tapers[0][i]) * tapers[0][i]; cross += double(tapers[0][i]) * tapers[1][i]; }
    check(tapers.size() == 3 && near(e0, 1, 1e-5) && std::abs(cross) < 1e-5, "DPSS tapers are orthonormal");
    check(tapers[0][128] > tapers[0][10] && near(tapers[0][100], tapers[0][155], 1e-5), "first DPSS taper is symmetric and peaked");
    std::vector<float> sinef(sine.begin(), sine.end());
    for (auto method : {RowEstimator::Method::Hann, RowEstimator::Method::Welch, RowEstimator::Method::Multitaper}) {
        RowEstimator estimate(method, 256);
        auto row = estimate(sinef.data(), rate);
        double power = 0;
        for (double v : row) power += v * estimate.binHz(rate);
        size_t top = std::max_element(row.begin(), row.end()) - row.begin();
        check(near(top * estimate.binHz(rate), 10, estimate.binHz(rate)) && near(power, 5000, 400),
              std::string("row estimator ") + (method == RowEstimator::Method::Hann ? "Hann" : method == RowEstimator::Method::Welch ? "Welch" : "multitaper") +
                  ": 10 Hz peak, power " + std::to_string(power));
    }

    std::cout << "Events\n";
    {
        std::vector<std::string> types{"New Segment", "Comment", "Comment", "Comment", "Comment", "Response"};
        std::vector<std::string> descs{"", "T0", "T2", "T0", "T1", "R  1"};
        std::vector<std::string> labels{"New Segment", "Comment T0", "Comment T2", "Comment T0", "Comment T1", "Response R  1"};
        auto colors = markerColors(types, descs);
        auto same = [](Color a, Color b) { return a.r == b.r && a.g == b.g && a.b == b.b; };
        check(same(colors[1], eventPalette()[0]), "first event kind is amber");
        check(same(colors[1], colors[3]) && !same(colors[1], colors[2]) && !same(colors[2], colors[4]),
              "T0/T1/T2 each get a consistent, distinct colour");
        check(!same(colors[0], colors[1]) && near(colors[0].r, colors[0].b - .08, 1e-9), "New Segment is grey");
        auto shown = markerFilter(" t1 , R  1", types, descs, labels);
        check(shown == std::vector<bool>{false, false, false, false, true, true}, "filter by description, case-insensitive");
        shown = markerFilter("Comment", types, descs, labels);
        check(shown == std::vector<bool>{false, true, true, true, true, false}, "filter by type");
        check(markerFilter("", types, descs, labels) == std::vector<bool>(6, true), "empty filter shows all");
        ClockDate date;
        check(parseMarkerDate("20090812161500000000", date) && date.year == 2009 && date.month == 8 &&
                  date.day == 12 && near(date.secondsOfDay, 16 * 3600 + 15 * 60, 1e-9),
              "BrainVision New Segment date parsed");
        check(clockText(date.secondsOfDay + 600.4) == "16:25:00" && clockText(86399 + 2) == "00:00:01", "clock text and midnight wrap");
        check(!parseMarkerDate("", date) && !parseMarkerDate("2009081216150", date) && !parseMarkerDate("20091312161500000000", date),
              "malformed dates rejected");
    }

    std::cout << "Sleep stages\n";
    {
        check(sleepStage("Comment", "Sleep stage W") == Stage::W && sleepStage("Comment", "Sleep stage N2") == Stage::N2 &&
                  sleepStage("Comment", "Sleep stage R") == Stage::R && sleepStage("Comment", "sleep stage n3") == Stage::N3,
              "EDF+/HMC stage labels");
        check(sleepStage("Comment", "Sleep stage 4") == Stage::N3 && sleepStage("Comment", "Sleep stage 1") == Stage::N1 &&
                  sleepStage("Comment", "Sleep stage ?") == Stage::Unscored && sleepStage("Comment", "Movement time") == Stage::Unscored,
              "Sleep-EDF R&K labels, stage 4 merged into N3");
        check(sleepStage("Comment", "Stage 2") == Stage::N2 && sleepStage("Comment", "Sleep_stage_R") == Stage::R &&
                  sleepStage("Comment", "REM") == Stage::R && sleepStage("Comment", " Wake ") == Stage::W &&
                  sleepStage("Sleep stage N1", "") == Stage::N1,
              "prefixes, bare names and stage in the type");
        check(sleepStage("Comment", "2") == Stage::None && sleepStage("Stimulus", "W") == Stage::None &&
                  sleepStage("Comment", "T1") == Stage::None && sleepStage("Comment", "Lights off") == Stage::None &&
                  sleepStage("New Segment", "") == Stage::None,
              "bare digits, stimuli and other comments are not stages");
        // 30-frame epochs: W W (touching, merged), N2 point marker (lasts to next), R overlapping the
        // next (clipped), a non-stage marker, and a last point marker clipped to the recording.
        std::vector<Stage> stages{Stage::W, Stage::W, Stage::N2, Stage::R, Stage::None, Stage::N3};
        std::vector<uint64_t> positions{0, 30, 60, 90, 100, 110}, lengths{30, 30, 1, 40, 0, 1};
        auto spans = stageSpans(stages, positions, lengths, 125, 30);
        check(spans.size() == 4 && spans[0].start == 0 && spans[0].length == 60 && spans[0].stage == Stage::W &&
                  spans[1].start == 60 && spans[1].length == 30 && spans[2].start == 90 && spans[2].length == 20 &&
                  spans[3].start == 110 && spans[3].length == 15 && spans[3].stage == Stage::N3,
              "stage spans merge, extend point markers and clip");
        check(stageAt(spans, 0) == Stage::W && stageAt(spans, 59) == Stage::W && stageAt(spans, 60) == Stage::N2 &&
                  stageAt(spans, 109) == Stage::R && stageAt(spans, 124) == Stage::N3 && stageAt(spans, 125) == Stage::None &&
                  stageAt(stageSpans({Stage::N2}, {50}, {30}, 125, 30), 10) == Stage::None,
              "stage lookup by frame");
    }

    std::cout << "Spindle candidates\n";
    {
        std::vector<double> planted;
        for (int k = 0; k < 30; ++k) planted.push_back(10.3 + 20 * k);
        const double rate = 100;
        const auto x = spindleSignal(rate, 610, planted);
        const auto found = detectSpindles(x, rate);
        std::vector<double> onsets;
        bool frequencies = !found.empty(), durations = !found.empty();
        for (const auto &sp : found) {
            onsets.push_back(sp.first / rate);
            frequencies = frequencies && sp.frequencyHz > 12 && sp.frequencyHz < 14;
            const double d = (sp.last - sp.first) / rate;
            durations = durations && d > 0.5 && d < 2;
        }
        auto [hits, extra] = spindleHits(planted, onsets);
        check(hits == 30 && extra == 0, "planted 13 Hz spindles found (" + std::to_string(hits) + "/30, " +
                                            std::to_string(extra) + " extra)");
        check(frequencies && durations, "candidates are 12-14 Hz and 0.5-2 s long");
        std::vector<uint8_t> mask(x.size(), 0);
        std::fill(mask.begin() + mask.size() / 2, mask.end(), 1);
        const auto masked = detectSpindles(x, rate, mask);
        check(!masked.empty() && std::all_of(masked.begin(), masked.end(), [&](const Spindle &sp) {
                  return sp.first >= mask.size() / 2;
              }), "no candidates outside the stage mask");
        check(detectSpindles(std::vector<float>(x.size(), 0.f), rate).empty(), "flat signal is skipped");
        check(spindleDecimation(500) == 5 && spindleDecimation(256) == 2 && spindleDecimation(100) == 1 &&
                  spindleDecimation(50) == 1, "downsampling keeps at least 100 Hz");
    }
    std::cout << "Spindle stepping\n";
    {
        auto cand = [](size_t row, uint64_t first, uint64_t length) {
            SpindleCandidate c;
            c.display = row;
            c.first = first;
            c.length = length;
            return c;
        };
        // Rows 0 and 1: 100-200 and 150-260 overlap; 260-300 only touches; 1000-1100 and 5000-5100 stand alone.
        const auto groups = groupSpindles({cand(1, 1000, 100), cand(0, 100, 100), cand(1, 150, 110),
                                           cand(0, 260, 40), cand(0, 5000, 100)});
        check(groups.size() == 4 && groups[0].first == 100 && groups[0].last == 260 && groups[1].first == 260 &&
                  groups[1].last == 300 && groups[2].first == 1000 && groups[3].last == 5100,
              "overlapping candidates on two rows form one group; touching ones do not");
        check(groupSpindles({}).empty(), "no candidates, no groups");
        const std::optional<size_t> none;
        // Window 0-1000 (centre 500): next is the 1000-1100 group, previous the 260-300 one.
        check(stepSpindleGroup(groups, none, 0, 1000, true) == std::optional<size_t>(2), "next from the window centre");
        check(stepSpindleGroup(groups, none, 0, 1000, false) == std::optional<size_t>(1),
              "previous from the window centre");
        // From a current group in view, step by index even when the window is clamped at the start.
        check(stepSpindleGroup(groups, std::optional<size_t>(0), 0, 1000, true) == std::optional<size_t>(1),
              "next from the current group");
        check(stepSpindleGroup(groups, std::optional<size_t>(2), 550, 1000, false) == std::optional<size_t>(1),
              "previous from the current group");
        // A current group out of view is ignored: from window 4000-5000 (centre 4500) next is group 3.
        check(stepSpindleGroup(groups, std::optional<size_t>(0), 4000, 1000, true) == std::optional<size_t>(3),
              "a current group out of view falls back to the window centre");
        check(!stepSpindleGroup(groups, std::optional<size_t>(3), 4550, 1000, true) &&
                  !stepSpindleGroup(groups, std::optional<size_t>(0), 0, 1000, false) &&
                  !stepSpindleGroup(groups, none, 6000, 1000, true) && !stepSpindleGroup({}, none, 0, 1000, true),
              "no step past either end or without groups");
    }
    std::cout << "Spindle density\n";
    {
        check(spindleBinFrames(60 * 250, 250) == 2500 && spindleBinFrames(1800 * 200, 200) == 2000 &&
                  spindleBinFrames(uint64_t(7.1 * 3600 * 256), 256) == 120 * 256 && spindleBinFrames(100, 250) == 2500,
              "bins of 10 s for a minute, 10 s for 30 min, 2 min for a 7 h night");
        // 100 Hz, 10 s bins over 35 s: bins 0-2 whole, bin 3 has 5 s.
        const std::vector<SpindleGroup> groups{{100, 200}, {950, 1100}, {1900, 2000}, {3400, 3500}};
        auto bins = spindleDensity(groups, {}, 3500, 1000);
        check(bins.size() == 4 && bins[0].count == 1 && bins[1].count == 2 && bins[2].count == 0 && bins[3].count == 1,
              "each group counted once, in the bin holding its centre (950-1100 centres at 1025)");
        check(bins[0].searched == 1000 && bins[3].searched == 500 && near(bins[3].perMinute(100), 12, 1e-9),
              "unstaged bins are searched whole; the last partial bin's rate uses its 5 s");
        // Stages: W 0-500, N2 500-1500, R 1500-2500, N3 2500-3500.
        const std::vector<StageSpan> stages{{0, 500, Stage::W}, {500, 1000, Stage::N2}, {1500, 1000, Stage::R},
                                            {2500, 1000, Stage::N3}};
        bins = spindleDensity(groups, stages, 3500, 1000);
        check(bins[0].searched == 500 && bins[1].searched == 500 && bins[2].searched == 500 && bins[3].searched == 500,
              "staged bins count only N1-N3 frames");
        check(near(bins[0].perMinute(100), 12, 1e-9) && near(bins[1].perMinute(100), 24, 1e-9),
              "a half-N2 bin's rate is over its N2 half");
        const std::vector<StageSpan> wake{{0, 3500, Stage::W}};
        bins = spindleDensity({}, wake, 3500, 1000);
        check(bins[2].searched == 0 && bins[2].perMinute(100) == 0, "a W-only bin is unsearched");
        check(spindleDensity(groups, {}, 0, 1000).empty(), "no frames, no bins");
    }
    std::cout << "Slow waves\n";
    {
        const double rate = 100;
        const auto h = mneBandpass(0.3, 1.5, 0.2, 0.2, rate);
        auto gain = [&](double hz) {
            double re = 0, im = 0;
            for (size_t k = 0; k < h.size(); ++k) {
                re += h[k] * std::cos(2 * std::numbers::pi * hz * double(k) / rate);
                im -= h[k] * std::sin(2 * std::numbers::pi * hz * double(k) / rate);
            }
            return std::hypot(re, im);
        };
        check(h.size() == 1651 && near(gain(0.8), 1, 0.01) && near(gain(0.2), 0.5, 0.02) && near(gain(1.6), 0.5, 0.02) &&
                  gain(0.05) < 0.01 && gain(3) < 0.01,
              "MNE's 0.3-1.5 Hz FIR: 16.5 s, -6 dB at 0.2 and 1.6 Hz");
        std::vector<double> mix(size_t(120 * rate));
        for (size_t i = 0; i < mix.size(); ++i) {
            const double t = double(i) / rate;
            mix[i] = std::sin(2 * std::numbers::pi * 0.8 * t) + std::sin(2 * std::numbers::pi * 5 * t);
        }
        const auto y = firZeroPhase(mix, h);
        double worst = 0;
        for (size_t i = size_t(30 * rate); i < size_t(90 * rate); ++i) {
            worst = std::max(worst, std::abs(y[i] - std::sin(2 * std::numbers::pi * 0.8 * double(i) / rate)));
        }
        check(worst < 0.02, "zero-phase filtering keeps 0.8 Hz in place and removes 5 Hz");

        std::vector<double> planted;
        for (int k = 0; k < 12; ++k) planted.push_back(15.3 + 47.1 * k);
        auto x = noiseSignal(rate, 600);
        for (double t : planted) plantSlowWave(x, rate, t, 75);
        const auto waves = detectSlowWaves(x, rate);
        int hits = 0;
        bool shaped = true;
        for (const auto &w : waves) {
            const double trough = double(w.negPeak) / rate;
            hits += std::any_of(planted.begin(), planted.end(), [&](double t) { return std::abs(trough - (t + 0.3125)) < 0.15; });
            shaped = shaped && w.start < w.negPeak && w.negPeak < w.mid && w.mid < w.posPeak && w.posPeak < w.end &&
                     w.negUV <= -40 && w.ptpUV > 75 && w.frequencyHz > 0.4 && w.frequencyHz < 2.5;
        }
        check(hits == 12 && waves.size() == 12 && shaped,
              "finds each planted slow wave at its trough (" + std::to_string(hits) + "/12, " +
                  std::to_string(waves.size()) + " found)");
        auto small = noiseSignal(rate, 600);
        for (double t : planted) plantSlowWave(small, rate, t, 20);
        check(detectSlowWaves(small, rate).empty(), "waves under 75 uV peak to peak are ignored");
        std::vector<uint8_t> mask(x.size(), 0);
        std::fill(mask.begin(), mask.begin() + mask.size() / 2, 1);
        const auto half = detectSlowWaves(x, rate, mask);
        // Troughs before 300 s: the planted waves at 15.3 ... 297.9 s, seven of them.
        check(half.size() == 7 && std::all_of(half.begin(), half.end(), [&](const auto &w) { return w.negPeak < mask.size() / 2; }),
              "only waves with masked peaks count");
        check(detectSlowWaves(std::vector<float>(size_t(600 * rate), 0.0f), rate).empty(), "a flat signal is skipped");
    }
    std::cout << "Slow-wave / sigma coupling\n";
    {
        const double rate = 128;
        // The analytic signal of a cosine has its phase and unit amplitude, away from the ends.
        std::vector<double> cosine(size_t(60 * rate));
        for (size_t i = 0; i < cosine.size(); ++i) cosine[i] = std::cos(2 * std::numbers::pi * 0.8 * double(i) / rate);
        const auto phase = analytic(cosine, true), amplitude = analytic(cosine, false);
        double worstPhase = 0, worstAmplitude = 0;
        for (size_t i = size_t(10 * rate); i < size_t(50 * rate); ++i) {
            const double expected = 2 * std::numbers::pi * 0.8 * double(i) / rate;
            worstPhase = std::max(worstPhase, std::abs(std::remainder(double(phase[i]) - expected, 2 * std::numbers::pi)));
            worstAmplitude = std::max(worstAmplitude, std::abs(double(amplitude[i]) - 1));
        }
        check(worstPhase < 0.01 && worstAmplitude < 0.01, "the Hilbert transform gives a cosine's phase and amplitude");
        // ndPAC against numpy (YASA's _norm_direct_pac) on a modulated amplitude: 0.7024927297674596.
        std::vector<float> pha(257), amp(257);
        for (size_t i = 0; i < pha.size(); ++i) {
            const double t = double(i);
            pha[i] = float(std::atan2(std::sin(2 * std::numbers::pi * t / 128 - 0.3), std::cos(2 * std::numbers::pi * t / 128 - 0.3)));
            amp[i] = float(1.5 + std::cos(double(pha[i]) - 0.4) + 0.1 * std::sin(t * 0.7));
        }
        check(std::abs(normDirectPAC(pha.data(), amp.data(), pha.size()) - 0.7024927297674596) < 1e-6,
              "normalized direct PAC matches YASA's");
        std::vector<float> flat(257, 1.0f);
        check(normDirectPAC(pha.data(), flat.data(), flat.size()) == 0, "a constant amplitude has no coupling");
        // Slow waves with a 13 Hz burst at the up-state peak (trough + 0.625 s), at the trough, and none;
        // the first wave's trough is 0.6 s into the signal, too close to the start for a ±1 s window.
        auto x = noiseSignal(rate, 120, 9);
        auto burst = [&](double centre) {
            for (size_t i = size_t((centre - 0.4) * rate); i < size_t((centre + 0.4) * rate); ++i) {
                const double t = double(i) / rate - centre;
                x[i] += float(40 * std::exp(-t * t / (2 * 0.12 * 0.12)) * std::sin(2 * std::numbers::pi * 13 * t));
            }
        };
        const std::vector<double> starts{0.3, 20.3, 40.3, 60.3};
        for (double t : starts) plantSlowWave(x, rate, t, 100);
        burst(20.3 + 0.3125 + 0.625);
        burst(40.3 + 0.3125);
        std::vector<double> filtered;
        auto waves = detectSlowWaves(x, rate, {}, {}, &filtered);
        coupleSlowWaves(x, filtered, rate, waves);
        auto near = [&](double trough) -> const SlowWave * {
            for (const auto &w : waves) if (std::abs(double(w.negPeak) / rate - trough) < 0.15) return &w;
            return nullptr;
        };
        const auto *edge = near(0.6125), *up = near(20.6125), *down = near(40.6125), *none = near(60.6125);
        check(edge && up && down && none, "the four planted waves are found");
        if (edge && up && down && none) {
            check(!edge->coupling, "a wave within 1 s of the start has no coupling window");
            check(up->coupling && std::abs(up->phase) < 0.35 && up->ndPAC > 0 &&
                      std::abs(double(up->sigmaPeak) / rate - 21.2375) < 0.05,
                  "sigma at the up-state peak: phase near 0, significant (" + std::to_string(up->phase) + ")");
            check(down->coupling && std::abs(std::abs(down->phase) - std::numbers::pi) < 0.35 && down->ndPAC > 0,
                  "sigma at the trough: phase near ±π (" + std::to_string(down->phase) + ")");
            check(none->coupling && none->ndPAC < up->ndPAC, "without a burst the coupling is weaker");
        }
    }
    std::cout << "Event review\n";
    try {
        check(csvSplit(csvField("a, \"b\"") + ",x,\"\"") == std::vector<std::string>{"a, \"b\"", "x", ""},
              "CSV fields with commas and quotes round-trip");
        auto dir = std::filesystem::temp_directory_path() / "eeg-review-test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        // A 10 s, 100 Hz, one-channel recording with one stimulus marker, CRLF line endings.
        std::ofstream(dir / "night.vhdr", std::ios::binary)
            << "Brain Vision Data Exchange Header File Version 1.0\r\n[Common Infos]\r\nCodepage=UTF-8\r\n"
            << "DataFile=night.eeg\r\nMarkerFile=night.vmrk\r\nDataFormat=BINARY\r\n"
            << "DataOrientation=MULTIPLEXED\r\nNumberOfChannels=1\r\nSamplingInterval=10000\r\n"
            << "[Binary Infos]\r\nBinaryFormat=IEEE_FLOAT_32\r\n[Channel Infos]\r\nCh1=Cz,,1,µV\r\n";
        std::ofstream(dir / "night.vmrk", std::ios::binary)
            << "Brain Vision Data Exchange Marker File, Version 1.0\r\n[Common Infos]\r\nCodepage=UTF-8\r\n"
            << "DataFile=night.eeg\r\n[Marker Infos]\r\nMk1=Stimulus,S  1,101,1,0\r\n\r\n";
        {
            std::ofstream data(dir / "night.eeg", std::ios::binary);
            const std::vector<float> zeros(1000, 0.0f);
            data.write(reinterpret_cast<const char *>(zeros.data()), std::streamsize(zeros.size() * sizeof(float)));
        }
        check(reviewFile(dir / "night.eeg") == dir / "night-review.csv", "the review file sits beside the header");
        auto record = [](const std::string &kind, const std::string &row, uint64_t first, uint64_t length) {
            ReviewRecord r;
            r.key = {kind, row, first, length};
            r.values = {{"Start", std::to_string(first / 100.0)}, {"Stage", "N2"}};
            return r;
        };
        ReviewStore store;
        check(store.load(dir / "night-review.csv").empty() && store.empty(), "a missing review file is an empty review");
        const auto a = record("Spindle", "C3, left", 200, 100), b = record("Spindle", "C4", 210, 90),
                   c = record("Slow wave", "C3, left", 500, 120), gone = record("Spindle", "Pz", 800, 60);
        store.set(a, Verdict::Accepted);
        store.set(b, Verdict::Rejected);
        store.set(gone, Verdict::Accepted);
        store.set(c, Verdict::Accepted);
        store.set(c, Verdict::Unreviewed);
        check(store.verdict(a.key) == Verdict::Accepted && store.verdict(b.key) == Verdict::Rejected &&
                  store.verdict(c.key) == Verdict::Unreviewed,
              "decisions are recorded and cleared");
        check(store.save(dir / "night-review.csv", {a, b, c}).empty() && !std::filesystem::exists(dir / "night-review.csv.tmp"),
              "the review saves through a temporary file");
        ReviewStore again;
        const auto loadError = again.load(dir / "night-review.csv");
        const auto stale = again.stale({a.key, b.key, c.key});
        check(loadError.empty() && again.verdict(a.key) == Verdict::Accepted && again.verdict(b.key) == Verdict::Rejected &&
                  again.verdict(c.key) == Verdict::Unreviewed && stale.size() == 1 && stale[0].key == gone.key &&
                  stale[0].values.at("Stage") == "N2",
              "a reloaded review matches events by kind, row and frames, and keeps decisions no longer detected");
        {
            std::ifstream in(dir / "night-review.csv");
            std::string line;
            size_t rows = 0;
            std::getline(in, line);
            const bool header = line.starts_with("Kind,Row,Status,Source,Start");
            while (std::getline(in, line)) rows += !line.empty();
            check(header && rows == 4, "the review file lists every current event and the stale decision");
        }
        {
            // Events added by hand: accepted rows with Source "manual", kept as decisions on no detected event.
            ReviewStore added;
            added.load(dir / "night-review.csv");
            auto missed = record("Spindle", "C3, left", 350, 80);
            missed.values["PTP"] = "41.500";
            added.add(missed);
            const auto *found = added.find(missed.key);
            check(found && isManual(*found) && found->verdict == Verdict::Accepted && added.manual().size() == 1 &&
                      !isManual(*added.find(a.key)),
                  "an added event is an accepted record marked manual");
            check(added.save(dir / "night-review.csv", {a, b, c}).empty(), "a review with an added event saves");
            ReviewStore reloaded;
            reloaded.load(dir / "night-review.csv");
            const auto manual = reloaded.manual();
            check(manual.size() == 1 && manual[0].key == missed.key && manual[0].values.at("PTP") == "41.500" &&
                      reloaded.stale({a.key, b.key, c.key}).size() == 2 && reloaded.verdict(a.key) == Verdict::Accepted,
                  "an added event reloads with its measurements and is not taken for a detected one");
            check(reloaded.remove(missed.key) && reloaded.manual().empty() && !reloaded.remove(missed.key),
                  "an added event can be removed");
            // A review file from before the Source column still loads, with no added events.
            std::ofstream(dir / "old-review.csv")
                << "Kind,Row,Status,Start,End,StartFrame,LengthFrames\nSpindle,C4,accepted,2.1,3.0,210,90\n";
            ReviewStore old;
            check(old.load(dir / "old-review.csv").empty() && old.verdict(b.key) == Verdict::Accepted && old.manual().empty(),
                  "a review file without the Source column loads");
            // Put the earlier review back for the export checks below.
            check(store.save(dir / "night-review.csv", {a, b, c}).empty(), "the earlier review saves again");
        }
        const auto merged = mergeMarkers({{"Spindle accepted", 200, 100}, {"Spindle accepted", 250, 100},
                                          {"Spindle accepted", 600, 50}, {"Slow wave accepted", 210, 100}});
        check(merged.size() == 3 && merged[0].first == 200 && merged[0].length == 150 && merged[1].description == "Slow wave accepted",
              "overlapping accepted events of one kind become one marker");
        std::filesystem::path written;
        const auto exportError = exportReviewed(dir / "night.vhdr", merged, &written);
        check(exportError.empty() && written == dir / "night-reviewed.vhdr", "export writes the reviewed header: " + exportError);
        eeg::Recording reviewed(dir / "night-reviewed.vhdr");
        std::vector<std::string> labels;
        for (const auto &m : reviewed.markers) labels.push_back(m.label + "@" + std::to_string(m.first) + "+" + std::to_string(m.length));
        check(reviewed.frames == 1000 && labels == std::vector<std::string>{"Stimulus S  1@100+1", "Comment Spindle accepted@200+150",
                                                                         "Comment Slow wave accepted@210+100",
                                                                         "Comment Spindle accepted@600+50"},
              "the reviewed copy reads the original data with the original and accepted markers");
        {
            std::ifstream in(dir / "night-reviewed.vmrk", std::ios::binary);
            std::stringstream text;
            text << in.rdbuf();
            check(text.str().find("Mk2=Comment,Spindle accepted,201,150,0\r\n") != std::string::npos,
                  "new markers follow the last marker, 1-based, with the original line endings");
        }
        eeg::Recording original(dir / "night.vhdr");
        check(original.markers.size() == 1, "the original marker file is left alone");
    } catch (const std::exception &e) {
        check(false, std::string("event review: ") + e.what());
    }
    std::cout << "Sleep event summary\n";
    {
        const auto d = describe({1, 2, 3, 4, NAN});
        check(d.n == 4 && near(d.mean, 2.5, 1e-12) && near(d.sd, std::sqrt(5.0 / 3), 1e-12),
              "mean and sample SD (ddof 1) skip missing values");
        check(describe({7}).n == 1 && std::isnan(describe({7}).sd) && describe({}).n == 0, "one value has no SD");
        const double pi = std::numbers::pi;
        const auto c = circular({pi - 0.1, -pi + 0.1});
        check(c.n == 2 && near(std::abs(c.mean), pi, 1e-9) && near(c.r, std::cos(0.1), 1e-9),
              "the circular mean of angles either side of ±π is π, with R cos(0.1)");
        check(near(circular({0.3, 0.3, 0.3}).r, 1, 1e-12) && near(circular({0, pi / 2, pi, -pi / 2}).r, 0, 1e-12),
              "R is 1 for equal angles and 0 for evenly spread ones");
        const auto h = angleHistogram({-pi, -0.01, 0.01, pi / 2, pi}, 4);
        check(h == std::vector<size_t>{2, 1, 1, 1}, "the phase histogram bins from -π, with π wrapping to -π");
        // Two rows; the scoring has 2 min of N2, 1 min of N3 and 1 min of W at 100 Hz.
        const double rate = 100;
        const std::vector<StageSpan> spans{{0, 6000, Stage::W}, {6000, 12000, Stage::N2}, {18000, 6000, Stage::N3}};
        check(near(stageMinutes(spans, {Stage::N2, Stage::N3}, {}, 24000, rate), 3, 1e-12) &&
                  near(stageMinutes(spans, {}, {Stage::N2, Stage::N3}, 24000, rate), 3, 1e-12) &&
                  near(stageMinutes({}, {Stage::N2}, {}, 24000, rate), 4, 1e-12),
              "stage minutes count the chosen stages, the searched ones for all stages, or the whole recording");
        auto event = [](size_t row, Stage stage, double duration, double frequency, bool coupling = false, double phase = 0,
                        double ndPAC = 0) {
            SummaryEvent e;
            e.row = row;
            e.stage = stage;
            e.measures = {duration, frequency};
            e.coupling = coupling;
            e.phase = phase;
            e.ndPAC = ndPAC;
            return e;
        };
        std::vector<SummaryEvent> events{event(0, Stage::N2, 0.6, 12, true, 0.2, 0.1), event(0, Stage::N2, 1.0, 14, true, 0.4, 0),
                                         event(1, Stage::N3, 0.8, 13), event(1, Stage::W, 2.0, 11)};
        SummaryEvent added = event(1, Stage::N2, 0.9, NAN); // added by hand: no frequency
        events.push_back(added);
        const auto lines = summarize(events, {"C3", "C4"}, 2, {Stage::N2, Stage::N3}, true, 3);
        check(lines.size() == 3 && lines[0].row == "C3" && lines[2].row == "All rows", "one line per row, then all rows");
        check(lines[0].count == 2 && near(lines[0].density, 2.0 / 3, 1e-12) && near(lines[0].measures[0].mean, 0.8, 1e-12) &&
                  lines[0].phase.n == 2 && near(lines[0].phase.mean, 0.3, 1e-9) && lines[0].significant == 1,
              "a row's count, density per minute of the stages, means and coupling");
        check(lines[1].count == 2 && lines[1].measures[0].n == 2 && lines[1].measures[1].n == 1 &&
                  near(lines[1].measures[1].mean, 13, 1e-12),
              "events outside the stages are left out, and an added event has a duration but no frequency");
        check(lines[2].count == 4 && near(lines[2].density, 4.0 / 3 / 2, 1e-12) && lines[2].measures[0].n == 4,
              "all rows pool the events, with the mean density over rows");
        const auto unstaged = summarize(events, {"C3", "C4"}, 2, {Stage::N2}, false, 4);
        check(unstaged.back().count == 5, "an unscored recording counts every event");
        check(stageChoice("n3").label == "N3" && stageChoice("nonsense").key == "n2n3", "stage choices by key, N2+N3 by default");
    }
    std::cout << "Event-locked averages\n";
    try {
        // scipy.signal.find_peaks prominences: the highest peak (9) has prominence 1, the lower one (6) 4.
        check(mostProminentPeak({8, 9, 8.5, 2, 6, 0}, 1) == 4, "the most prominent peak, not the highest, is chosen");
        check(mostProminentPeak({0, 1, 1, 1, 0}, 1) == 2, "a plateau peaks at its middle");
        check(mostProminentPeak({0, 3, 0, 2.9, 0, 1, 0}, 3) == 1 && mostProminentPeak({0, 2, 0, 3, 0, 1, 0}, 3) == 3,
              "peaks closer than the distance give way to the higher one");
        check(spindlePeakDistance(100) == 6 && spindlePeakDistance(128) == 8, "YASA's 60 ms peak distance, rounded up");
        check(spindleWindow().size(256) == 513 && slowWaveWindow().before(256) == 102 && slowWaveWindow().after(256) == 204,
              "sync windows of int(rate * seconds) samples each side, as YASA");
        const std::vector<float> w1{1, 2}, w2{3, 6};
        const auto avg = averageWindows({&w1, &w2});
        check(avg.n == 2 && near(avg.mean[1], 4, 1e-12) && near(avg.sd[1], std::sqrt(8.0), 1e-12) &&
                  near(avg.sem[1], 2, 1e-12) && averageWindows({}).n == 0,
              "the average's mean, sample SD and standard error");
        // Landmarks of events added by hand, at 256 Hz: the trough of a 0.8 Hz wave, and the peak of a
        // 13 Hz burst under a Gaussian envelope centred at 5 s.
        const double rate = 256;
        std::vector<double> slow(size_t(10 * rate)), burst(slow.size());
        for (size_t i = 0; i < slow.size(); ++i) {
            const double t = double(i) / rate;
            slow[i] = 60 * std::sin(2 * std::numbers::pi * 0.8 * t);
            burst[i] = 20 * std::exp(-std::pow((t - 5) / 0.2, 2)) * std::cos(2 * std::numbers::pi * 13 * (t - 5));
        }
        // The trough of sin(2π 0.8 t) is at t = 0.9375 + k * 1.25 s; the span covers the one at 4.6875 s.
        const size_t trough = findLandmark(slow, size_t(4.2 * rate), size_t(1.0 * rate), rate, WindowRequest::Find::SlowWaveTrough);
        check(std::abs(double(trough) / rate - 4.6875) < 0.02, "an added slow wave is aligned on its trough");
        const size_t peak = findLandmark(burst, size_t(4.5 * rate), size_t(1.0 * rate), rate, WindowRequest::Find::SpindlePeak);
        check(std::abs(double(peak) / rate - 5) < 0.01, "an added spindle is aligned on its most prominent peak");
        // The window job on a 100 Hz, two-channel recording where channel 1 is the frame number and
        // channel 2 is 1, read as the derivation ch1 - ch2: a window around frame 500 holds 399..599.
        auto dir = std::filesystem::temp_directory_path() / "eeg-average-test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "ramp.vhdr", std::ios::binary)
            << "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nCodepage=UTF-8\nDataFile=ramp.eeg\n"
            << "MarkerFile=ramp.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=2\nSamplingInterval=10000\n"
            << "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\nCh1=A,,1,µV\nCh2=B,,1,µV\n";
        std::ofstream(dir / "ramp.vmrk", std::ios::binary)
            << "Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
            << "DataFile=ramp.eeg\n[Marker Infos]\n";
        {
            std::ofstream data(dir / "ramp.eeg", std::ios::binary);
            for (int f = 0; f < 3000; ++f) {
                const float pair[2] = {float(f), 1.0f};
                data.write(reinterpret_cast<const char *>(pair), sizeof pair);
            }
        }
        RowSpec row;
        row.label = "A-B";
        row.terms = {{0, 1.0}, {1, -1.0}};
        std::vector<WindowRequest> requests{{.row = 0, .landmark = 500, .window = {1, 1}},
                                            {.row = 0, .landmark = 50, .window = {1, 1}},
                                            {.row = 0, .landmark = 2950, .window = {1, 1}},
                                            {.row = 0, .landmark = 560, .window = {0.4, 0.8}}};
        WindowJob job((dir / "ramp.vhdr").string(), {row}, {}, requests);
        while (!job.finished()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const auto results = job.results();
        if (results.size() != 4) throw std::runtime_error("window job: " + job.error());
        check(results[0].ok && results[0].samples.size() == 201 && results[0].samples.front() == 399 &&
                  results[0].samples.back() == 599,
              "a window holds the row's derivation from before to after the landmark");
        check(!results[1].ok && !results[2].ok, "windows that would leave the recording are dropped, as in YASA");
        check(results[3].ok && results[3].samples.size() == 121 && results[3].samples.front() == 519,
              "overlapping windows of different lengths are read together");
    } catch (const std::exception &e) {
        check(false, std::string("averages: ") + e.what());
    }
    std::cout << "Epoch average\n";
    try {
        // MNE's sample grid: round(t * rate) at each end, both included; baseline times within the interval.
        const EpochSpec spec{-0.2, 0.8, -0.2, 0, 150};
        check(spec.first(250) == -50 && spec.last(250) == 200 && spec.size(250) == 251, "epoch samples as MNE");
        check(spec.baseline(250) == std::pair<size_t, size_t>{0, 51}, "baseline from -0.2 s to 0 s, both included");
        check((EpochSpec{-0.2, 0.8, 0, 0, 0}.baseline(250) == std::pair<size_t, size_t>{50, 51}) &&
                  (EpochSpec{-0.2, 0.8, 1, 2, 0}.baseline(250) == std::pair<size_t, size_t>{0, 0}),
              "a one-sample baseline, and none outside the epoch");
        std::vector<double> x{1, 3, 5, 7};
        subtractBaseline(x, {0, 2});
        check(x == std::vector<double>{-1, 1, 3, 5}, "the baseline mean is subtracted");
        Average a, b;
        a.n = b.n = 1;
        a.mean = {1, 2};
        b.mean = {3, 2};
        const auto gfp = globalFieldPower({a, b});
        check(gfp.size() == 2 && near(gfp[0], 1, 1e-12) && near(gfp[1], 0, 1e-12), "GFP is the SD over rows (population)");
        // The 100 Hz ramp recording again: channel A is the frame number and B is 1, read as A-B. An
        // epoch of -0.1..0.1 s at frame 500 holds 489..509 (A-B); baseline -0.1..0 removes its first
        // eleven samples' mean (494), leaving -5..15, the same for every epoch of a ramp.
        auto dir = std::filesystem::temp_directory_path() / "eeg-epoch-test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "ramp.vhdr", std::ios::binary)
            << "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nCodepage=UTF-8\nDataFile=ramp.eeg\n"
            << "MarkerFile=ramp.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=2\n"
            << "SamplingInterval=10000\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\nCh1=A,,1,µV\nCh2=B,,1,µV\n";
        std::ofstream(dir / "ramp.vmrk", std::ios::binary)
            << "Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
            << "DataFile=ramp.eeg\n[Marker Infos]\n";
        {
            std::ofstream data(dir / "ramp.eeg", std::ios::binary);
            for (int f = 0; f < 3000; ++f) {
                const float pair[2] = {float(f), 1.0f};
                data.write(reinterpret_cast<const char *>(pair), sizeof pair);
            }
        }
        RowSpec row;
        row.label = "A-B";
        row.terms = {{0, 1.0}, {1, -1.0}};
        auto run = [&](EpochSpec s, std::vector<EpochCondition> conditions) {
            EpochJob job((dir / "ramp.vhdr").string(), {row}, {}, {FilterSpec{}}, {true}, std::move(conditions), s);
            while (!job.finished()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (!job.error().empty()) throw std::runtime_error("epoch job: " + job.error());
            return job.results();
        };
        auto results = run({-0.1, 0.1, -0.1, 0, 0}, {{"near", {500, 520}}, {"edges", {5, 2995, 1500}}});
        check(results.size() == 2 && results[0].kept == 2 && results[0].rows[0].mean.size() == 21 &&
                  near(results[0].rows[0].mean.front(), -5, 1e-9) && near(results[0].rows[0].mean.back(), 15, 1e-9) &&
                  near(results[0].rows[0].sd[3], 0, 1e-9),
              "epochs of a derivation, baseline-corrected and averaged");
        check(results[1].events == 3 && results[1].kept == 1 && results[1].outside == 2,
              "epochs that leave the recording are dropped, as in MNE");
        results = run({-0.1, 0.1, 0, 0, 15}, {{"ramp", {500, 700}}});
        check(results[0].kept == 0 && results[0].rejected == 2, "epochs above the peak-to-peak limit are rejected");
        results = run({-0.1, 0.1, 0, 0, 25}, {{"ramp", {500, 700}}});
        check(results[0].kept == 2 && results[0].rejected == 0 && near(results[0].rows[0].mean[10], 0, 1e-9),
              "epochs within the limit are kept; a one-sample baseline zeroes the event");
        // Unequal epochs: the mean, sample SD and standard error over epochs.
        row.terms = {{0, 1.0}};
        results = run({0, 0, 1, 1, 0}, {{"two", {100, 300}}}); // baseline outside: none
        check(results[0].kept == 2 && near(results[0].rows[0].mean[0], 200, 1e-9) &&
                  near(results[0].rows[0].sd[0], std::sqrt(20000.0), 1e-6) && near(results[0].rows[0].sem[0], 100, 1e-6),
              "the average's mean, SD and standard error over epochs");
    } catch (const std::exception &e) {
        check(false, std::string("epochs: ") + e.what());
    }
    std::cout << "Time-frequency (ERSP / ITC)\n";
    try {
        // MNE's morlet(sfreq, [f], n_cycles, zero_mean=True): length, centre and an off-centre value, norm.
        const auto w = morletWavelet(250, 10, 5);
        check(w.size() == 199 && near(w[99].real(), 0.23815562412970154, 1e-12) && near(w[99].imag(), 0, 1e-12) &&
                  near(w[110].real(), -0.19004494279420792, 1e-12) && near(w[110].imag(), 0.07524381419655796, 1e-12),
              "a Morlet wavelet as MNE's (250 Hz, 10 Hz, 5 cycles)");
        const auto v = morletWavelet(160, 2, 1);
        double norm = 0;
        for (auto x : v) norm += std::norm(x);
        check(v.size() == 127 && near(v[63].real(), 0.1800686361862286, 1e-12) &&
                  near(v[74].imag(), 0.23960529862344357, 1e-12) && near(norm, 2, 1e-12),
              "a one-cycle 2 Hz wavelet with MNE's zero-mean offset, norm sqrt(2)");
        TfrSpec spec;
        check(spec.frequencies(160).size() == 39 && spec.frequencies(160).front() == 2 && spec.frequencies(160).back() == 40 &&
                  spec.frequencies(60).back() == 29,
              "wavelet frequencies in 1 Hz steps below Nyquist");
        check(spec.step(160) == 2 && spec.step(1000) == 10, "about 100 output samples per second");
        check(near(erspValue(2, 1, false), 10 * std::log10(2.0), 1e-12) && near(erspValue(2, 1, true), 100, 1e-12) &&
                  std::isnan(erspValue(2, 0, false)),
              "ERSP in dB and percent against the baseline");
        // A 250 Hz recording: noise (SD 5) with a 20 µV 10 Hz burst from 0.2 to 0.6 s after each event,
        // always in the same phase. The job's FFT convolution must equal a direct convolution of each
        // padded epoch; the burst is phase-locked (ITC near 1) and far above the baseline power.
        const double rate = 250;
        std::vector<double> data(size_t(40 * rate));
        std::mt19937 rng(5);
        std::normal_distribution<double> noise(0, 5);
        std::vector<uint64_t> onsets{75}; // 0.3 s: too close to the start
        for (double t = 2; t < 38; t += 3) onsets.push_back(uint64_t(t * rate));
        for (auto &x : data) x = noise(rng);
        for (uint64_t o : onsets) {
            for (size_t i = size_t(0.2 * rate); i < size_t(0.6 * rate); ++i) {
                data[o + i] += 20 * std::sin(2 * std::numbers::pi * 10 * double(i) / rate);
            }
        }
        auto dir = std::filesystem::temp_directory_path() / "eeg-tfr-test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "burst.vhdr", std::ios::binary)
            << "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nCodepage=UTF-8\nDataFile=burst.eeg\n"
            << "MarkerFile=burst.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=1\n"
            << "SamplingInterval=4000\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\nCh1=Cz,,1,µV\n";
        std::ofstream(dir / "burst.vmrk", std::ios::binary)
            << "Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
            << "DataFile=burst.eeg\n[Marker Infos]\n";
        {
            std::ofstream out(dir / "burst.eeg", std::ios::binary);
            for (double x : data) {
                const float f = float(x);
                out.write(reinterpret_cast<const char *>(&f), sizeof f);
            }
        }
        RowSpec row;
        row.label = "Cz";
        row.terms = {{0, 1.0}};
        spec.startS = -0.5;
        spec.endS = 1.0;
        spec.baselineStartS = -0.5;
        spec.baselineEndS = -0.1;
        spec.rejectUV = 0;
        spec.freqMinHz = 6;
        spec.freqMaxHz = 14;
        TfrJob job((dir / "burst.vhdr").string(), {row}, {}, {FilterSpec{}}, {true}, {{"burst", onsets}}, spec);
        while (!job.finished()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!job.error().empty()) throw std::runtime_error("tfr job: " + job.error());
        const auto results = job.results();
        const auto freqs = job.frequencies(), times = job.times();
        const auto &r = results.at(0);
        check(r.events == 13 && r.kept == 12 && r.outside == 1, "epochs without half a wavelet of data are dropped");
        // step(250) = 3: times on multiples of 12 ms from the event, from -0.5 s (sample -125 is not one; -123 is).
        check(freqs.size() == 9 && !times.empty() && near(times.front(), -0.492, 1e-9) &&
                  std::find_if(times.begin(), times.end(), [](double t) { return std::abs(t) < 1e-12; }) != times.end(),
              "output times on multiples of the step, including the event");
        // Direct convolution, as MNE's np.convolve(x, w, "same"), over every kept epoch.
        double worstPower = 0, worstItc = 0;
        for (size_t q = 0; q < freqs.size(); ++q) {
            const auto wq = morletWavelet(rate, freqs[q], spec.cyclesPerHz * freqs[q]);
            const long h = long(wq.size() / 2);
            for (size_t j = 0; j < times.size(); j += 7) {
                const int64_t at = std::llround(times[j] * rate);
                double power = 0;
                std::complex<double> phase = 0;
                for (size_t e = 1; e < onsets.size(); ++e) {
                    std::complex<double> y = 0;
                    for (long k = -h; k <= h; ++k) y += wq[size_t(k + h)] * data[size_t(int64_t(onsets[e]) + at - k)];
                    power += std::norm(y);
                    phase += y / std::abs(y);
                }
                power /= 12;
                const double itc = std::abs(phase) / 12;
                const size_t cell = q * times.size() + j;
                worstPower = std::max(worstPower, std::abs(r.power[0][cell] - power) / power);
                worstItc = std::max(worstItc, std::abs(r.itc[0][cell] - itc));
            }
        }
        check(worstPower < 1e-4 && worstItc < 1e-4, "power and ITC equal a direct convolution of each epoch");
        auto cell = [&](double f, double t) {
            const size_t q = size_t(std::find(freqs.begin(), freqs.end(), f) - freqs.begin());
            size_t j = 0;
            for (size_t i = 0; i < times.size(); ++i) if (std::abs(times[i] - t) < std::abs(times[j] - t)) j = i;
            return std::pair{q, j};
        };
        const auto [q10, jb] = cell(10, 0.4);
        const auto [qb, jbase] = cell(10, -0.3);
        check(r.itc[0][q10 * times.size() + jb] > 0.95 && r.itc[0][qb * times.size() + jbase] < 0.7,
              "the burst is phase-locked; the baseline noise is not");
        check(erspValue(r.power[0][q10 * times.size() + jb], r.baseline[0][q10], false) > 10,
              "the burst's power is more than 10 dB above the baseline");
    } catch (const std::exception &e) {
        check(false, std::string("time-frequency: ") + e.what());
    }
    std::cout << "Spindle job (whole-recording pass)\n";
    try {
        // 500 Hz, two channels: spindles plus a 120 Hz hum on the first (it would alias to 20 Hz
        // without the anti-alias filter), noise on the second. One spindle crosses the 60 s chunk edge.
        const double rate = 500, seconds = 300;
        std::vector<double> planted{12.4, 33.1, 59.6, 91.2, 130.7, 171.5, 205.2, 244.8, 281.3};
        auto first = spindleSignal(rate, seconds, planted, true);
        // Slow waves away from the spindles, one at the 120 s chunk edge: 100 uV, planted at .4-.6 s past
        // the second so their troughs fall in the fixture's 1 Hz background troughs (out of phase it can
        // distort a wave beyond the duration limits).
        const std::vector<double> slowAt{22.5, 73.5, 119.6, 151.5, 190.4, 262.5};
        for (double t : slowAt) plantSlowWave(first, rate, t, 100);
        std::mt19937 rng(11);
        std::normal_distribution<double> noise(0, 8);
        auto dir = std::filesystem::temp_directory_path() / "eeg-reader-test";
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "spindles.vhdr", std::ios::binary)
            << "Brain Vision Data Exchange Header File Version 1.0\r\n[Common Infos]\r\nCodepage=UTF-8\r\n"
            << "DataFile=spindles.eeg\r\nMarkerFile=spindles.vmrk\r\nDataFormat=BINARY\r\n"
            << "DataOrientation=MULTIPLEXED\r\nNumberOfChannels=2\r\nSamplingInterval=2000\r\n"
            << "[Binary Infos]\r\nBinaryFormat=IEEE_FLOAT_32\r\n[Channel Infos]\r\nCh1=Cz,,1,µV\r\nCh2=Pz,,1,µV\r\n";
        std::ofstream(dir / "spindles.vmrk", std::ios::binary)
            << "Brain Vision Data Exchange Marker File Version 1.0\r\n[Common Infos]\r\nCodepage=UTF-8\r\n"
            << "DataFile=spindles.eeg\r\n[Marker Infos]\r\n";
        {
            std::ofstream data(dir / "spindles.eeg", std::ios::binary);
            for (float v : first) {
                const float pair[2] = {v, float(noise(rng))};
                data.write(reinterpret_cast<const char *>(pair), sizeof pair);
            }
        }
        RowSpec cz;
        cz.label = "Cz";
        cz.terms = {{0, 1.0}};
        SleepEventJob job((dir / "spindles.vhdr").string(), {{3, cz}}, {}, {});
        for (int i = 0; i < 600 && !job.finished(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        check(job.finished() && job.error().empty() && job.analysisRate() == 100, "job finishes at 100 Hz: " + job.error());
        std::vector<double> onsets;
        bool rows = true;
        for (const auto &c : job.spindles()) {
            onsets.push_back(c.first / rate);
            rows = rows && c.display == 3 && c.length > rate / 2;
        }
        auto [hits, extra] = spindleHits(planted, onsets);
        check(hits == int(planted.size()) && extra == 0 && rows,
              "job finds every planted spindle in recording frames on its row (" + std::to_string(hits) + "/" +
                  std::to_string(planted.size()) + ", " + std::to_string(extra) + " extra)");
        const auto slow = job.slowWaves();
        int found = 0;
        bool framed = true;
        for (const auto &w : slow) {
            found += std::any_of(slowAt.begin(), slowAt.end(), [&](double t) { return std::abs(w.negPeak / rate - (t + 0.3125)) < 0.15; });
            framed = framed && w.display == 3 && w.first < w.negPeak && w.negPeak < w.mid && w.mid < w.posPeak &&
                     w.posPeak < w.first + w.length;
        }
        check(found == int(slowAt.size()) && slow.size() == slowAt.size() && framed,
              "job finds every planted slow wave in recording frames (" + std::to_string(found) + "/" +
                  std::to_string(slowAt.size()) + ", " + std::to_string(slow.size()) + " found)");
        // Only N2 from 100 to 200 s is searched when stages are given.
        SleepEventJob staged((dir / "spindles.vhdr").string(), {{0, cz}}, {},
                          {{0, 50000, Stage::W}, {50000, 50000, Stage::N2}, {100000, 50000, Stage::R}});
        for (int i = 0; i < 600 && !staged.finished(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto inN2 = staged.spindles();
        check(staged.staged() && !inN2.empty() && std::all_of(inN2.begin(), inN2.end(), [&](const auto &c) {
                  return c.first >= 50000 && c.first < 100000;
              }), "with stages, only N1-N3 is searched");
        const auto slowN2 = staged.slowWaves();
        check(slowN2.size() == 3 && std::all_of(slowN2.begin(), slowN2.end(), [&](const auto &w) {
                  return w.negPeak >= 50000 && w.negPeak < 100000;
              }), "with stages, slow waves come only from N2-N3 (" + std::to_string(slowN2.size()) + " found)");
        // N1 is searched for spindles but not for slow waves.
        SleepEventJob light((dir / "spindles.vhdr").string(), {{0, cz}}, {}, {{0, 150000, Stage::N1}});
        for (int i = 0; i < 600 && !light.finished(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        check(!light.spindles().empty() && light.slowWaves().empty(), "N1 has spindle candidates but no slow waves");
    } catch (const std::exception &e) {
        check(false, std::string("spindle job: ") + e.what());
    }

    std::cout << "Montage\n";
    {
        std::vector<std::string> names{"Fp1", "Fz", "F3", "C3", "O1", "Cz", "C4", "O2", "F4", "TP10", "LOc", "ROc", "Aux1", "EEG Fpz-Cz"};
        auto rows = parseMontage("C3-TP10, Cz-avg, LOc-ROc, Aux1:emg, EEG Fpz-Cz, C4-(TP10+Cz)/2", names);
        check(rows.size() == 6, "six rows parsed");
        check(rows[0].terms.size() == 2 && rows[0].terms[1].second == -1 && rows[0].kind == Kind::EEG, "bipolar A-B");
        check(rows[1].minusAverage && rows[1].terms.size() == 1, "A-avg uses the common average");
        check(rows[2].kind == Kind::EOG && rows[2].label == "LOc-ROc", "EOG kind inferred from LOc");
        check(rows[3].kind == Kind::EMG && rows[3].label == "Aux1", "tag overrides kind");
        check(rows[4].terms.size() == 1 && rows[4].terms[0].first == 13, "names containing '-' match whole");
        check(rows[5].terms.size() == 3 && near(rows[5].terms[2].second, -0.5, 1e-12), "linked reference (A+B)/2");
        bool threw = false;
        try { parseMontage("C3-XX", names); } catch (const std::exception &) { threw = true; }
        check(threw, "unknown derivation is an error");
        check(parseMontage("", names).size() == 8, "empty selects first eight");
        check(presetMontage("aasm", names) == "F3-TP10, C3-TP10, O1-TP10, LOc-TP10, ROc-TP10", "AASM uses M2 backups when M1 is absent: " + presetMontage("aasm", names));
        std::vector<std::string> physionet{"C3", "C4", "Cz", "F3", "F4", "O1", "O2", "T7", "T8", "T9", "T10", "Fz", "Pz", "FCz"};
        check(presetMontage("aasm", physionet) == "F4-T9, C4-T9, O2-T9", "AASM with T9/T10 mastoid stand-ins: " + presetMontage("aasm", physionet));
        check(presetFilter("mi", Kind::EEG, {0, 0, 50}) == FilterSpec{8, 30, 50}, "motor-imagery preset keeps 8–30 Hz and the notch");
        check(presetFilter("mi", Kind::Misc, {0, 0, 50}) == FilterSpec{}, "motor-imagery preset leaves misc rows raw");
        check(presetMontage("frontal", physionet) == "F3-avg, Fz-avg, F4-avg, FCz-avg, C3-avg, Cz-avg, C4-avg, Pz-avg", "frontal ERP preset");
        check(parseMontage(presetMontage("1020", physionet), physionet).size() == 11, "10-20 subset keeps the 11 available electrodes");
    }

    if (argc == 3 && std::string(argv[1]) == "dump") {
        std::string dir = argv[2];
        std::vector<double> coeffs;
        for (auto &s : design({0.3, 35, 60}, rate)) coeffs.insert(coeffs.end(), {s.b0, s.b1, s.b2, 1, s.a1, s.a2});
        write(dir + "/sos.txt", coeffs);
        write(dir + "/input.txt", longer);
        write(dir + "/filtfilt.txt", reference);
        write(dir + "/welch.txt", welch(longer.data(), longer.size(), 512, rate));
        for (size_t n : {256, 1024}) {
            std::vector<double> flat;
            for (auto &t : dpss(n, 2.0, 3)) flat.insert(flat.end(), t.begin(), t.end());
            write(dir + "/dpss" + std::to_string(n) + ".txt", flat);
        }
    }
    try {
        // BrainVision reader: ANSI headers, optional resolution/unit, 1-based markers, escaped commas.
        eeg::Recording ansi(recording("ansi", "Ch1=Fp1,,0.5,\xB5V\r\nCh2=O\xFC,,2,mV\r\n", "ANSI",
                                      "Mk1=Stimulus,S\\1 1,2,1,0\r\n"));
        check(ansi.channels[0].microvoltsPerUnit == 0.5 && ansi.channels[1].microvoltsPerUnit == 2000,
              "ANSI header: \xC2\xB5V and mV resolutions");
        check(ansi.channels[1].name == "O\xC3\xBC", "ANSI channel name converted to UTF-8");
        check(ansi.markers.size() == 1 && ansi.markers[0].first == 1 && ansi.markers[0].description == "S, 1",
              "marker position is 1-based and \\1 unescapes to a comma");
        eeg::Recording defaults(recording("defaults", "Ch1=Cz\r\nCh2=Pz,,,\r\n", "UTF-8",
                                          "Mk1=New Segment,,1,1,-1,20240102030405000000\r\n"));
        std::vector<float> values(4);
        defaults.read(0, 2, values.data());
        check(defaults.channels[0].microvoltsPerUnit == 1 && defaults.channels[1].microvoltsPerUnit == 1 &&
                  values[0] == 1 && values[2] == 2,
              "blank or missing resolution and unit default to 1 \xC2\xB5V");
        check(defaults.markers[0].channel == 0 && defaults.markers[0].date == "20240102030405000000",
              "channel -1 means all channels; New Segment date kept");
        bool rejected = false;
        try {
            eeg::Recording bad(recording("bad", "Ch1=Cz,,1,furlongs\r\nCh2=Pz\r\n", "UTF-8", ""));
        } catch (const std::exception &) {
            rejected = true;
        }
        check(rejected, "unknown unit is still rejected");
    } catch (const std::exception &e) {
        check(false, std::string("BrainVision reader: ") + e.what());
    }
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + "\n" : std::string("PASS: dsp\n"));
    return failures ? 1 : 0;
}
