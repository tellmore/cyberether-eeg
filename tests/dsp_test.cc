// Platform-neutral unit tests for src/dsp.hh. Build with any C++20 compiler; no CyberEther needed.
//   dsp_test            run built-in checks
//   dsp_test dump DIR   also write reference vectors for tests/dsp_reference.py (SciPy comparison)
#include "../src/dsp.hh"
#include "../src/events.hh"
#include "../src/montage.hh"
#include "../src/spectral.hh"
#include <cstdio>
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
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + "\n" : std::string("PASS: dsp\n"));
    return failures ? 1 : 0;
}
