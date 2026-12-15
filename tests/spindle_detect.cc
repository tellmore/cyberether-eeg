// Runs the trace view's background spindle and slow-wave search (src/spindles.hh, src/slowwaves.hh,
// src/coupling.hh) on one recording and writes the spindle candidates as CSV (Start, Peak, End and
// Duration in seconds, Peak being YASA's most prominent peak, plus Frequency, Amplitude and RelPower),
// or with --slow-waves the slow waves in YASA's
// sw_detect(coupling=True) columns (Start, NegPeak, MidCrossing, PosPeak, End, Duration, ValNegPeak,
// ValPosPeak, PTP, Slope, Frequency, SigmaPeak, PhaseAtSigmaPeak, ndPAC) plus Spindle, 1 when a
// detected spindle on the channel overlaps the ±1 s coupling window around the negative peak; for
// tools/score_dreams.py --csv. No CyberEther needed.
//   spindle_detect RECORDING.vhdr OUT.csv [--channel EXPR] [--stages] [--slow-waves]
// EXPR is one row of the Channels syntax (default: the first channel). --stages searches only N1-N3
// for spindles and N2-N3 for slow waves, from the recording's stage markers, as the viewer does when
// the recording is scored.
#include "../src/brainvision.hh"
#include "../src/events.hh"
#include "../src/montage.hh"
#include "../src/spindles.hh"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <thread>

int main(int argc, char **argv) try {
    std::string header, out, expression;
    bool staged = false, slow = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--channel" && i + 1 < argc) {
            expression = argv[++i];
        } else if (arg == "--stages") {
            staged = true;
        } else if (arg == "--slow-waves") {
            slow = true;
        } else if (header.empty()) {
            header = arg;
        } else if (out.empty()) {
            out = arg;
        } else {
            throw std::runtime_error("unexpected argument " + arg);
        }
    }
    if (header.empty() || out.empty()) {
        std::cerr << "Usage: spindle_detect RECORDING.vhdr OUT.csv [--channel EXPR] [--stages] [--slow-waves]\n";
        return 2;
    }
    eeg::Recording recording(header);
    std::vector<std::string> names;
    for (const auto &c : recording.channels) names.push_back(c.name);
    if (expression.empty()) expression = names.at(0);
    auto rows = EEG::parseMontage(expression, names);
    if (rows.size() != 1) throw std::runtime_error("--channel must name exactly one row");
    std::vector<size_t> averaged;
    for (size_t c = 0; c < names.size(); ++c) {
        if (EEG::inferKind(names[c]) == EEG::Kind::EEG) averaged.push_back(c);
    }
    std::vector<EEG::StageSpan> spans;
    if (staged) {
        std::vector<EEG::Stage> stages;
        std::vector<uint64_t> positions, lengths;
        for (const auto &m : recording.markers) {
            stages.push_back(EEG::sleepStage(m.type, m.description));
            positions.push_back(m.first);
            lengths.push_back(m.length);
        }
        spans = EEG::stageSpans(stages, positions, lengths, recording.frames, uint64_t(std::llround(30 * recording.rate)));
        if (spans.empty()) throw std::runtime_error("--stages: the recording has no stage markers");
    }
    const auto began = std::chrono::steady_clock::now();
    EEG::SleepEventJob job(header, {{0, rows[0]}}, averaged, spans);
    while (!job.finished()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (!job.error().empty()) throw std::runtime_error(job.error());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    std::ofstream csv(out);
    if (slow) {
        const auto waves = job.slowWaves();
        const double rate = recording.rate;
        csv << "Start,NegPeak,MidCrossing,PosPeak,End,Duration,ValNegPeak,ValPosPeak,PTP,Slope,Frequency,SigmaPeak,"
               "PhaseAtSigmaPeak,ndPAC,Spindle\n";
        for (const auto &c : waves) {
            char line[320];
            std::snprintf(line, sizeof line, "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.4f,", c.first / rate,
                          c.negPeak / rate, c.mid / rate, c.posPeak / rate, (c.first + c.length) / rate, c.length / rate,
                          c.wave.negUV, c.wave.posUV, c.wave.ptpUV, c.wave.slope, c.wave.frequencyHz);
            csv << line;
            if (c.wave.coupling) {
                std::snprintf(line, sizeof line, "%.4f,%.6f,%.6f,", c.sigmaPeak / rate, c.wave.phase, c.wave.ndPAC);
                csv << line;
            } else {
                csv << ",,,";
            }
            csv << (c.withSpindle ? 1 : 0) << '\n';
        }
        std::cout << waves.size() << " slow waves on " << rows[0].label << " in " << recording.frames / rate << " s at "
                  << job.analysisRate() << " Hz" << (staged ? ", N2-N3 only" : "") << " (" << ms << " ms)\n";
        return 0;
    }
    csv << "Start,Peak,End,Duration,Frequency,Amplitude,RelPower\n";
    const auto found = job.spindles();
    for (const auto &c : found) {
        const double start = double(c.first) / recording.rate, duration = double(c.length) / recording.rate;
        char line[160];
        std::snprintf(line, sizeof line, "%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.3f\n", start, double(c.peak) / recording.rate,
                      start + duration, duration, c.spindle.frequencyHz, c.spindle.peakToPeakUV, c.spindle.relativePower);
        csv << line;
    }
    std::cout << found.size() << " candidates on " << rows[0].label << " in " << recording.frames / recording.rate
              << " s at " << job.analysisRate() << " Hz" << (staged ? ", N1-N3 only" : "") << " (" << ms << " ms)\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "spindle_detect: " << e.what() << '\n';
    return 1;
}
