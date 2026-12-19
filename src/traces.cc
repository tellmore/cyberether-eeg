#include "plugin.hh"
#include <jetstream/detail/module_impl.hh>
#include <jetstream/flowgraph_environment.hh>
#include <jetstream/render/base/window.hh>
#include <jetstream/render/base/texture.hh>
#include <jetstream/render/base/surface.hh>
#include <jetstream/render/components/image.hh>
#ifdef JST_OS_MAC
#include <jetstream/render/devices/metal/texture.hh>
#include <jetstream/render/devices/metal/surface.hh>
#endif
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include "brainvision.hh"
#include "canvas.hh"
#include "fft.hh"
#include "events.hh"
#include "montage.hh"
#include "overview.hh"
#include "spectral.hh"
#include "review.hh"
#include "spindles.hh"
#include "summary.hh"
#include "averages.hh"
#include "epochs.hh"
#include "tfr.hh"
#include <bit>
#include <array>
#include <map>
#include <cstring>
#include <numbers>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <functional>
#include <numeric>
#include <optional>
#include <sstream>

namespace Jetstream::Modules {
namespace {
// Layout in points. The right and bottom edges follow the view size (see TraceView::applySize);
// at the default 1280 x 720 they are 1250 and 660.
constexpr int left = 84, plotTop = 69, rightMargin = 30, bottomMargin = 60;
// Smallest layout in points; smaller views are drawn at a reduced scale instead.
constexpr double minWidth = 1180, minHeight = 520;
// Backing store capacity in device pixels. Larger views are rendered at a lower resolution and stretched.
constexpr U64 maxPixelWidth = 3840, maxPixelHeight = 2160;
// Overview strip (traces display): whole recording, 0–25 Hz, between the header and event lanes.
constexpr int stripTop = 38, stripBottom = 98, overviewShift = 66;
// Hypnogram strip (traces display, recordings with stage markers): under the overview, or in its
// place when the overview is off. Levels W, R, N1, N2, N3 from top to bottom.
constexpr int hypnogramHeight = 64, hypnogramShift = 72;
// Spindle density strip (traces display, with spindle candidates on): under the hypnogram, or in
// the highest free strip slot.
constexpr int densityHeight = 28, densityShift = 36;

void line(EEG::Canvas* ctx, double x, double y, double x2, double y2) {
    ctx->moveTo(x, y);
    ctx->lineTo(x2, y2);
}
// Strokes the outline of a rectangle in the current stroke colour.
void outline(EEG::Canvas* ctx, double x, double y, double w, double h) {
    ctx->moveTo(x, y);
    ctx->lineTo(x + w, y);
    ctx->lineTo(x + w, y + h);
    ctx->lineTo(x, y + h);
    ctx->lineTo(x, y);
    ctx->stroke();
}
void label(EEG::Canvas* ctx, double x, double y, const std::string& value) {
    ctx->text(x, y, value);
}
template <typename T> T attribute(const Tensor &tensor, const char *key) {
    auto value = tensor.attribute(key);
    auto ptr = std::any_cast<T>(&value);
    if (!ptr) {
        throw std::runtime_error(std::string("Missing EEG tensor attribute: ") + key);
    }
    return *ptr;
}
// Checks first: Tensor::attribute logs an error for a missing key, and these keys are often absent.
template <typename T> std::optional<T> optionalAttribute(const Tensor &tensor, const char *key) {
    if (!tensor.hasAttribute(key)) return std::nullopt;
    auto value = tensor.attribute(key);
    auto ptr = std::any_cast<T>(&value);
    return ptr ? std::optional<T>(*ptr) : std::nullopt;
}
// Major tick spacing in seconds giving at most about eight labels across the window.
double majorStep(double duration) {
    for (double step : {0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0}) {
        if (duration / step <= 8) return step;
    }
    return 7200;
}
std::vector<std::string> labelList(const Tensor &tensor, const char *key) {
    std::vector<std::string> result;
    for (const auto &label : attribute<Parser::Sequence>(tensor, key)) {
        result.push_back(std::any_cast<std::string>(label));
    }
    return result;
}
} // namespace

struct TraceView : Module::Impl, DynamicConfig<Traces>, NativeCpuRuntimeContext, Scheduler::Context {
    Tensor input;
    std::vector<std::string> names, eventNames, eventTypes, eventDescriptions;
    std::vector<EEG::Color> eventColors;
    std::vector<EEG::Stage> eventStages;   // per marker; None for markers that are not stages
    std::vector<EEG::StageSpan> stageSpans; // scored stages over the recording, for the hypnogram
    std::vector<bool> eventShown;
    std::string seekKey;
    std::optional<double> clockStart; // wall-clock seconds of day at recording frame 0
    int top = plotTop;                // plot top; lower when the overview strip is shown
    std::string sourcePath;
    std::unique_ptr<EEG::Overview> overviewJob;
    std::string overviewKey;
    std::vector<uint8_t> overviewImage; // cached RGBA strip
    size_t overviewImageDone = SIZE_MAX;
    int overviewImageWidth = 0, overviewImageHeight = 0; // device pixels
    std::string overviewImageScale;
    const EEG::Overview *overviewImageJob = nullptr;
    // Spindle candidates and slow waves over the whole recording, from one background job.
    std::unique_ptr<EEG::SleepEventJob> eventJob;
    std::string eventKey;
    bool eventsCollected = false;
    int eventPercent = -1;                          // progress last drawn
    U64 eventBinWidth = 1;                          // frames per density bin
    std::vector<EEG::SpindleCandidate> spindleFound; // copied once the job finishes
    std::vector<EEG::SlowWaveCandidate> waveFound;
    // Per kind: overlapping candidates across rows in time order, the group last stepped to, and the
    // density over the recording with its fixed full-height rate per minute.
    struct EventTrack {
        std::vector<EEG::SpindleGroup> groups;
        std::optional<size_t> current;
        std::vector<EEG::SpindleBin> bins;
        double scale = 5;
    };
    EventTrack spindleTrack, waveTrack;
    // Accept/reject review of the events, saved beside the recording after every decision.
    EEG::ReviewStore review;
    std::string reviewError;                         // last load/save failure, shown until a save works
    std::string reviewNote;                          // last action, shown in the header for a few seconds
    std::chrono::steady_clock::time_point reviewNoteAt;
    bool reviewingWaves = false;                     // A/X/U act on the kind last stepped through
    // A span dragged across one row, to add as an event the detectors missed (S spindle, W slow wave).
    struct Selection {
        size_t row = 0;
        U64 anchor = 0, end = 0; // recording frames where the drag started and where it is now
        double pressX = 0;
        bool dragging = true, moved = false;
        U64 first() const { return std::min(anchor, end); }
        U64 last() const { return std::max(anchor, end); }
    };
    std::optional<Selection> selection;
    // Summary averages: each event's window at the recording's rate, by its review key, read by a
    // background job for the events still missing; cleared when the searched rows change.
    std::map<EEG::ReviewKey, EEG::WindowResult> windows;
    std::unique_ptr<EEG::WindowJob> windowJob;
    std::vector<EEG::ReviewKey> windowJobKeys; // windowJob's requests, in order
    std::string windowsFor;                    // the eventKey of the events they belong to
    // Epoch average: one background job per settings key; its results once finished.
    std::unique_ptr<EEG::EpochJob> epochJob;
    std::string epochKey;
    std::vector<EEG::ConditionAverage> epochResults;
    std::string epochError, epochNote; // epochNote: conditions left out
    int epochExpanded = -1;            // rows page: the tile shown alone
    // Time-frequency (ERSP / ITC): likewise, with frequencies and output times.
    std::unique_ptr<EEG::TfrJob> tfrJob;
    std::string tfrKey, tfrError, tfrNote;
    std::vector<EEG::ConditionTfr> tfrResults;
    std::vector<double> tfrFreqs, tfrTimes;
    int tfrExpanded = -1; // row × conditions + condition of the tile shown alone
    std::vector<U64> positions, lengths, eventChannels;
    std::vector<size_t> selected, averaged; // channels read by rows; channels in the common average
    // The view is laid out in points (width x height) and drawn at pixelScale device pixels per
    // point into the top-left pixelWidth x pixelHeight of `pixels` (a maxPixelWidth-wide texture).
    // An Image component scales that region onto a surface that follows the node's size.
    int width = 1280, height = 720, right = 1250, bottom = 660;
    int pixelWidth = 1280, pixelHeight = 720;
    double pixelScale = 1;
    Extent2D<U64> framebufferSize{1280, 720};
    F32 surfaceScale = 1;
    std::vector<uint8_t> pixels, tilePixels;
    std::shared_ptr<Render::Texture> texture, framebufferTexture;
    std::shared_ptr<Render::Surface> renderSurface;
    std::shared_ptr<Render::Components::Image> imageComponent;
    std::unique_ptr<EEG::Canvas> context;
    double rate = 0;
    U64 frames = 0;
    double mouseX = -1, mouseY = -1;
    bool redraw = true;
    int expanded = -1;
    std::map<U64, std::vector<float>> spectra; // per row start: dB for [channel][bin]
    size_t cachedN = 0, cachedBins = 0;
    std::unique_ptr<EEG::RowEstimator> rowEstimator;
    EEG::RowEstimator::Method cachedMethod = EEG::RowEstimator::Method::Multitaper;

    std::string estimatorLabel(size_t n) const {
        const double seconds = n / rate;
        switch (EEG::RowEstimator::parse(estimator)) {
        case EEG::RowEstimator::Method::Hann: return jst::fmt::format("Hann, {:.2f} s", seconds);
        case EEG::RowEstimator::Method::Welch: return jst::fmt::format("Welch 3 × {:.2f} s", seconds / 2);
        default: return jst::fmt::format("multitaper NW 2, 3 tapers, {:.2f} s", seconds);
        }
    }
    // Sequential ramp for absolute power; diverging blue–dark–amber for relative power.
    static EEG::Color waterfallColor(double t, bool diverging) {
        if (!diverging) {
            return {std::clamp(2 * t - .8, 0., 1.), std::min(1., 1.4 * t), .15 + .65 * std::sin(std::numbers::pi * t)};
        }
        static const std::array<EEG::Color, 5> stops{{
            {.30, .65, 1.0}, {.12, .32, .62}, {.07, .09, .12}, {.78, .30, .22}, {1.0, .82, .35}}};
        const double x = std::clamp(t, 0., 1.) * 4;
        const size_t i = std::min<size_t>(3, size_t(x));
        const double f = x - double(i);
        return {stops[i].r + (stops[i + 1].r - stops[i].r) * f, stops[i].g + (stops[i + 1].g - stops[i].g) * f,
                stops[i].b + (stops[i + 1].b - stops[i].b) * f};
    }
    // Display rows: a label, a linear combination of recording channels, and a signal kind.
    using Row = EEG::RowSpec;
    std::vector<Row> rows;
    // Own reader for context around the window, so filters settle before the visible edge.
    std::unique_ptr<eeg::Recording> reader;
    std::vector<std::vector<float>> shown, raw; // per row, `valid` samples
    std::vector<float> contextBefore, contextAfter; // waterfall: recording just outside the window
    std::vector<EEG::FilterSpec> rowFilters;
    U64 settings = 1, cachedSettings = 0, cachedFirst = 0, cachedValid = 0;

    EEG::FilterSpec customFilter() const {
        return {highpassHz, lowpassHz, notch == "50" ? 50.0 : notch == "60" ? 60.0 : 0.0};
    }
    // Parses the Channels expression into rows and records the channels they read.
    void buildRows(const std::string &expression) {
        auto parsed = EEG::parseMontage(expression, names);
        rows = std::move(parsed);
        selected.clear();
        for (const auto &row : rows) {
            for (auto [c, w] : row.terms) {
                if (std::find(selected.begin(), selected.end(), c) == selected.end()) selected.push_back(c);
            }
        }
        averaged.clear();
        for (size_t c = 0; c < names.size(); ++c) {
            if (EEG::inferKind(names[c]) == EEG::Kind::EEG) averaged.push_back(c);
        }
    }
    double rowSpan(const Row &row) const {
        return row.kind == EEG::Kind::EOG ? eogSpanUV : row.kind == EEG::Kind::EMG ? emgSpanUV : spanUV;
    }
    static EEG::Color kindColor(EEG::Kind kind) {
        switch (kind) {
        case EEG::Kind::EOG: return {.74, .62, 1.0};
        case EEG::Kind::EMG: return {.84, .86, .40};
        case EEG::Kind::ECG: return {.98, .55, .50};
        case EEG::Kind::Misc: return {.70, .74, .78};
        default: return {.43, .86, .81};
        }
    }
    // "150 µV per row", or per kind when rows mix kinds: "EEG 150 · EOG 300 µV/row".
    std::string spanLabel() const {
        std::vector<EEG::Kind> kinds;
        for (const auto &row : rows) {
            if (std::find(kinds.begin(), kinds.end(), row.kind) == kinds.end()) kinds.push_back(row.kind);
        }
        if (kinds.size() == 1 && rowSpan(rows.front()) == spanUV) {
            return jst::fmt::format("{:g} µV per row", spanUV);
        }
        std::string text;
        for (auto k : {EEG::Kind::EEG, EEG::Kind::EOG, EEG::Kind::EMG, EEG::Kind::ECG, EEG::Kind::Misc}) {
            if (std::find(kinds.begin(), kinds.end(), k) == kinds.end()) continue;
            Row probe;
            probe.kind = k;
            std::string name = EEG::kindName(k);
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) { return char(std::toupper(ch)); });
            text += (text.empty() ? "" : " · ") + name + jst::fmt::format(" {:g}", rowSpan(probe));
        }
        return text + " µV/row";
    }
    std::string filterLabel() const {
        if (filter == "raw") {
            return "unfiltered";
        }
        auto band = [&](const EEG::FilterSpec &f) {
            auto e = EEG::effective(f, rate);
            if (e.highpassHz && e.lowpassHz) return jst::fmt::format("{:g}–{:g} Hz", e.highpassHz, e.lowpassHz);
            if (e.highpassHz) return jst::fmt::format("HP {:g} Hz", e.highpassHz);
            if (e.lowpassHz) return jst::fmt::format("LP {:g} Hz", e.lowpassHz);
            return std::string("no band filter");
        };
        auto custom = customFilter();
        std::string text = filter == "sleep" ? "Sleep " : filter == "erp" ? "ERP " : filter == "mi" ? "Motor imagery " : "";
        text += band(EEG::presetFilter(filter, EEG::Kind::EEG, custom));
        if (filter == "sleep" && std::any_of(rows.begin(), rows.end(), [](auto &r) { return r.kind == EEG::Kind::EMG; })) {
            text += ", EMG " + band(EEG::presetFilter(filter, EEG::Kind::EMG, custom));
        }
        if (auto n = EEG::effective(custom, rate).notchHz) {
            text += jst::fmt::format(" · notch {:g}", n);
        }
        return text;
    }
    // Derive, pad and filter each row once per window or settings change; hover reuses it.
    void prepareRows(U64 first, U64 valid, U64 stride) {
        if (cachedSettings == settings && cachedFirst == first && cachedValid == valid && shown.size() == rows.size()) {
            return;
        }
        rowFilters.clear();
        size_t pad = 0;
        for (const auto &row : rows) {
            rowFilters.push_back(EEG::presetFilter(filter, row.kind, customFilter()));
            pad = std::max(pad, EEG::settlingSamples(rowFilters.back(), rate));
        }
        U64 left = 0, right = 0;
        std::vector<float> before, after;
        if (reader && pad) {
            left = std::min<U64>(pad, first);
            right = std::min<U64>(pad, frames - std::min(frames, first + valid));
            try {
                before.resize(left * names.size());
                after.resize(right * names.size());
                if (left) reader->read(first - left, left, before.data());
                if (right) reader->read(first + valid, right, after.data());
            } catch (const std::exception &e) {
                JST_WARN("[EEG] Filtering without context: {}", e.what());
                reader.reset();
                left = right = 0;
            }
        }
        const auto *window = input.data<F32>();
        auto sample = [&](size_t c, size_t j) -> float {
            return j < left ? before[c * left + j]
                   : j < left + valid ? window[c * stride + j - left]
                                      : after[c * right + j - left - valid];
        };
        std::vector<double> average;
        if (std::any_of(rows.begin(), rows.end(), [](const Row &r) { return r.minusAverage; }) && !averaged.empty()) {
            average.assign(left + valid + right, 0.0);
            for (size_t j = 0; j < average.size(); ++j) {
                double sum = 0;
                for (size_t c : averaged) sum += sample(c, j);
                average[j] = sum / double(averaged.size());
            }
        }
        shown.assign(rows.size(), {});
        raw.assign(rows.size(), {});
        for (size_t r = 0; r < rows.size(); ++r) {
            std::vector<double> x(left + valid + right);
            double previous = 0;
            for (size_t j = 0; j < x.size(); ++j) {
                double sum = 0;
                for (auto [c, weight] : rows[r].terms) {
                    sum += weight * sample(c, j);
                }
                if (rows[r].minusAverage && !average.empty()) {
                    sum -= average[j];
                }
                // Hold the last finite value across gaps so they do not ring through the filter.
                x[j] = std::isfinite(sum) ? (previous = sum) : previous;
            }
            raw[r].resize(valid);
            for (size_t j = 0; j < valid; ++j) {
                raw[r][j] = float(x[left + j]);
            }
            if (rowFilters[r].active()) {
                EEG::filtfilt(EEG::design(rowFilters[r], rate), x, pad - left, pad - right);
            }
            shown[r].resize(valid);
            for (size_t j = 0; j < valid; ++j) {
                shown[r][j] = float(x[left + j]);
            }
        }
        cachedSettings = settings;
        cachedFirst = first;
        cachedValid = valid;
    }

    void filterEvents() {
        eventShown = EEG::markerFilter(events, eventTypes, eventDescriptions, eventNames);
    }
    // An event applies to the view if it is shown, global, or on a channel in some row.
    bool eventApplies(size_t i) const {
        if (!eventShown[i]) {
            return false;
        }
        if (!eventChannels[i]) {
            return true;
        }
        for (const auto &row : rows) {
            for (auto [c, w] : row.terms) {
                if (c == eventChannels[i] - 1) {
                    return true;
                }
            }
        }
        return false;
    }
    std::string eventText(size_t i) const {
        if (eventTypes[i] == "New Segment") {
            return "Segment";
        }
        return eventDescriptions[i].empty() ? eventTypes[i] : eventDescriptions[i];
    }
    // Ask the source to move the window; it applies the request as a "Seek to" edit.
    void requestSeek(double seconds) {
        if (seekKey.empty() || !environment()) {
            return;
        }
        const U64 serial = std::chrono::steady_clock::now().time_since_epoch().count();
        if (environment()->set(seekKey, Parser::Map{{"seconds", F64(std::max(0.0, seconds))},
                                                     {"serial", serial}}) == Result::SUCCESS) {
            NotifyPendingCompute();
        }
    }
    // Jump so the next/previous shown event sits 20% into the window, leaving a baseline.
    void jumpToEvent(bool forward) {
        const U64 first = attribute<U64>(input, "eegFirstFrame"), stride = input.shape()[1];
        const double anchor = first + 0.2 * stride;
        std::optional<U64> target;
        for (size_t i = 0; i < positions.size(); ++i) {
            if (!eventApplies(i) || eventTypes[i] == "New Segment") {
                continue;
            }
            const double p = double(positions[i]);
            if (forward && p > anchor + 0.5 && (!target || positions[i] < *target)) {
                target = positions[i];
            }
            if (!forward && p < anchor - 0.5 && (!target || positions[i] > *target)) {
                target = positions[i];
            }
        }
        if (target) {
            requestSeek((double(*target) - 0.2 * stride) / rate);
        }
    }

    // Centre the next/previous group of spindle candidates or slow waves in the window.
    void jumpInTrack(EventTrack &track, bool shown, bool forward) {
        if (!shown || !eventsCollected) {
            return;
        }
        const U64 first = attribute<U64>(input, "eegFirstFrame"), stride = input.shape()[1];
        if (auto next = EEG::stepSpindleGroup(track.groups, track.current, first, stride, forward)) {
            track.current = next;
            requestSeek((track.groups[*next].centre() - 0.5 * double(stride)) / rate);
        }
    }

    // N/P: events; Shift+N/P: spindle candidates; Alt+N/P: slow oscillations. A/X accept/reject the
    // spindle or slow wave last stepped to and move on to the next unreviewed one; U clears the
    // decision; E exports the accepted events as markers. After dragging across a missed event on its
    // row, S adds it as a spindle and W as a slow wave; Esc drops the selection; Delete or Backspace
    // removes the added event under the pointer. Left/Right and PageUp/PageDown: one window (one epoch
    // when paging). Home/End: first and last page.
    void handleKey(KeyCode key, const KeyModifiers &mods) {
        const U64 first = attribute<U64>(input, "eegFirstFrame"), stride = input.shape()[1];
        auto step = [&](bool forward) {
            if (mods.alt) {
                reviewingWaves = true;
                jumpInTrack(waveTrack, showSlowWaves(), forward);
            } else if (mods.shift) {
                reviewingWaves = false;
                jumpInTrack(spindleTrack, showSpindles(), forward);
            } else {
                jumpToEvent(forward);
            }
        };
        if (display == "ersp") {
            if (key == KeyCode::E) exportTfr();
            if (key == KeyCode::Escape && tfrExpanded >= 0) {
                tfrExpanded = -1;
                redraw = true;
            }
            return;
        }
        if (display == "epochs") {
            if (key == KeyCode::E) exportEpochs();
            if (key == KeyCode::Escape && epochExpanded >= 0) {
                epochExpanded = -1;
                redraw = true;
            }
            return;
        }
        if (display == "summary") {
            if (key == KeyCode::E) {
                if (summaryPage == "waveforms") exportAverages();
                else exportSummary();
            }
            return;
        }
        switch (key) {
        case KeyCode::N: step(true); break;
        case KeyCode::P: step(false); break;
        case KeyCode::A: decide(EEG::Verdict::Accepted); break;
        case KeyCode::X: decide(EEG::Verdict::Rejected); break;
        case KeyCode::U: decide(EEG::Verdict::Unreviewed); break;
        case KeyCode::E: exportReview(); break;
        case KeyCode::S: addSelection(false); break;
        case KeyCode::W: addSelection(true); break;
        case KeyCode::Escape:
            if (selection) {
                selection.reset();
                redraw = true;
            }
            break;
        case KeyCode::Delete:
        case KeyCode::Backspace: removeHovered(); break;
        case KeyCode::RightArrow:
        case KeyCode::PageDown:
            if (first + stride < frames) requestSeek(double(first + stride) / rate);
            break;
        case KeyCode::LeftArrow:
        case KeyCode::PageUp: requestSeek(double(first > stride ? first - stride : 0) / rate); break;
        case KeyCode::Home: requestSeek(0); break;
        case KeyCode::End: requestSeek(double((frames - 1) / stride * stride) / rate); break;
        default: break;
        }
    }
    std::string clockAt(double frame) const {
        return clockStart ? EEG::clockText(*clockStart + frame / rate) : "";
    }

    // Spans behind the traces, then onset lines and labels in two collision-free lanes.
    void drawEventSpans(U64 first, U64 valid, U64 stride) {
        auto ctx = context.get();
        for (size_t i = 0; i < positions.size(); ++i) {
            if (lengths[i] <= 1 || !eventApplies(i) || positions[i] >= first + valid ||
                positions[i] + lengths[i] <= first) {
                continue;
            }
            const auto &c = eventColors[i];
            const double x0 = left + double(std::max(first, positions[i]) - first) * (right - left) / stride;
            const double x1 =
                left + double(std::min(first + valid, positions[i] + lengths[i]) - first) * (right - left) / stride;
            ctx->fillColor(c.r, c.g, c.b, 0.10);
            ctx->fillRect(x0, top, x1 - x0, bottom - top);
            ctx->fillColor(c.r, c.g, c.b, 0.85);
            ctx->fillRect(x0, top - 3, x1 - x0, 3);
        }
    }
    void drawEventMarks(U64 first, U64 valid, U64 stride) {
        auto ctx = context.get();
        std::array<double, 2> laneEnd{-1e9, -1e9};
        for (size_t i = 0; i < positions.size(); ++i) {
            if (!eventApplies(i) || positions[i] >= first + valid || positions[i] + lengths[i] <= first) {
                continue;
            }
            const auto &c = eventColors[i];
            const bool onset = positions[i] >= first;
            const double x = left + double(std::max(first, positions[i]) - first) * (right - left) / stride;
            if (onset) {
                ctx->strokeColor(c.r, c.g, c.b, .8);
                line(ctx, x, top - 3, x, bottom);
                ctx->stroke();
            }
            const auto text = onset ? eventText(i) : "◂ " + eventText(i);
            const double w = ctx->textWidth(text, true);
            const double lx = std::min(x + 3., right - w);
            for (size_t lane = 0; lane < laneEnd.size(); ++lane) {
                if (lx >= laneEnd[lane] + 6) {
                    ctx->fillColor(c.r, c.g, c.b, 1);
                    ctx->text(lx, top - 24 + 14 * lane, text, true);
                    laneEnd[lane] = lx + w;
                    break;
                }
            }
        }
    }
    // On a waterfall time runs bottom (older) to top; mark onsets across [x0, x1] in [y0, y1].
    void drawWaterfallEvents(U64 first, U64 valid, U64 stride, int x0, int x1, int y0, int y1, bool labels) {
        auto ctx = context.get();
        double labelY = -1e9, labelLeft = x1; // labels at the same height continue leftwards
        for (size_t i = 0; i < positions.size(); ++i) {
            if (!eventApplies(i) || positions[i] >= first + valid || positions[i] + lengths[i] <= first) {
                continue;
            }
            const auto &c = eventColors[i];
            auto y = [&](U64 frame) { return y1 - double(frame - first) * (y1 - y0) / stride; };
            if (lengths[i] > 1) {
                const double ya = y(std::min(first + valid, positions[i] + lengths[i])), yb = y(std::max(first, positions[i]));
                ctx->fillColor(c.r, c.g, c.b, .85);
                ctx->fillRect(x0 - (labels ? 7 : 3), ya, labels ? 4 : 2, yb - ya);
            }
            if (positions[i] < first) {
                continue;
            }
            // A solid band with a dark edge stays visible on any colour-map value.
            ctx->fillColor(0.03, 0.05, 0.06, .8);
            ctx->fillRect(x0, y(positions[i]) + 1, x1 - x0, 1);
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(x0, y(positions[i]) - 1, x1 - x0, 2);
            if (labels) {
                const auto text = eventText(i);
                const double w = ctx->textWidth(text, true), ly = y(positions[i]);
                const double end = std::abs(ly - labelY) < 15 ? labelLeft - 4 : x1;
                ctx->fillColor(0.055, 0.085, 0.105, .75);
                ctx->fillRect(end - w - 8, ly - 15, w + 6, 14);
                ctx->fillColor(c.r, c.g, c.b, 1);
                ctx->text(end - w - 5, ly - 4, text, true);
                labelY = ly;
                labelLeft = end - w - 8;
            }
        }
    }
    int gridColumns() const { return static_cast<int>(std::ceil(std::sqrt(names.size()))); }
    int gridRows() const { return (names.size() + gridColumns() - 1) / gridColumns(); }
    void clickWaterfall(double x, double y) {
        if (!allChannels || x < left || x >= right || y < top || y >= bottom) {
            return;
        }
        int index = int((y - top) * gridRows() / (bottom - top)) * gridColumns() +
                    int((x - left) * gridColumns() / (right - left));
        if (expanded >= 0) {
            expanded = -1;
        } else if (index < int(names.size())) {
            expanded = index;
        }
        redraw = true;
    }

    Result define() override {
        JST_CHECK(defineTaint(Module::Taint::SURFACE));
        return defineInterfaceInput("signal");
    }
    Result validate() override {
        for (double span : {candidate()->spanUV, candidate()->eogSpanUV, candidate()->emgSpanUV}) {
            if (!std::isfinite(span) || span <= 0) {
                JST_ERROR("[EEG] Row spans must be positive voltages.");
                return Result::ERROR;
            }
        }
        const auto &c = *candidate();
        if (c.display != "traces" && c.display != "waterfall" && c.display != "psd" && c.display != "summary" &&
            c.display != "epochs" && c.display != "ersp") {
            JST_ERROR("[EEG] Display must be traces, waterfall, psd, summary, epochs or ersp.");
            return Result::ERROR;
        }
        for (double v : {c.erspStart, c.erspEnd, c.erspBaselineStart, c.erspBaselineEnd, c.freqMinHz, c.freqMaxHz,
                         c.cyclesPerHz}) {
            if (!std::isfinite(v)) {
                JST_ERROR("[EEG] Time-frequency settings must be finite numbers.");
                return Result::ERROR;
            }
        }
        if (c.erspEnd <= c.erspStart || c.erspEnd - c.erspStart > 60 || c.erspBaselineEnd < c.erspBaselineStart) {
            JST_ERROR("[EEG] The time-frequency epoch must end after it starts and last at most 60 s, and its baseline "
                      "must end at or after its start.");
            return Result::ERROR;
        }
        if (c.freqMinHz <= 0 || c.freqMaxHz < c.freqMinHz || c.freqMaxHz - c.freqMinHz > 200 || c.cyclesPerHz <= 0 ||
            c.cyclesPerHz > 5) {
            JST_ERROR("[EEG] Wavelet frequencies must be positive, span at most 200 Hz, and use 0 to 5 cycles per Hz.");
            return Result::ERROR;
        }
        for (double v : {c.epochStart, c.epochEnd, c.baselineStart, c.baselineEnd, c.rejectUV}) {
            if (!std::isfinite(v)) {
                JST_ERROR("[EEG] Epoch settings must be finite numbers.");
                return Result::ERROR;
            }
        }
        if (c.epochEnd <= c.epochStart || c.epochEnd - c.epochStart > 60) {
            JST_ERROR("[EEG] The epoch must end after it starts, and last at most 60 s.");
            return Result::ERROR;
        }
        if (c.baselineEnd < c.baselineStart || c.rejectUV < 0) {
            JST_ERROR("[EEG] The baseline must end at or after its start, and Reject above must not be negative.");
            return Result::ERROR;
        }
        if (!std::isfinite(c.maxHz) || c.maxHz <= 0) {
            JST_ERROR("[EEG] Max frequency must be positive.");
            return Result::ERROR;
        }
        if (!std::isfinite(c.highpassHz) || !std::isfinite(c.lowpassHz) || c.highpassHz < 0 ||
            c.lowpassHz < 0 || (c.highpassHz > 0 && c.lowpassHz > 0 && c.highpassHz >= c.lowpassHz)) {
            JST_ERROR("[EEG] Filter cutoffs must be nonnegative, with high-pass below low-pass.");
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }
    Result create() override {
        input = inputs().at("signal").tensor;
        try {
            if (input.rank() != 2 || !input.contiguous() || input.dtype() != DataType::F32) {
                throw std::runtime_error("Expected contiguous F32 [channel, sample] data.");
            }
            rate = attribute<F64>(input, "eegRateHz");
            frames = attribute<U64>(input, "eegFrames");
            names = labelList(input, "eegChannels");
            positions = attribute<std::vector<U64>>(input, "eegMarkerFrames");
            lengths = attribute<std::vector<U64>>(input, "eegMarkerLengths");
            eventChannels = attribute<std::vector<U64>>(input, "eegMarkerChannels");
            eventNames = labelList(input, "eegMarkerLabels");
            eventTypes = labelList(input, "eegMarkerTypes");
            eventDescriptions = labelList(input, "eegMarkerDescriptions");
            seekKey = attribute<std::string>(input, "eegSeekKey");
            if (auto date = optionalAttribute<std::string>(input, "eegClockDate")) {
                EEG::ClockDate parsed;
                auto frame = optionalAttribute<U64>(input, "eegClockFrame");
                if (frame && EEG::parseMarkerDate(*date, parsed)) {
                    clockStart = parsed.secondsOfDay - double(*frame) / rate;
                }
            }
            if (names.size() != input.shape()[0] || !frames || !std::isfinite(rate) || rate <= 0 ||
                positions.size() != lengths.size() || positions.size() != eventChannels.size() ||
                positions.size() != eventNames.size() || positions.size() != eventTypes.size() ||
                positions.size() != eventDescriptions.size()) {
                throw std::runtime_error("Inconsistent EEG tensor metadata.");
            }
            // A preset with no channel list yet (e.g. a template) starts from its expansion.
            buildRows(montage != "custom" && EEG::trim(channels).empty() ? EEG::presetMontage(montage, names) : channels);
            eventColors = EEG::markerColors(eventTypes, eventDescriptions);
            // Stage markers take fixed stage colours, so the epoch shading matches the hypnogram.
            eventStages.clear();
            for (size_t i = 0; i < positions.size(); ++i) {
                eventStages.push_back(EEG::sleepStage(eventTypes[i], eventDescriptions[i]));
                if (eventStages[i] != EEG::Stage::None) {
                    eventColors[i] = EEG::stageColor(eventStages[i]);
                }
            }
            stageSpans = EEG::stageSpans(eventStages, positions, lengths, frames, U64(std::llround(30 * rate)));
            filterEvents();
            attribute<U64>(input, "eegFirstFrame");
            attribute<U64>(input, "eegValidFrames");
        } catch (const std::exception &e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        try {
            sourcePath = attribute<std::string>(input, "eegSourcePath");
            if (auto error = review.load(EEG::reviewFile(sourcePath)); !error.empty()) {
                reviewError = "Review not loaded: " + error;
            }
            reader = std::make_unique<eeg::Recording>(sourcePath);
            if (reader->frames != frames || reader->channels.size() != names.size()) {
                reader.reset();
            }
        } catch (const std::exception &e) {
            JST_WARN("[EEG] Display filters will reflect at window edges: {}", e.what());
            reader.reset();
        }
        return Result::SUCCESS;
    }
    Result reconfigure() override {
        const auto &next = *candidate();
        std::string expression = next.channels;
        // Choosing a preset writes its expression into Channels; editing Channels afterwards
        // turns the montage back to Custom. Both go through the block so the UI shows them.
        if (next.montage != montage && next.montage != "custom") {
            expression = EEG::presetMontage(next.montage, names);
            if (expression.empty()) {
                JST_ERROR("[EEG] This recording has none of the electrodes in that montage preset.");
                return Result::ERROR;
            }
            if (expression != next.channels && configChangeEnabled("channels")) {
                requestConfigChange({{"channels", expression}});
            }
        } else if (next.channels != channels && next.montage != "custom" &&
                   next.channels != EEG::presetMontage(next.montage, names) && configChangeEnabled("montage")) {
            requestConfigChange({{"montage", std::string("custom")}});
        }
        try {
            buildRows(expression);
        } catch (const std::exception &e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        montage = next.montage;
        eogSpanUV = next.eogSpanUV;
        emgSpanUV = next.emgSpanUV;
        negativeUp = next.negativeUp;
        channels = candidate()->channels;
        spanUV = candidate()->spanUV;
        center = candidate()->center;
        filter = candidate()->filter;
        highpassHz = candidate()->highpassHz;
        lowpassHz = candidate()->lowpassHz;
        notch = candidate()->notch;
        events = candidate()->events;
        filterEvents();
        ++settings;
        if (display != candidate()->display || allChannels != candidate()->allChannels) {
            expanded = -1;
        }
        allChannels = candidate()->allChannels;
        display = candidate()->display;
        maxHz = candidate()->maxHz;
        overview = candidate()->overview;
        hypnogram = candidate()->hypnogram;
        spindles = candidate()->spindles;
        slowWaves = candidate()->slowWaves;
        summaryEvents = candidate()->summaryEvents;
        summaryStage = candidate()->summaryStage;
        summaryPage = candidate()->summaryPage;
        epochEvents = candidate()->epochEvents;
        epochStart = candidate()->epochStart;
        epochEnd = candidate()->epochEnd;
        baselineStart = candidate()->baselineStart;
        baselineEnd = candidate()->baselineEnd;
        rejectUV = candidate()->rejectUV;
        if (epochPage != candidate()->epochPage) epochExpanded = -1;
        epochPage = candidate()->epochPage;
        erspStart = candidate()->erspStart;
        erspEnd = candidate()->erspEnd;
        erspBaselineStart = candidate()->erspBaselineStart;
        erspBaselineEnd = candidate()->erspBaselineEnd;
        freqMinHz = candidate()->freqMinHz;
        freqMaxHz = candidate()->freqMaxHz;
        cyclesPerHz = candidate()->cyclesPerHz;
        erspScale = candidate()->erspScale;
        erspPage = candidate()->erspPage;
        estimator = candidate()->estimator;
        scale = candidate()->scale;
        bandGuides = candidate()->bandGuides;
        redraw = true;
        return Result::SUCCESS;
    }
    Result presentInitialize() override {
        if (!render() || texture) {
            return Result::SUCCESS;
        }
        auto &window = render();
        pixels.assign(maxPixelWidth * maxPixelHeight * 4, 0);
        try {
            applySize();
        } catch (const std::exception& e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        {
            Render::Texture::Config config;
            config.size = {maxPixelWidth, maxPixelHeight};
            config.buffer = pixels.data();
            JST_CHECK(window->build(texture, config));
            JST_CHECK(window->bind(texture));
        }
        {
            Render::Components::Image::Config config;
            config.texture = texture;
            config.sourceAlpha = Render::Components::Image::SourceAlpha::PREMULTIPLIED;
            JST_CHECK(window->build(imageComponent, config));
            JST_CHECK(window->bind(imageComponent));
        }
        {
            Render::Texture::Config config;
            config.size = framebufferSize;
            JST_CHECK(window->build(framebufferTexture, config));
        }
        {
            Render::Surface::Config config;
            config.framebuffer = framebufferTexture;
            config.multisampled = false;
            config.retained = true;
            config.clearColor = {.055f, .085f, .105f, 1.f};
            JST_CHECK(imageComponent->surface(config));
            JST_CHECK(window->build(renderSurface, config));
            JST_CHECK(window->bind(renderSurface));
        }
        return surfaceCreateManifest({.id = "default", .size = framebufferSize, .surface = framebufferTexture});
    }
    // Lays the view out for the current framebuffer size and display scale, keeping text at its
    // usual size in points, and recreates the canvas over the matching region of `pixels`.
    void applySize() {
        const double fx = double(std::max<U64>(framebufferSize.x, 16)), fy = double(std::max<U64>(framebufferSize.y, 16));
        double scale = surfaceScale > 0 && std::isfinite(surfaceScale) ? surfaceScale : 1.0;
        scale = std::min({scale, fx / minWidth, fy / minHeight});
        width = int(fx / scale);
        height = int(fy / scale);
        right = width - rightMargin;
        bottom = height - bottomMargin;
        const double fit = std::min({1.0, double(maxPixelWidth) / fx, double(maxPixelHeight) / fy});
        pixelWidth = std::clamp(int(fx * fit), 1, int(maxPixelWidth));
        pixelHeight = std::clamp(int(fy * fit), 1, int(maxPixelHeight));
        pixelScale = scale * fit;
        context.reset();
        context = std::make_unique<EEG::Canvas>(pixels.data(), pixelWidth, pixelHeight, int(maxPixelWidth * 4), pixelScale);
        overviewImageDone = SIZE_MAX;
        redraw = true;
    }
    Result destroy() override {
        overviewJob.reset(); // stops and joins the worker
        eventJob.reset();
        windowJob.reset();
        epochJob.reset();
        tfrJob.reset();
        if (render()) {
            if (renderSurface) JST_CHECK(render()->unbind(renderSurface));
            if (imageComponent) JST_CHECK(render()->unbind(imageComponent));
            if (texture) JST_CHECK(render()->unbind(texture));
        }
        renderSurface.reset();
        imageComponent.reset();
        framebufferTexture.reset();
        texture.reset();
        return Result::SUCCESS;
    }
    Result computeSubmit() override {
        redraw = true;
        return Result::SUCCESS;
    }
    Result presentSubmit() override {
        if (!texture) {
            return Result::SUCCESS;
        }
        bool resized = false;
        for (const auto &event : surfaceConsumeSurfaceEvents()) {
            if (event.type != SurfaceEventType::Resize || event.size.x == 0 || event.size.y == 0) {
                continue;
            }
            if (event.size != framebufferSize || std::abs(event.scale - surfaceScale) > 1e-6f) {
                framebufferSize = event.size;
                surfaceScale = event.scale;
                resized = true;
            }
        }
        if (resized) {
            renderSurface->size(framebufferSize);
            JST_CHECK(surfaceUpdateManifestSize("default", framebufferSize));
            try {
                applySize();
            } catch (const std::exception &e) {
                JST_ERROR("[EEG] {}", e.what());
                return Result::ERROR;
            }
        }
        for (const auto &event : surfaceConsumeInputEvents()) {
            if (auto key = std::get_if<KeyEvent>(&event); key && key->type == KeyEventType::Press) {
                handleKey(key->key, key->modifiers);
            }
            if (auto click = SurfaceMouseEvent(event); click && click->type == MouseEventType::Click &&
                                                       click->button == MouseButton::Left) {
                const double x = click->position.x * width, y = click->position.y * height;
                if (display == "waterfall") {
                    clickWaterfall(x, y);
                } else if (display == "epochs") {
                    clickEpochs(x, y);
                } else if (display == "ersp") {
                    clickTfr(x, y);
                } else if (overStrips(x, y)) {
                    // Centre the window on the clicked time (paging then snaps to its epoch).
                    const double t = (x - left) / (right - left) * double(frames) / rate;
                    requestSeek(t - double(input.shape()[1]) / rate / 2);
                } else {
                    startSelection(x, y);
                }
            }
            if (auto mouse = SurfaceMouseEvent(event); mouse && mouse->type != MouseEventType::Click) {
                dragSelection(*mouse);
            }
            if (auto mouse = SurfaceMouseEvent(event); mouse && display != "waterfall") {
                mouseX = mouse->type == MouseEventType::Leave ? -1 : mouse->position.x * width;
                mouseY = mouse->position.y * height;
                redraw = true;
            }
        }
        if (showOverview() && overviewJob && overviewJob->done() != overviewImageDone) {
            redraw = true; // new overview columns arrived
        }
        if (windowJob || epochJob || tfrJob) {
            redraw = true; // summary averages, epochs or wavelets being computed
        }
        if (showEvents() && eventJob && !eventsCollected &&
            (eventJob->finished() || int(100 * eventJob->progress()) != eventPercent)) {
            redraw = true; // spindle / slow-wave search progressed or finished
        }
        if (!redraw) {
            return Result::SUCCESS;
        }
        try {
            draw();
        } catch (const std::exception &e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        redraw = false;
        context->flush();
        JST_CHECK(texture->fillRow(0, U64(pixelHeight)));
        // Map the drawn region of the texture exactly onto the surface.
        const F32 fx = F32(framebufferSize.x), fy = F32(framebufferSize.y);
        JST_CHECK(imageComponent->update({fx, fy}, {0, 0},
                                         {0, 0, F32(maxPixelWidth) * fx / F32(pixelWidth),
                                          F32(maxPixelHeight) * fy / F32(pixelHeight)},
                                         0, 1));
        JST_CHECK(imageComponent->present());
        renderSurface->invalidate();
        return Result::SUCCESS;
    }

    // Band edges as faint lines across [y0, y1]; Greek labels centred on each band at labelY.
    void drawBandGuides(double x0, double x1, double y0, double y1, double topHz, double alpha, double labelY) {
        auto ctx = context.get();
        auto x = [&](double hz) { return x0 + (x1 - x0) * hz / topHz; };
        ctx->fillColor(1, 1, 1, alpha);
        for (double edge : EEG::bandEdges()) {
            if (edge < topHz) {
                ctx->fillRect(std::round(x(edge)), y0, 1, y1 - y0);
            }
        }
        if (labelY < 0) {
            return;
        }
        ctx->fillColor(.85, .90, .92, .95);
        for (const auto &band : EEG::bands()) {
            if (band.lo >= topHz) {
                continue;
            }
            const double centre = band.symbol == std::string("σ") ? 13.5 : (band.lo + std::min(band.hi, topHz)) / 2;
            const double w = context->textWidth(band.symbol, true);
            ctx->text(x(centre) - w / 2, labelY, band.symbol, true);
        }
    }

    // Averaged (Welch) power spectra of each displayed row over the window, raw (unfiltered).
    void drawPsd(U64 first, U64 valid, U64 stride) {
        auto ctx = context.get();
        prepareRows(first, valid, stride);
        const double topHz = std::min(maxHz, rate / 2);
        const int px0 = left, px1 = right - 150, py0 = top, py1 = bottom;
        const size_t n = valid >= 8 ? std::min(std::bit_ceil(size_t(std::max(8.0, 2 * rate))), std::bit_floor(size_t(valid))) : 0;
        std::vector<std::vector<double>> db(rows.size());
        double lo = INFINITY, hi = -INFINITY;
        const double binHz = n ? rate / n : 1;
        for (size_t r = 0; r < rows.size() && n; ++r) {
            auto psd = EEG::welch(raw[r].data(), valid, n, rate);
            for (size_t k = 0; k < psd.size() && k * binHz <= topHz; ++k) {
                db[r].push_back(10 * std::log10(std::max(psd[k], 1e-12)));
                if (k * binHz >= 0.5) {
                    lo = std::min(lo, db[r].back());
                    hi = std::max(hi, db[r].back());
                }
            }
        }
        ctx->fillColor(.85, .90, .92, 1);
        if (!n || !std::isfinite(lo)) {
            label(ctx, left, top + 20, "Too few samples for a spectrum");
            return;
        }
        label(ctx, 430, 25,
              jst::fmt::format("PSD · Welch, {:.2f} s Hann segments, 50% overlap · raw", n / rate));
        lo = std::floor(lo / 10) * 10;
        hi = std::max(lo + 20, std::ceil(hi / 10) * 10);
        auto fx = [&](double hz) { return px0 + (px1 - px0) * hz / topHz; };
        auto fy = [&](double level) { return py1 - (py1 - py0) * (level - lo) / (hi - lo); };
        if (bandGuides) {
            for (size_t b = 0; b < EEG::bands().size(); b += 2) {
                const auto &band = EEG::bands()[b];
                if (band.lo < topHz) {
                    ctx->fillColor(1, 1, 1, .035);
                    ctx->fillRect(fx(band.lo), py0, fx(std::min(band.hi, topHz)) - fx(band.lo), py1 - py0);
                }
            }
            drawBandGuides(px0, px1, py0, py1, topHz, .22, py0 - 8);
        }
        ctx->strokeColor(.18, .25, .28, 1);
        for (double level = lo; level <= hi + 1e-9; level += 10) {
            line(ctx, px0, fy(level), px1, fy(level));
        }
        const double step = topHz <= 30 ? 5 : topHz <= 60 ? 10 : 20;
        for (double hz = 0; hz <= topHz + 1e-9; hz += step) {
            line(ctx, fx(hz), py0, fx(hz), py1);
        }
        ctx->stroke();
        ctx->fillColor(.85, .90, .92, 1);
        for (double level = lo; level <= hi + 1e-9; level += 10) {
            label(ctx, 12, fy(level) + 6, jst::fmt::format("{:g}", level));
        }
        for (double hz = 0; hz <= topHz + 1e-9; hz += step) {
            label(ctx, fx(hz) - 8, py1 + 28, jst::fmt::format("{:g}", hz));
        }
        label(ctx, px0, py1 + 52, "Frequency (Hz)");
        label(ctx, 12, top - 22 + 0, "dB re 1 µV²/Hz");
        ctx->save();
        ctx->clip(px0, py0, px1 - px0, py1 - py0);
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto &c = EEG::seriesPalette()[r % EEG::seriesPalette().size()];
            ctx->strokeColor(c.r, c.g, c.b, .95);
            for (size_t k = 0; k < db[r].size(); ++k) {
                k ? ctx->lineTo(fx(k * binHz), fy(db[r][k])) : ctx->moveTo(fx(0), fy(db[r][0]));
            }
            ctx->stroke();
        }
        ctx->restore();
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto &c = EEG::seriesPalette()[r % EEG::seriesPalette().size()];
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(px1 + 18, py0 + 6 + 22 * r, 14, 3);
            label(ctx, px1 + 38, py0 + 14 + 22 * r, rows[r].label);
        }
        if (mouseX >= px0 && mouseX < px1 && mouseY >= py0 && mouseY < py1) {
            const size_t k = std::min<size_t>(std::lround((mouseX - px0) / (px1 - px0) * topHz / binHz),
                                              db.front().size() - 1);
            size_t best = 0;
            for (size_t r = 1; r < rows.size(); ++r) {
                if (std::abs(fy(db[r][k]) - mouseY) < std::abs(fy(db[best][k]) - mouseY)) best = r;
            }
            ctx->strokeColor(.78, .82, .85, .7);
            line(ctx, fx(k * binHz), py0, fx(k * binHz), py1);
            ctx->stroke();
            ctx->fillColor(.85, .90, .92, 1);
            label(ctx, 960, 25, jst::fmt::format("{}  {:.2f} Hz  {:.1f} dB", rows[best].label, k * binHz, db[best][k]));
        }
    }

    void drawWaterfall(U64 first, U64 valid, U64 stride) {
        auto ctx = context.get();
        const bool grid = allChannels && expanded < 0;
        const size_t channel = expanded >= 0 ? size_t(expanded) : selected.front();
        label(ctx, 510, 25,
              grid ? "All channels · click to expand"
                   : names[channel] + (allChannels ? " · click to return" : " · spectral power"));
        // Fixed colour limits keep power comparable while seeking and changing channels.
        const bool relative = scale == "relative";
        const double lo = relative ? -10 : -20, hi = relative ? 10 : 40;
        for (int i = 0; i < 100; ++i) {
            const auto c = waterfallColor(i / 99., relative);
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(776 + i, 12, 1, 12);
        }
        ctx->fillColor(.85, .90, .92, 1);
        label(ctx, 884, 25, relative ? "−10 to +10 dB re median spectrum" : "−20 to +40 dB re 1 µV²/Hz");
        if (valid < 8) {
            label(ctx, left, top, "Too few samples for a spectrum");
            return;
        }
        size_t target = std::bit_ceil(size_t(std::clamp(rate, 8., 8192.)));
        size_t n = std::min(target, std::bit_floor(size_t(valid)));
        const auto method = EEG::RowEstimator::parse(estimator);
        if (!rowEstimator || cachedN != n || cachedMethod != method) {
            rowEstimator = std::make_unique<EEG::RowEstimator>(method, n);
        }
        const double topHz = std::min(maxHz, rate / 2), binHz = rowEstimator->binHz(rate);
        const size_t bins = std::min(rowEstimator->bins(), 1 + size_t(std::floor(topHz / binHz + .5)));
        const size_t count = names.size();
        // Anchor FFTs to recording frames, so overlapping playback windows share exact rows.
        const size_t maxRows = std::clamp<size_t>((4u << 20) / (bins * count), 1, bottom - top);
        const U64 hop = std::max<U64>(n / 8, stride / maxRows + 1);
        // Rows are centred on their segments. Read half a segment of recording beyond each edge
        // so the first and last moments of the window get their own spectra rather than a
        // stretched copy of the nearest row; only the recording's own ends are clamped.
        U64 before = 0, after = 0;
        if (reader) {
            before = std::min<U64>(n / 2, first);
            after = std::min<U64>(n / 2, frames - std::min(frames, first + valid));
            try {
                if (before) {
                    contextBefore.resize(before * count);
                    reader->read(first - before, before, contextBefore.data());
                }
                if (after) {
                    contextAfter.resize(after * count);
                    reader->read(first + valid, after, contextAfter.data());
                }
            } catch (const std::exception &e) {
                JST_WARN("[EEG] Waterfall without context: {}", e.what());
                reader.reset();
                before = after = 0;
            }
        }
        const U64 base = first - before, span = before + valid + after;
        const U64 end = base + span - std::min<U64>(n, span);
        std::vector<U64> starts;
        for (U64 t = base + (hop - base % hop) % hop; t <= end; t += hop) {
            starts.push_back(t);
        }
        if (starts.empty()) {
            starts.push_back(base);
        }
        std::vector<float> segment(n);
        // Rows are laid out by estimator, FFT size and bin count; any change invalidates them.
        if (cachedN != n || cachedBins != bins || cachedMethod != method) {
            spectra.clear();
        }
        cachedN = n;
        cachedBins = bins;
        cachedMethod = method;
        std::erase_if(spectra, [&](const auto &entry) {
            return !std::binary_search(starts.begin(), starts.end(), entry.first);
        });
        std::vector<const float *> levels;
        for (U64 t : starts) {
            auto [row, fresh] = spectra.try_emplace(t);
            if (fresh) {
                row->second.assign(count * bins, NAN); // NaN marks a missing spectrum.
                for (size_t c = 0; c < count; ++c) {
                    const float *data = input.data<F32>() + c * stride;
                    if (t < first || t + n > first + valid) { // segment extends into the context
                        for (size_t j = 0; j < n; ++j) {
                            const U64 f = t + j;
                            segment[j] = f < first ? contextBefore[c * before + (f - base)]
                                       : f < first + valid ? data[f - first]
                                                           : contextAfter[c * after + (f - first - valid)];
                        }
                        data = segment.data();
                    } else {
                        data += t - first;
                    }
                    auto psd = (*rowEstimator)(data, rate);
                    for (size_t k = 0; k < bins && k < psd.size(); ++k) {
                        row->second[c * bins + k] = float(10 * std::log10(std::max(1e-20, psd[k])));
                    }
                }
            }
            levels.push_back(row->second.data());
        }
        static const auto palettes = [] {
            std::array<std::array<std::array<uint8_t, 4>, 256>, 2> tables{};
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < 255; ++i) {
                    const auto c = waterfallColor(i / 254., p == 1);
                    tables[p][i] = {uint8_t(255 * c.r), uint8_t(255 * c.g), uint8_t(255 * c.b), 255};
                }
                tables[p][255] = {14, 22, 27, 255};
            }
            return tables;
        }();
        const auto &palette = palettes[relative];
        std::vector<std::array<int, 4>> tiles;
        std::vector<float> reference(bins, 0.f), column;
        for (size_t tile = 0; tile < (grid ? count : 1); ++tile) {
            int col = grid ? tile % gridColumns() : 0, row = grid ? tile / gridColumns() : 0;
            int nx = grid ? gridColumns() : 1, ny = grid ? gridRows() : 1;
            int x0 = left + (right - left) * col / nx,
                x1 = left + (right - left) * (col + 1) / nx - (grid ? 4 : 0);
            int y0 = top + (bottom - top) * row / ny,
                y1 = top + (bottom - top) * (row + 1) / ny - (grid ? 2 : 0);
            size_t c = grid ? tile : channel;
            if (grid) {
                label(ctx, x0 + 2, y0 + 16, names[c]);
                y0 += 20;
            }
            if (x1 <= x0 || y1 <= y0) {
                continue;
            }
            tiles.push_back({x0, x1, y0, y1});
            // Relative mode: each bin against this channel's median level across the window,
            // which removes the 1/f slope so spindles, alpha and slow waves stand out.
            for (size_t k = 0; k < bins && relative; ++k) {
                column.clear();
                for (const float *levelsRow : levels) {
                    if (std::isfinite(levelsRow[c * bins + k])) column.push_back(levelsRow[c * bins + k]);
                }
                if (column.empty()) {
                    reference[k] = 0;
                    continue;
                }
                std::nth_element(column.begin(), column.begin() + column.size() / 2, column.end());
                reference[k] = column[column.size() / 2];
            }
            // Render the tile at device resolution and draw it as an image.
            const int pw = std::max(1, int(std::lround((x1 - x0) * pixelScale)));
            const int ph = std::max(1, int(std::lround((y1 - y0) * pixelScale)));
            std::vector<size_t> xbins(pw);
            for (int x = 0; x < pw; ++x) {
                xbins[x] = std::min(bins - 1, size_t(std::round((x + .5) / pw * topHz / binHz)));
            }
            tilePixels.assign(size_t(pw) * ph * 4, 0); // transparent where no data (past the end)
            for (int y = 0; y < ph; ++y) {
                double offset = (ph - y - .5) * stride / ph;
                if (offset >= valid) {
                    continue;
                }
                auto idx = std::clamp<long>(
                    std::lround((offset - (double(starts.front()) - double(first)) - n / 2.) / hop), 0,
                    starts.size() - 1);
                auto *dest = tilePixels.data() + 4 * size_t(y) * pw;
                const float *src = levels[idx] + c * bins;
                for (auto k : xbins) {
                    const float v = src[k];
                    const size_t index = std::isfinite(v)
                        ? size_t(std::lround(254 * std::clamp((v - reference[k] - lo) / (hi - lo), 0., 1.)))
                        : 255;
                    std::memcpy(dest, palette[index].data(), 4);
                    dest += 4;
                }
            }
            ctx->image(tilePixels.data(), pw, ph, x0, y0, x1 - x0, y1 - y0);
        }
        for (const auto &t : tiles) {
            if (bandGuides) {
                drawBandGuides(t[0], t[1], t[2], t[3], topHz, grid ? .28 : .45,
                               !grid || t[2] < top + 30 ? (grid ? top - 6 : top - 8) : -1);
            }
            drawWaterfallEvents(first, valid, stride, t[0], t[1], t[2], t[3], !grid);
        }
        ctx->fillColor(.85, .90, .92, 1);
        if (grid) {
            label(
                ctx, left, bottom + 30,
                jst::fmt::format("Each tile: 0–{:g} Hz left to right   ·   {:.3f}–{:.3f} s bottom to top   ·   {}",
                                 topHz, first / rate, (first + stride) / rate, estimatorLabel(n)));
            return;
        }
        auto timeY = [&](double sample) { return bottom - (bottom - top) * sample / stride; };
        ctx->fillColor(.85, .90, .92, 1);
        for (int i = 0; i <= 5; ++i) {
            label(ctx, left + (right - left) * i / 5. - 10, bottom + 28,
                  jst::fmt::format("{:g}", topHz * i / 5));
            label(ctx, 5, timeY(stride * i / 5.) + 5,
                  jst::fmt::format("{:.2f}", (first + stride * i / 5.) / rate));
        }
        label(ctx, 5, top - 22, "Time (s)");
        label(ctx, left, bottom + 52, "Frequency (Hz)");
        label(ctx, width / 2, bottom + 52, estimatorLabel(n));
    }

    bool showOverview() const { return overview && display == "traces" && !sourcePath.empty(); }
    // --- Review -----------------------------------------------------------------------------------
    static constexpr const char *spindleKind = "Spindle", *waveKind = "Slow wave";
    std::string stageTextAt(U64 frame) const {
        const auto stage = EEG::stageAt(stageSpans, frame);
        return stage == EEG::Stage::None ? "" : stage == EEG::Stage::Unscored ? "?" : EEG::stageName(stage);
    }
    std::string rowLabel(size_t display) const { return display < rows.size() ? rows[display].label : "?"; }
    EEG::ReviewRecord recordOf(const EEG::SpindleCandidate &c) const {
        EEG::ReviewRecord r;
        r.key = {spindleKind, rowLabel(c.display), c.first, c.length};
        auto f = [](double v, int digits) { return jst::fmt::format("{:.{}f}", v, digits); };
        r.values = {{"Start", f(c.first / rate, 4)},
                    {"End", f((c.first + c.length) / rate, 4)},
                    {"Duration", f(c.length / rate, 4)},
                    {"Stage", stageTextAt(c.first)},
                    {"Frequency", f(c.spindle.frequencyHz, 2)},
                    {"Amplitude", f(c.spindle.peakToPeakUV, 2)},
                    {"RelPower", f(c.spindle.relativePower, 3)},
                    {"Peak", f(c.peak / rate, 4)}};
        return r;
    }
    EEG::ReviewRecord recordOf(const EEG::SlowWaveCandidate &c) const {
        EEG::ReviewRecord r;
        r.key = {waveKind, rowLabel(c.display), c.first, c.length};
        auto f = [](double v, int digits) { return jst::fmt::format("{:.{}f}", v, digits); };
        r.values = {{"Start", f(c.first / rate, 4)},
                    {"End", f((c.first + c.length) / rate, 4)},
                    {"Duration", f(c.length / rate, 4)},
                    {"Stage", stageTextAt(c.negPeak)},
                    {"Frequency", f(c.wave.frequencyHz, 4)},
                    {"NegPeak", f(c.negPeak / rate, 4)},
                    {"MidCrossing", f(c.mid / rate, 4)},
                    {"PosPeak", f(c.posPeak / rate, 4)},
                    {"ValNegPeak", f(c.wave.negUV, 3)},
                    {"ValPosPeak", f(c.wave.posUV, 3)},
                    {"PTP", f(c.wave.ptpUV, 3)},
                    {"Slope", f(c.wave.slope, 3)},
                    {"Spindle", c.withSpindle ? "1" : "0"}};
        if (c.wave.coupling) {
            r.values["SigmaPeak"] = f(c.sigmaPeak / rate, 4);
            r.values["PhaseAtSigmaPeak"] = f(c.wave.phase, 6);
            r.values["ndPAC"] = f(c.wave.ndPAC, 6);
        }
        return r;
    }
    template <typename Candidate> EEG::Verdict verdictOf(const Candidate &c) const {
        return review.verdict({std::is_same_v<Candidate, EEG::SlowWaveCandidate> ? waveKind : spindleKind,
                               rowLabel(c.display), c.first, c.length});
    }
    // The records of one group's candidates (those starting inside it).
    std::vector<EEG::ReviewRecord> groupRecords(bool waves, size_t g) const {
        std::vector<EEG::ReviewRecord> out;
        const auto &track = waves ? waveTrack : spindleTrack;
        if (g >= track.groups.size()) return out;
        const auto &group = track.groups[g];
        auto collect = [&](const auto &found) {
            for (const auto &c : found) {
                if (c.first >= group.first && c.first < group.last) out.push_back(recordOf(c));
            }
        };
        if (waves) collect(waveFound);
        else collect(spindleFound);
        return out;
    }
    // Accepted or rejected when all its candidates are, otherwise unreviewed.
    EEG::Verdict groupVerdict(bool waves, size_t g) const {
        const auto records = groupRecords(waves, g);
        if (records.empty()) return EEG::Verdict::Unreviewed;
        const auto first = review.verdict(records.front().key);
        for (const auto &r : records) {
            if (review.verdict(r.key) != first) return EEG::Verdict::Unreviewed;
        }
        return first;
    }
    void noteReview(std::string text) {
        reviewNote = std::move(text);
        reviewNoteAt = std::chrono::steady_clock::now();
        redraw = true;
    }
    // Writes the review file: every event of the kinds shown, with its verdict, and earlier decisions.
    void saveReview() {
        std::vector<EEG::ReviewRecord> current;
        if (showSpindles()) for (const auto &c : spindleFound) current.push_back(recordOf(c));
        if (showSlowWaves()) for (const auto &c : waveFound) current.push_back(recordOf(c));
        const auto path = EEG::reviewFile(sourcePath);
        if (auto error = review.save(path, std::move(current)); !error.empty()) {
            reviewError = "Review not saved: " + error;
        } else {
            reviewError.clear();
        }
    }
    // A/X/U on the group last stepped to (while it is in view); A and X then step to the next group
    // that still has unreviewed candidates.
    void decide(EEG::Verdict verdict) {
        auto &track = reviewingWaves ? waveTrack : spindleTrack;
        const bool shown = reviewingWaves ? showSlowWaves() : showSpindles();
        const U64 first = attribute<U64>(input, "eegFirstFrame"), stride = input.shape()[1];
        if (!shown || !eventsCollected || !currentGroup(track, first, stride)) {
            noteReview(jst::fmt::format("Step to a {} first ({}+N)", reviewingWaves ? "slow wave" : "spindle",
                                        reviewingWaves ? "Alt" : "Shift"));
            return;
        }
        const size_t g = *track.current;
        const char *kind = reviewingWaves ? "Slow wave" : "Spindle";
        if (groupRecords(reviewingWaves, g).empty()) {
            noteReview(jst::fmt::format("{} {} of {} was added by hand; Delete removes it", kind, g + 1,
                                        track.groups.size()));
            return;
        }
        for (auto &record : groupRecords(reviewingWaves, g)) review.set(std::move(record), verdict);
        saveReview();
        if (verdict == EEG::Verdict::Unreviewed) {
            noteReview(jst::fmt::format("{} {} of {}: decision cleared", kind, g + 1, track.groups.size()));
            return;
        }
        std::optional<size_t> next;
        for (size_t i = g + 1; i < track.groups.size() && !next; ++i) {
            for (const auto &r : groupRecords(reviewingWaves, i)) {
                if (review.verdict(r.key) == EEG::Verdict::Unreviewed) {
                    next = i;
                    break;
                }
            }
        }
        if (next) {
            track.current = next;
            requestSeek((track.groups[*next].centre() - 0.5 * double(stride)) / rate);
            noteReview(jst::fmt::format("{} {} of {} {}", kind, g + 1, track.groups.size(), EEG::verdictName(verdict)));
        } else {
            noteReview(jst::fmt::format("{} {} of {} {}; none unreviewed after it", kind, g + 1, track.groups.size(),
                                        EEG::verdictName(verdict)));
        }
    }
    // E: the accepted events (overlaps across rows merged) as "Spindle accepted" / "Slow wave accepted"
    // markers, and the added ones as "Spindle added" / "Slow wave added", in <stem>-reviewed.vhdr/.vmrk.
    void exportReview() {
        if (!showEvents() || !eventsCollected) {
            noteReview("Nothing to export yet");
            return;
        }
        std::vector<EEG::ReviewMarker> markers;
        std::set<EEG::ReviewKey> current;
        auto add = [&](const auto &found, const char *description) {
            for (const auto &c : found) {
                current.insert(recordOf(c).key);
                if (verdictOf(c) == EEG::Verdict::Accepted) markers.push_back({description, c.first, c.length});
            }
        };
        add(spindleFound, "Spindle accepted");
        add(waveFound, "Slow wave accepted");
        for (const auto &r : review.stale(current)) {
            if (r.verdict == EEG::Verdict::Accepted) {
                markers.push_back({r.key.kind + (EEG::isManual(r) ? " added" : " accepted"), r.key.first, r.key.length});
            }
        }
        markers = EEG::mergeMarkers(std::move(markers));
        std::filesystem::path written;
        if (auto error = EEG::exportReviewed(sourcePath, markers, &written); !error.empty()) {
            noteReview("Export failed: " + error);
        } else {
            noteReview(jst::fmt::format("Exported {} events to {}", markers.size(), written.filename().string()));
        }
    }
    // A ✓ (accepted) or ✗ (rejected) mark of size 7 with its top-left at (x, y), drawn twice for weight.
    void drawVerdictMark(EEG::Verdict verdict, double x, double y, const EEG::Color &c) {
        auto ctx = context.get();
        ctx->strokeColor(c.r, c.g, c.b, 1);
        for (double d : {0.0, 1.0}) {
            if (verdict == EEG::Verdict::Accepted) {
                line(ctx, x, y + 4 + d, x + 2.5, y + 7 + d);
                line(ctx, x + 2.5, y + 7 + d, x + 7, y + d);
            } else if (verdict == EEG::Verdict::Rejected) {
                line(ctx, x + d, y, x + 7 + d, y + 7);
                line(ctx, x + d, y + 7, x + 7 + d, y);
            }
        }
        ctx->stroke();
    }
    // Earlier decisions whose event is no longer detected, outlined on their row if it is shown.
    void drawStaleReview(U64 first, U64 valid, U64 stride, double rowHeight) {
        if (review.empty() || !eventsCollected) return;
        std::set<EEG::ReviewKey> current;
        for (const auto &c : spindleFound) current.insert(recordOf(c).key);
        for (const auto &c : waveFound) current.insert(recordOf(c).key);
        auto ctx = context.get();
        for (const auto &r : review.stale(current)) {
            if (EEG::isManual(r)) continue; // drawn by drawManual
            const bool wave = r.key.kind == waveKind;
            if ((wave && !showSlowWaves()) || (!wave && !showSpindles())) continue;
            const U64 end = r.key.first + r.key.length;
            if (r.key.first >= first + valid || end <= first) continue;
            size_t row = rows.size();
            for (size_t i = 0; i < rows.size(); ++i) {
                if (rows[i].label == r.key.row) row = i;
            }
            if (row == rows.size()) continue;
            const double x0 = left + double(std::max(first, r.key.first) - first) * (right - left) / stride;
            const double x1 = left + double(std::min(first + valid, end) - first) * (right - left) / stride;
            const double y0 = top + row * rowHeight;
            const auto c = r.verdict == EEG::Verdict::Rejected ? EEG::Color{.55, .58, .62} : wave ? waveColor : spindleColor;
            ctx->strokeColor(c.r, c.g, c.b, .8);
            line(ctx, x0, y0 + 1, x1, y0 + 1);
            line(ctx, x0, y0 + rowHeight - 1, x1, y0 + rowHeight - 1);
            line(ctx, x0, y0 + 1, x0, y0 + rowHeight - 1);
            line(ctx, x1, y0 + 1, x1, y0 + rowHeight - 1);
            ctx->stroke();
            drawVerdictMark(r.verdict, x0 + 3, y0 + (wave ? 6 : 4), c);
        }
    }
    // "40 accepted, 12 rejected, 2 added" over a track's groups, or "" before any decision.
    std::string reviewCounts(bool waves) const {
        const auto &track = waves ? waveTrack : spindleTrack;
        size_t accepted = 0, rejected = 0;
        for (size_t g = 0; g < track.groups.size(); ++g) {
            const auto v = groupVerdict(waves, g);
            accepted += v == EEG::Verdict::Accepted;
            rejected += v == EEG::Verdict::Rejected;
        }
        const size_t added = manualOf(waves).size();
        if (!accepted && !rejected && !added) return "";
        return jst::fmt::format(" · {} accepted, {} rejected", accepted, rejected) +
               (added ? jst::fmt::format(", {} added", added) : "");
    }

    // --- Events added by hand -----------------------------------------------------------------------
    size_t rowIndex(const std::string &label) const {
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].label == label) return i;
        }
        return rows.size();
    }
    // The added events of one kind on rows of the current montage.
    std::vector<EEG::ReviewRecord> manualOf(bool waves) const {
        std::vector<EEG::ReviewRecord> out;
        for (auto &r : review.manual()) {
            if (r.key.kind == (waves ? waveKind : spindleKind) && rowIndex(r.key.row) < rows.size()) out.push_back(r);
        }
        return out;
    }
    // The shortest added event of a shown kind covering a frame on a row.
    std::optional<EEG::ReviewRecord> manualAt(size_t row, U64 frame) const {
        std::optional<EEG::ReviewRecord> found;
        for (bool waves : {false, true}) {
            if (!(waves ? showSlowWaves() : showSpindles())) continue;
            for (auto &r : manualOf(waves)) {
                if (rowIndex(r.key.row) == row && frame >= r.key.first && frame < r.key.first + r.key.length &&
                    (!found || r.key.length < found->key.length)) {
                    found = r;
                }
            }
        }
        return found;
    }
    // Rebuilds a kind's stepping groups from its detected and added events; the group containing
    // `focus` (a frame) becomes the current one.
    void regroup(bool waves, std::optional<U64> focus = std::nullopt) {
        struct Span {
            U64 first, length;
        };
        std::vector<Span> spans;
        auto collect = [&](const auto &found) {
            for (const auto &c : found) spans.push_back({c.first, c.length});
        };
        if (waves) collect(waveFound);
        else collect(spindleFound);
        for (const auto &r : manualOf(waves)) spans.push_back({r.key.first, r.key.length});
        auto &track = waves ? waveTrack : spindleTrack;
        track.groups = EEG::groupEvents(std::move(spans));
        track.current.reset();
        for (size_t g = 0; focus && g < track.groups.size(); ++g) {
            if (*focus >= track.groups[g].first && *focus < track.groups[g].last) track.current = g;
        }
    }
    // The recording frame under x in the trace view, within the samples shown.
    U64 frameAtX(double x) const {
        const U64 first = attribute<U64>(input, "eegFirstFrame"), stride = input.shape()[1];
        const U64 valid = std::min(stride, attribute<U64>(input, "eegValidFrames"));
        const double t = std::clamp((x - left) / double(right - left), 0.0, 1.0);
        return first + std::min<U64>(valid, U64(std::llround(t * double(stride))));
    }
    // A press on a trace row starts a selection on that row; a click without a drag clears it.
    void startSelection(double x, double y) {
        if (selection) redraw = true;
        selection.reset();
        if (display != "traces" || rows.empty() || x < left || x >= right || y < top || y >= bottom) return;
        const U64 frame = frameAtX(x);
        Selection next;
        next.row = std::min<size_t>(size_t((y - top) * double(rows.size()) / double(bottom - top)), rows.size() - 1);
        next.anchor = next.end = frame;
        next.pressX = x;
        selection = next;
        reviewNote.clear(); // the header shows the selection
    }
    void dragSelection(const MouseEvent &mouse) {
        if (!selection || !selection->dragging) return;
        const double x = mouse.position.x * width;
        switch (mouse.type) {
        case MouseEventType::Move:
            selection->end = frameAtX(x);
            selection->moved = selection->moved || std::abs(x - selection->pressX) > 3;
            break;
        case MouseEventType::Release:
            if (mouse.button != MouseButton::Left) return;
            if (mouse.positioned) {
                selection->end = frameAtX(x);
                selection->moved = selection->moved || std::abs(x - selection->pressX) > 3;
            }
            selection->dragging = false;
            if (!selection->moved || selection->last() == selection->first()) selection.reset();
            break;
        case MouseEventType::Leave:
            selection->dragging = false;
            if (!selection->moved || selection->last() == selection->first()) selection.reset();
            break;
        case MouseEventType::Cancel: selection.reset(); break;
        default: return;
        }
        redraw = true;
    }
    // Peak-to-peak of a row's displayed trace over [a, b), when that span is in the rows last prepared.
    std::optional<double> peakToPeak(size_t row, U64 a, U64 b) const {
        if (row >= shown.size() || a < cachedFirst || b > cachedFirst + cachedValid || b <= a) return std::nullopt;
        float low = INFINITY, high = -INFINITY;
        for (U64 j = a - cachedFirst; j < b - cachedFirst && j < shown[row].size(); ++j) {
            if (!std::isfinite(shown[row][j])) continue;
            low = std::min(low, shown[row][j]);
            high = std::max(high, shown[row][j]);
        }
        return low <= high ? std::optional<double>(double(high) - double(low)) : std::nullopt;
    }
    // S/W: adds the selection as a spindle or slow wave the detectors missed.
    void addSelection(bool waves) {
        const char *kind = waves ? waveKind : spindleKind;
        const char *name = waves ? "slow wave" : "spindle";
        if (!selection || selection->dragging) {
            if (showEvents()) noteReview(jst::fmt::format("Drag across a missed {} on its row first", name));
            return;
        }
        if (!(waves ? showSlowWaves() : showSpindles())) {
            noteReview(jst::fmt::format("Turn on {} to add one", waves ? "Slow waves" : "Spindles"));
            return;
        }
        if (!eventsCollected) {
            noteReview("Wait for the event search to finish");
            return;
        }
        const auto chosen = *selection;
        if (chosen.row >= rows.size() || rows[chosen.row].kind != EEG::Kind::EEG) {
            selection.reset();
            noteReview("Events can be added on EEG rows only");
            return;
        }
        const U64 a = chosen.first(), b = chosen.last();
        const std::string row = rowLabel(chosen.row);
        selection.reset();
        // Exactly a detected event: accept it instead. Otherwise note any detected event it overlaps.
        std::string overlap;
        auto check = [&](const auto &found) {
            for (const auto &c : found) {
                if (c.display != chosen.row) continue;
                if (c.first == a && c.length == b - a) {
                    review.set(recordOf(c), EEG::Verdict::Accepted);
                    overlap = "=";
                    return;
                }
                if (overlap.empty() && c.first < b && c.first + c.length > a) {
                    overlap = jst::fmt::format(" (overlaps a detected {} at {:.2f} s)", name, c.first / rate);
                }
            }
        };
        if (waves) check(waveFound);
        else check(spindleFound);
        if (overlap == "=") {
            saveReview();
            noteReview(jst::fmt::format("That {} was detected: accepted", name));
            redraw = true;
            return;
        }
        EEG::ReviewRecord r;
        r.key = {kind, row, a, b - a};
        auto f = [](double v, int digits) { return jst::fmt::format("{:.{}f}", v, digits); };
        r.values = {{"Start", f(a / rate, 4)},
                    {"End", f(b / rate, 4)},
                    {"Duration", f((b - a) / rate, 4)},
                    {"Stage", stageTextAt(a + (b - a) / 2)}};
        if (auto ptp = peakToPeak(chosen.row, a, b)) r.values["PTP"] = f(*ptp, 3);
        review.add(std::move(r));
        saveReview();
        regroup(waves, a);
        reviewingWaves = waves;
        noteReview(jst::fmt::format("Added a {} on {} at {:.2f} s{}", name, row, a / rate, overlap));
        redraw = true;
    }
    // Delete/Backspace: removes the added event under the pointer.
    void removeHovered() {
        const U64 first = attribute<U64>(input, "eegFirstFrame"), stride = input.shape()[1];
        if (display != "traces" || rows.empty() || mouseX < left || mouseX >= right || mouseY < top || mouseY >= bottom) {
            if (showEvents()) noteReview("Point at an added event to remove it");
            return;
        }
        const size_t row = std::min<size_t>(size_t((mouseY - top) * double(rows.size()) / double(bottom - top)), rows.size() - 1);
        const auto found = manualAt(row, first + U64((mouseX - left) * double(stride) / double(right - left)));
        if (!found) {
            if (showEvents()) noteReview("Point at an added event to remove it");
            return;
        }
        review.remove(found->key);
        saveReview();
        const bool waves = found->key.kind == waveKind;
        regroup(waves, found->key.first + found->key.length / 2);
        noteReview(jst::fmt::format("Removed the added {} on {} at {:.2f} s", waves ? "slow wave" : "spindle",
                                    found->key.row, found->key.first / rate));
        redraw = true;
    }
    // Added events: a span on their row with a full outline and a + mark; the group last stepped to is
    // shaded more strongly.
    void drawManual(U64 first, U64 valid, U64 stride, double rowHeight) {
        auto ctx = context.get();
        for (bool waves : {true, false}) {
            if (!(waves ? showSlowWaves() : showSpindles())) continue;
            const auto *current = currentGroup(waves ? waveTrack : spindleTrack, first, valid);
            const auto &c = waves ? waveColor : spindleColor;
            for (const auto &r : manualOf(waves)) {
                const U64 end = r.key.first + r.key.length;
                if (r.key.first >= first + valid || end <= first) continue;
                const size_t row = rowIndex(r.key.row);
                const double x0 = left + double(std::max(first, r.key.first) - first) * (right - left) / stride;
                const double x1 = left + double(std::min(first + valid, end) - first) * (right - left) / stride;
                const double y0 = top + row * rowHeight;
                const bool chosen = current && r.key.first >= current->first && r.key.first < current->last;
                ctx->fillColor(c.r, c.g, c.b, chosen ? .34 : .2);
                ctx->fillRect(x0, y0, x1 - x0, rowHeight);
                ctx->fillColor(c.r, c.g, c.b, .95);
                ctx->fillRect(x0, y0 + 1, x1 - x0, 2);
                ctx->fillRect(x0, y0 + rowHeight - 3, x1 - x0, 2);
                if (r.key.first >= first) ctx->fillRect(x0, y0 + 1, 2, rowHeight - 2);
                if (end <= first + valid) ctx->fillRect(x1 - 2, y0 + 1, 2, rowHeight - 2);
                if (x1 - x0 > 12) {
                    ctx->fillRect(x0 + 4, y0 + 8, 7, 2); // +
                    ctx->fillRect(x0 + 6.5, y0 + 5.5, 2, 7);
                }
            }
        }
    }
    // The span being selected: a light band on its row with edge lines.
    void drawSelection(U64 first, U64 valid, U64 stride, double rowHeight) {
        if (!selection || selection->row >= rows.size()) return;
        const U64 a = selection->first(), b = selection->last();
        if (a >= first + valid || b <= first) return;
        auto ctx = context.get();
        const double x0 = left + double(std::max(first, a) - first) * (right - left) / stride;
        const double x1 = left + double(std::min(first + valid, b) - first) * (right - left) / stride;
        const double y0 = top + selection->row * rowHeight;
        ctx->fillColor(1, 1, 1, .14);
        ctx->fillRect(x0, y0, x1 - x0, rowHeight);
        ctx->fillColor(1, 1, 1, .8);
        ctx->fillRect(x0, y0, 1, rowHeight);
        ctx->fillRect(x1 - 1, y0, 1, rowHeight);
    }
    // "Selection  F3  12.30 – 13.10 s  ·  0.80 s  ·  N2  ·  S spindle, W slow wave, Esc cancels", or a
    // shorter form that fits beside the time readout.
    std::string selectionText() const {
        const auto &sel = *selection;
        const double a = sel.first() / rate, b = sel.last() / rate;
        const std::string stage = stageTextAt(sel.first() + (sel.last() - sel.first()) / 2);
        const std::string where = jst::fmt::format("{}  {:.2f} – {:.2f} s  ·  {:.2f} s{}", rowLabel(sel.row), a, b, b - a,
                                                   stage.empty() ? "" : "  ·  " + stage);
        if (sel.dragging) return "Selection  " + where;
        const std::string forms[] = {"Selection  " + where + "  ·  S spindle, W slow wave, Esc cancels",
                                     "Selection  " + where + "  ·  S, W or Esc", where + "  ·  S, W or Esc"};
        for (const auto &form : forms) {
            if (context->textWidth(form) <= width - 430 - 8) return form;
        }
        return forms[2];
    }

    // --- Summary (Display: Sleep event summary) --------------------------------------------------------
    static const std::vector<std::string> &summaryMeasures(bool waves) {
        static const std::vector<std::string> spindle{"Duration", "Frequency", "Amplitude", "RMS", "RelPower"},
            wave{"Duration", "Frequency", "ValNegPeak", "ValPosPeak", "PTP", "Slope"};
        return waves ? wave : spindle;
    }
    static std::set<EEG::Stage> searchedStages(bool waves) {
        if (waves) return {EEG::Stage::N2, EEG::Stage::N3};
        return {EEG::Stage::N1, EEG::Stage::N2, EEG::Stage::N3};
    }
    // The events of one kind the summary counts, on the searched EEG rows (the first eight), with how
    // many were accepted, unreviewed, added and rejected across the recording.
    struct SummarySet {
        std::vector<EEG::SummaryEvent> events;
        std::vector<EEG::ReviewKey> keys; // per event
        std::vector<std::string> rows;
        size_t accepted = 0, unreviewed = 0, added = 0, rejected = 0;
    };
    SummarySet summarySet(bool waves) const {
        SummarySet set;
        std::vector<size_t> lineOf(rows.size(), SIZE_MAX);
        for (size_t r = 0; r < rows.size() && set.rows.size() < 8; ++r) {
            if (rows[r].kind != EEG::Kind::EEG) continue;
            lineOf[r] = set.rows.size();
            set.rows.push_back(rows[r].label);
        }
        const bool acceptedOnly = summaryEvents == "accepted", everyDetected = summaryEvents == "detected";
        auto take = [&](EEG::Verdict v) {
            if (v == EEG::Verdict::Rejected) {
                ++set.rejected;
                return everyDetected;
            }
            if (v == EEG::Verdict::Unreviewed) {
                ++set.unreviewed;
                return !acceptedOnly;
            }
            ++set.accepted;
            return true;
        };
        auto onRow = [&](size_t display) { return display < lineOf.size() && lineOf[display] != SIZE_MAX; };
        if (waves) {
            for (const auto &c : waveFound) {
                if (!onRow(c.display) || !take(verdictOf(c))) continue;
                EEG::SummaryEvent e;
                e.row = lineOf[c.display];
                e.stage = EEG::stageAt(stageSpans, c.negPeak);
                e.measures = {c.length / rate, c.wave.frequencyHz, c.wave.negUV, c.wave.posUV, c.wave.ptpUV, c.wave.slope};
                e.coupling = c.wave.coupling;
                e.phase = c.wave.phase;
                e.ndPAC = c.wave.ndPAC;
                e.withSpindle = c.withSpindle;
                set.events.push_back(std::move(e));
                set.keys.push_back({waveKind, rowLabel(c.display), c.first, c.length});
            }
        } else {
            for (const auto &c : spindleFound) {
                if (!onRow(c.display) || !take(verdictOf(c))) continue;
                EEG::SummaryEvent e;
                e.row = lineOf[c.display];
                e.stage = EEG::stageAt(stageSpans, c.first);
                e.measures = {c.length / rate, c.spindle.frequencyHz, c.spindle.peakToPeakUV, c.spindle.rmsUV,
                              c.spindle.relativePower};
                set.events.push_back(std::move(e));
                set.keys.push_back({spindleKind, rowLabel(c.display), c.first, c.length});
            }
        }
        // Added events carry only their duration; a slow wave's stage is taken at its middle.
        for (const auto &r : everyDetected ? std::vector<EEG::ReviewRecord>{} : manualOf(waves)) {
            const size_t d = rowIndex(r.key.row);
            if (!onRow(d)) continue;
            ++set.added;
            EEG::SummaryEvent e;
            e.row = lineOf[d];
            e.stage = EEG::stageAt(stageSpans, waves ? r.key.first + r.key.length / 2 : r.key.first);
            e.measures.assign(summaryMeasures(waves).size(), NAN);
            e.measures[0] = r.key.length / rate;
            set.events.push_back(std::move(e));
            set.keys.push_back(r.key);
        }
        return set;
    }
    std::string compositionText(const SummarySet &set) const {
        if (summaryEvents == "detected") {
            return jst::fmt::format("all {} detected, review ignored", set.accepted + set.unreviewed + set.rejected);
        }
        if (summaryEvents == "accepted") {
            return jst::fmt::format("{} accepted, {} added  ·  {} unreviewed and {} rejected left out", set.accepted,
                                    set.added, set.unreviewed, set.rejected);
        }
        return jst::fmt::format("{} accepted, {} unreviewed, {} added  ·  {} rejected left out", set.accepted,
                                set.unreviewed, set.added, set.rejected);
    }
    // Lines for one kind over a stage choice, or nothing when that kind is not searched in those stages.
    std::optional<std::vector<EEG::SummaryLine>> summaryLines(bool waves, const EEG::StageChoice &choice,
                                                              const SummarySet &set, double *minutes = nullptr) const {
        const bool staged = !stageSpans.empty();
        const auto searched = searchedStages(waves);
        if (staged && !choice.stages.empty() &&
            std::none_of(choice.stages.begin(), choice.stages.end(), [&](auto st) { return searched.contains(st); })) {
            return std::nullopt;
        }
        const double m = EEG::stageMinutes(stageSpans, choice.stages, searched, frames, rate);
        if (minutes) *minutes = m;
        return EEG::summarize(set.events, set.rows, summaryMeasures(waves).size(), choice.stages, staged, m);
    }
    static std::string meanSd(const EEG::Stat &s, int digits) {
        if (!s.n) return "–";
        if (!std::isfinite(s.sd)) return jst::fmt::format("{:.{}f}", s.mean, digits);
        return jst::fmt::format("{:.{}f} ± {:.{}f}", s.mean, digits, s.sd, digits);
    }
    // One kind's table from y: a title with the event counts, a header, a line per row and "All rows".
    // Returns the y below it.
    double drawSummaryTable(bool waves, double y) {
        auto ctx = context.get();
        const auto set = summarySet(waves);
        const auto &choice = EEG::stageChoice(summaryStage);
        const auto &c = waves ? waveColor : spindleColor;
        ctx->fillColor(c.r, c.g, c.b, 1);
        label(ctx, left, y + 14, waves ? "Slow oscillations" : "Spindles");
        ctx->fillColor(.62, .68, .72, 1);
        label(ctx, left + 150, y + 14, compositionText(set));
        y += 24;
        const auto lines = summaryLines(waves, choice, set);
        if (!lines) {
            label(ctx, left, y + 16, jst::fmt::format("Not searched in {}: slow oscillations are searched in N2 and N3.", choice.label));
            return y + 24;
        }
        struct Column {
            const char *title;
            double width;
            std::function<std::string(const EEG::SummaryLine &)> cell;
        };
        auto pct = [](size_t part, size_t whole) { return whole ? jst::fmt::format("{:.0f}%", 100.0 * part / whole) : std::string("–"); };
        std::vector<Column> columns{
            {"Row", 110, [](auto &l) { return l.row; }},
            {"Count", 58, [](auto &l) { return std::to_string(l.count); }},
            {"Per min", 70, [](auto &l) { return std::isfinite(l.density) ? jst::fmt::format("{:.2f}", l.density) : "–"; }},
            {"Duration s", 108, [](auto &l) { return meanSd(l.measures[0], 2); }},
            {"Frequency Hz", 112, [&](auto &l) { return meanSd(l.measures[1], waves ? 2 : 1); }}};
        if (waves) {
            columns.push_back({"PTP µV", 92, [](auto &l) { return meanSd(l.measures[4], 0); }});
            columns.push_back({"Slope µV/s", 108, [](auto &l) { return meanSd(l.measures[5], 0); }});
            columns.push_back({"σ phase", 62, [](auto &l) {
                                   return l.phase.n ? jst::fmt::format("{:+.0f}°", l.phase.mean * 180 / std::numbers::pi) : "–";
                               }});
            columns.push_back({"R", 46, [](auto &l) { return l.phase.n ? jst::fmt::format("{:.2f}", l.phase.r) : "–"; }});
            columns.push_back({"ndPAC sig.", 78, [&](auto &l) { return pct(l.significant, l.phase.n); }});
            columns.push_back({"+ spindle", 70, [&](auto &l) { return pct(l.withSpindle, l.count); }});
        } else {
            columns.push_back({"Amplitude µV", 108, [](auto &l) { return meanSd(l.measures[2], 0); }});
            columns.push_back({"Rel. σ power", 108, [](auto &l) { return meanSd(l.measures[4], 2); }});
        }
        // Each column as wide as its widest text plus a gap.
        for (auto &col : columns) {
            double w = ctx->textWidth(col.title);
            for (const auto &l : *lines) w = std::max(w, ctx->textWidth(col.cell(l)));
            col.width = std::ceil(w) + 20;
        }
        double x = left;
        ctx->fillColor(.62, .68, .72, 1);
        for (const auto &col : columns) {
            label(ctx, x, y + 14, col.title);
            x += col.width;
        }
        ctx->fillColor(.20, .28, .31, 1);
        ctx->fillRect(left, y + 20, x - left, 1);
        y += 22;
        for (size_t i = 0; i < lines->size(); ++i) {
            const auto &l = (*lines)[i];
            const bool all = i + 1 == lines->size();
            if (all) {
                ctx->fillColor(.20, .28, .31, 1);
                ctx->fillRect(left, y + 2, x - left, 1);
                y += 3;
            }
            ctx->fillColor(.85, .90, .92, all ? 1 : .85);
            double cx = left;
            for (const auto &col : columns) {
                label(ctx, cx, y + 15, col.cell(l));
                cx += col.width;
            }
            y += 20;
        }
        return y;
    }
    // The slow-wave phase at the sigma peak as a circular histogram (0° = up-state peak at the top,
    // positive = after it, clockwise; ±180° = trough), with the mean direction drawn at length R.
    void drawPhaseHistogram(double cx, double cy, double radius) {
        auto ctx = context.get();
        const auto set = summarySet(true);
        const auto &choice = EEG::stageChoice(summaryStage);
        const bool staged = !stageSpans.empty();
        std::vector<double> phases;
        for (const auto &e : set.events) {
            if (e.coupling && (!staged || choice.stages.empty() || choice.stages.contains(e.stage))) phases.push_back(e.phase);
        }
        auto at = [&](double phase, double r) { return std::pair{cx + r * std::sin(phase), cy - r * std::cos(phase)}; };
        ctx->fillColor(.62, .68, .72, 1);
        const std::string title = jst::fmt::format("SO phase at σ peak  (n = {})", phases.size());
        label(ctx, cx - ctx->textWidth(title) / 2, cy - radius - 26, title);
        ctx->strokeColor(.20, .28, .31, 1);
        for (int i = 0; i <= 96; ++i) {
            auto [x, y] = at(2 * std::numbers::pi * i / 96, radius);
            if (i) ctx->lineTo(x, y);
            else ctx->moveTo(x, y);
        }
        line(ctx, cx - radius, cy, cx + radius, cy);
        line(ctx, cx, cy - radius, cx, cy + radius);
        ctx->stroke();
        ctx->fillColor(.62, .68, .72, 1);
        ctx->text(cx - ctx->textWidth("up-peak", true) / 2, cy - radius - 6, "up-peak", true);
        ctx->text(cx - ctx->textWidth("trough", true) / 2, cy + radius + 14, "trough", true);
        ctx->text(cx + radius + 4, cy + 4, "+90°", true);
        ctx->text(cx - radius - 4 - ctx->textWidth("−90°", true), cy + 4, "−90°", true);
        if (phases.empty()) return;
        constexpr size_t bins = 18;
        const auto counts = EEG::angleHistogram(phases, bins);
        const size_t peak = *std::max_element(counts.begin(), counts.end());
        // Each sector filled with radial strokes every half degree.
        const auto &c = waveColor;
        ctx->strokeColor(c.r, c.g, c.b, .85);
        for (size_t b = 0; b < bins; ++b) {
            if (!counts[b]) continue;
            const double r = radius * double(counts[b]) / double(peak);
            // Strokes under a pixel apart at the rim, so the sector fills without gaps.
            const double a0 = -std::numbers::pi + 2 * std::numbers::pi * b / bins, step = 0.7 / std::max(radius, 1.0);
            for (double a = a0 + step / 2; a < a0 + 2 * std::numbers::pi / bins; a += step) {
                auto [x, y] = at(a, r);
                line(ctx, cx, cy, x, y);
            }
        }
        ctx->stroke();
        const auto mean = EEG::circular(phases);
        auto [mx, my] = at(mean.mean, radius * mean.r);
        ctx->strokeColor(1, 1, 1, .95);
        line(ctx, cx, cy, mx, my);
        line(ctx, cx + 1, cy, mx + 1, my);
        ctx->stroke();
        ctx->fillColor(1, 1, 1, 1);
        ctx->fillRect(mx - 2, my - 2, 4, 4);
        ctx->fillColor(.85, .90, .92, 1);
        const std::string readout = jst::fmt::format("mean {:+.0f}°  ·  R {:.2f}", mean.mean * 180 / std::numbers::pi, mean.r);
        label(ctx, cx - ctx->textWidth(readout) / 2, cy + radius + 36, readout);
    }
    // Starts reading the windows of events not read yet (all detected and added events of the kinds
    // shown, whatever the review), and collects a finished job's results.
    void ensureWindows() {
        if (!eventsCollected) return;
        if (windowsFor != eventKey) {
            windowJob.reset();
            windows.clear();
            windowsFor = eventKey;
        }
        if (windowJob && windowJob->finished()) {
            if (auto error = windowJob->error(); error.empty()) {
                const auto results = windowJob->results();
                for (size_t i = 0; i < results.size() && i < windowJobKeys.size(); ++i) windows[windowJobKeys[i]] = results[i];
            } else {
                noteReview("Event windows not read: " + error);
            }
            windowJob.reset();
            redraw = true;
        }
        if (windowJob) return;
        std::vector<EEG::WindowRequest> requests;
        std::vector<EEG::ReviewKey> keys;
        auto want = [&](EEG::ReviewKey key, EEG::WindowRequest request) {
            if (windows.contains(key)) return;
            keys.push_back(std::move(key));
            requests.push_back(request);
        };
        if (showSpindles()) {
            for (const auto &c : spindleFound) {
                want({spindleKind, rowLabel(c.display), c.first, c.length},
                     {.row = c.display, .landmark = c.peak, .window = EEG::spindleWindow()});
            }
        }
        if (showSlowWaves()) {
            for (const auto &c : waveFound) {
                want({waveKind, rowLabel(c.display), c.first, c.length},
                     {.row = c.display, .landmark = c.negPeak, .window = EEG::slowWaveWindow()});
            }
        }
        for (bool waves : {false, true}) {
            if (!(waves ? showSlowWaves() : showSpindles())) continue;
            for (const auto &r : manualOf(waves)) {
                want(r.key, {.row = rowIndex(r.key.row),
                             .find = waves ? EEG::WindowRequest::Find::SlowWaveTrough : EEG::WindowRequest::Find::SpindlePeak,
                             .spanFirst = r.key.first,
                             .spanLength = r.key.length,
                             .window = waves ? EEG::slowWaveWindow() : EEG::spindleWindow()});
            }
        }
        if (requests.empty()) return;
        windowJobKeys = std::move(keys);
        windowJob = std::make_unique<EEG::WindowJob>(sourcePath, rows, averaged, std::move(requests));
    }
    // Per searched row, the average of the windows of the events the summary counts (its event set and
    // stages), skipping events whose window could not be read.
    std::vector<std::pair<std::string, EEG::Average>> rowAverages(bool waves) const {
        const auto set = summarySet(waves);
        const auto &choice = EEG::stageChoice(summaryStage);
        const bool staged = !stageSpans.empty();
        std::vector<std::vector<const std::vector<float> *>> byRow(set.rows.size());
        for (size_t i = 0; i < set.events.size(); ++i) {
            const auto &e = set.events[i];
            if (staged && !choice.stages.empty() && !choice.stages.contains(e.stage)) continue;
            auto it = windows.find(set.keys[i]);
            if (it == windows.end() || !it->second.ok || e.row >= byRow.size()) continue;
            byRow[e.row].push_back(&it->second.samples);
        }
        std::vector<std::pair<std::string, EEG::Average>> out;
        for (size_t r = 0; r < set.rows.size(); ++r) out.push_back({set.rows[r], EEG::averageWindows(byRow[r])});
        return out;
    }
    static EEG::Color rowColor(size_t i) {
        static constexpr EEG::Color palette[] = {{.43, .86, .81}, {.50, .66, 1.0}, {.95, .85, .35}, {.60, .88, .45},
                                                 {.98, .52, .52}, {.78, .64, 1.0}, {.92, .92, .92}, {1.0, .68, .32}};
        return palette[i % 8];
    }
    // One event-locked average panel in [x0, x1): a title, the mean of each row with its 95% CI band,
    // time and µV axes, and a legend with each row's n. Hovering reads the nearest curve.
    void drawAveragePanel(bool waves, double x0, double x1) {
        auto ctx = context.get();
        const auto &kc = waves ? waveColor : spindleColor;
        const auto sw = waves ? EEG::slowWaveWindow() : EEG::spindleWindow();
        const double y0 = plotTop + 26, y1 = bottom - 190;
        ctx->fillColor(kc.r, kc.g, kc.b, 1);
        label(ctx, x0, plotTop + 10, waves ? "Slow oscillations  ·  negative peak at 0  ·  µV" : "Spindles  ·  peak at 0  ·  µV");
        const auto averages = rowAverages(waves);
        const size_t before = sw.before(rate), m = sw.size(rate);
        double lo = INFINITY, hi = -INFINITY;
        for (const auto &[name, a] : averages) {
            for (size_t i = 0; i < a.mean.size() && a.n; ++i) {
                const double ci = std::isfinite(a.sem[i]) ? 1.96 * a.sem[i] : 0;
                lo = std::min(lo, a.mean[i] - ci);
                hi = std::max(hi, a.mean[i] + ci);
            }
        }
        if (!std::isfinite(lo)) {
            ctx->fillColor(.62, .68, .72, 1);
            label(ctx, x0, y0 + 30, windowJob ? jst::fmt::format("Reading event windows: {}%", int(100 * windowJob->progress()))
                                              : "No events to average");
            return;
        }
        // A round µV grid step giving 4-8 lines.
        double step = 1;
        for (double s : {1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 500.0}) {
            step = s;
            if ((hi - lo) / s <= 6) break;
        }
        lo = std::floor(lo / step) * step;
        hi = std::max(lo + step, std::ceil(hi / step) * step);
        const double px0 = x0 + 44;
        auto fx = [&](double t) { return px0 + (x1 - px0) * (t + sw.beforeS) / (sw.beforeS + sw.afterS); };
        auto fy = [&](double v) { return y1 - (y1 - y0) * (v - lo) / (hi - lo); };
        ctx->strokeColor(.20, .28, .31, 1);
        for (double v = lo; v <= hi + step / 2; v += step) line(ctx, px0, fy(v), x1, fy(v));
        const double tick = waves ? 0.2 : 0.5;
        for (double t = -std::floor(sw.beforeS / tick + 1e-9) * tick; t <= sw.afterS + 1e-9; t += tick) line(ctx, fx(t), y0, fx(t), y1);
        ctx->stroke();
        ctx->strokeColor(.55, .60, .64, 1);
        line(ctx, fx(0), y0, fx(0), y1);
        if (lo < 0 && hi > 0) line(ctx, px0, fy(0), x1, fy(0));
        ctx->stroke();
        ctx->fillColor(.62, .68, .72, 1);
        for (double v = lo; v <= hi + step / 2; v += step) {
            const auto text = jst::fmt::format("{:g}", v);
            ctx->text(px0 - 6 - ctx->textWidth(text, true), fy(v) + 4, text, true);
        }
        for (double t = -std::floor(sw.beforeS / tick + 1e-9) * tick; t <= sw.afterS + 1e-9; t += tick) {
            const auto text = jst::fmt::format("{:g}", std::abs(t) < 1e-9 ? 0.0 : t);
            ctx->text(fx(t) - ctx->textWidth(text, true) / 2, y1 + 16, text, true);
        }
        ctx->text(px0, y1 + 32, "Time (s)", true);
        auto xs = [&](size_t i) { return fx((double(i) - double(before)) / rate); };
        // Bands first, then the means over them.
        for (size_t r = 0; r < averages.size(); ++r) {
            const auto &a = averages[r].second;
            if (a.n < 2) continue;
            const auto c = rowColor(r);
            ctx->fillColor(c.r, c.g, c.b, .16);
            for (size_t i = 0; i < m && i < a.mean.size(); ++i) {
                const double w = (x1 - px0) / double(m - 1), ci = 1.96 * a.sem[i];
                ctx->fillRect(xs(i) - w / 2, fy(a.mean[i] + ci), w, fy(a.mean[i] - ci) - fy(a.mean[i] + ci));
            }
        }
        for (size_t r = 0; r < averages.size(); ++r) {
            const auto &a = averages[r].second;
            if (!a.n) continue;
            const auto c = rowColor(r);
            ctx->strokeColor(c.r, c.g, c.b, 1);
            for (size_t i = 0; i < a.mean.size(); ++i) {
                if (i) ctx->lineTo(xs(i), fy(a.mean[i]));
                else ctx->moveTo(xs(i), fy(a.mean[i]));
            }
            ctx->stroke();
        }
        // Legend: a swatch, the row and its n.
        double ly = y1 + 54;
        for (size_t r = 0; r < averages.size(); ++r) {
            const auto c = rowColor(r);
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(x0, ly - 9, 14, 3);
            ctx->fillColor(.85, .90, .92, 1);
            ctx->text(x0 + 20, ly, jst::fmt::format("{}  ·  n {}", averages[r].first, averages[r].second.n), true);
            ly += 16;
        }
        // Hover: the time and the nearest curve's mean and CI.
        if (mouseX >= px0 && mouseX < x1 && mouseY >= y0 && mouseY < y1) {
            const size_t i = std::min(m - 1, size_t(std::lround((mouseX - px0) / (x1 - px0) * double(m - 1))));
            size_t best = SIZE_MAX;
            for (size_t r = 0; r < averages.size(); ++r) {
                const auto &a = averages[r].second;
                if (!a.n || i >= a.mean.size()) continue;
                if (best == SIZE_MAX || std::abs(fy(a.mean[i]) - mouseY) < std::abs(fy(averages[best].second.mean[i]) - mouseY)) best = r;
            }
            ctx->strokeColor(.78, .82, .85, .7);
            line(ctx, mouseX, y0, mouseX, y1);
            ctx->stroke();
            if (best != SIZE_MAX) {
                const auto &a = averages[best].second;
                const auto c = rowColor(best);
                ctx->fillColor(0.055, 0.085, 0.105, 1); // over the page title
                ctx->fillRect(420, 4, width - 420, 30);
                ctx->fillColor(c.r, c.g, c.b, 1);
                label(ctx, 430, 25,
                      jst::fmt::format("{}  {}  {:+.3f} s  ·  {:.1f} µV{}  ·  n {}", waves ? "Slow osc." : "Spindles",
                                       averages[best].first, (double(i) - double(before)) / rate, a.mean[i],
                                       std::isfinite(a.sem[i]) ? jst::fmt::format(" ± {:.1f}", 1.96 * a.sem[i]) : "", a.n));
            }
        }
    }
    // The Waveforms page: the spindle and slow-wave averages and the phase histogram, side by side in
    // the kinds shown.
    void drawWaveforms() {
        ensureWindows();
        const double gap = 36;
        std::vector<int> panels;
        if (showSpindles()) panels.push_back(0);
        if (showSlowWaves()) panels.push_back(1), panels.push_back(2);
        const double width = (right - left - gap * double(panels.size() - 1)) / double(panels.size());
        for (size_t k = 0; k < panels.size(); ++k) {
            const double x0 = left + double(k) * (width + gap), x1 = x0 + width;
            if (panels[k] == 2) {
                const auto &choice = EEG::stageChoice(summaryStage);
                if (summaryLines(true, choice, SummarySet{})) {
                    const double radius = std::min(width / 2 - 50, double(bottom - plotTop - 260) / 2);
                    drawPhaseHistogram((x0 + x1) / 2, plotTop + 60 + radius, radius);
                }
            } else {
                drawAveragePanel(panels[k] == 1, x0, x1);
            }
        }
    }
    // E on the Waveforms page: <recording>-averages.csv, one line per kind, row and sample.
    void exportAverages() {
        if (!showEvents() || !eventsCollected || windowJob) {
            noteReview(windowJob ? "The event windows are still being read" : "Nothing to average yet");
            return;
        }
        const auto header = EEG::reviewHeader(sourcePath);
        const auto path = header.parent_path() / (header.stem().string() + "-averages.csv");
        auto temporary = path;
        temporary += ".tmp";
        const auto &choice = EEG::stageChoice(summaryStage);
        const std::string stage = stageSpans.empty() ? "Recording" : choice.label;
        size_t written = 0;
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) {
                noteReview("Averages not saved: cannot write in " + path.parent_path().string());
                return;
            }
            out << "Kind,Events,Stage,Row,N,Time,Mean,SD,SEM\n";
            auto number = [](double v) { return std::isfinite(v) ? jst::fmt::format("{:.6f}", v) : std::string(); };
            for (bool waves : {false, true}) {
                if (!(waves ? showSlowWaves() : showSpindles())) continue;
                const size_t before = (waves ? EEG::slowWaveWindow() : EEG::spindleWindow()).before(rate);
                for (const auto &[row, a] : rowAverages(waves)) {
                    for (size_t i = 0; i < a.mean.size(); ++i) {
                        out << (waves ? waveKind : spindleKind) << ',' << summaryEvents << ',' << EEG::csvField(stage) << ','
                            << EEG::csvField(row) << ',' << a.n << ',' << number((double(i) - double(before)) / rate) << ','
                            << number(a.mean[i]) << ',' << number(a.sd[i]) << ',' << number(a.sem[i]) << '\n';
                        ++written;
                    }
                }
            }
            if (!out) {
                noteReview("Averages not saved: cannot write " + temporary.filename().string());
                return;
            }
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (error) noteReview("Averages not saved: " + error.message());
        else noteReview(jst::fmt::format("Saved {} average samples to {}", written, path.filename().string()));
    }
    // --- Epoch average ---------------------------------------------------------------------------
    EEG::EpochSpec epochSpec() const {
        return {epochStart, epochEnd, baselineStart, baselineEnd, rejectUV};
    }
    // The conditions to average: the chosen markers (or all but stages and segments) grouped by
    // label, in label order, at most eight.
    std::vector<EEG::EpochCondition> epochConditions(std::string &note) const {
        const auto chosen = EEG::markerFilter(epochEvents, eventTypes, eventDescriptions, eventNames);
        std::vector<EEG::EpochCondition> all;
        for (size_t i = 0; i < positions.size(); ++i) {
            if (!chosen[i] || eventTypes[i] == "New Segment" || eventStages[i] != EEG::Stage::None) continue;
            const auto name = eventText(i);
            auto it = std::find_if(all.begin(), all.end(), [&](const auto &c) { return c.name == name; });
            if (it == all.end()) {
                all.push_back({name, {}});
                it = all.end() - 1;
            }
            it->onsets.push_back(positions[i]);
        }
        std::stable_sort(all.begin(), all.end(), [](const auto &a, const auto &b) { return a.name < b.name; });
        note.clear();
        if (all.size() > 8) {
            note = jst::fmt::format("{} more labels left out: choose them in Epoch events", all.size() - 8);
            all.resize(8);
        }
        return all;
    }
    // Starts a job whenever rows, filters, events or epoch settings change; collects its results.
    void ensureEpochs() {
        if (sourcePath.empty()) return;
        const auto spec = epochSpec();
        const std::string key = jst::fmt::format("{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}", channels, filter, highpassHz, lowpassHz,
                                                 notch, epochEvents, spec.startS, spec.endS, spec.baselineStartS,
                                                 spec.baselineEndS, spec.rejectUV);
        if (key != epochKey) {
            epochKey = key;
            epochJob.reset();
            epochResults.clear();
            epochError.clear();
            auto conditions = epochConditions(epochNote);
            if (conditions.empty() || rows.empty()) return;
            std::vector<EEG::FilterSpec> filters;
            std::vector<bool> rejects;
            for (const auto &row : rows) {
                filters.push_back(EEG::presetFilter(filter, row.kind, customFilter()));
                rejects.push_back(row.kind == EEG::Kind::EEG);
            }
            epochJob = std::make_unique<EEG::EpochJob>(sourcePath, rows, averaged, std::move(filters), std::move(rejects),
                                                       std::move(conditions), spec);
        }
        if (epochJob && epochJob->finished()) {
            epochError = epochJob->error();
            epochResults = epochJob->results();
            epochJob.reset();
            redraw = true;
        }
    }
    // Tiles of the rows page, in reading order, about twice as wide as high.
    std::vector<std::array<double, 4>> epochTiles() const {
        std::vector<std::array<double, 4>> tiles;
        const double x0 = left, x1 = right, y0 = plotTop + 14, y1 = bottom;
        if (epochExpanded >= 0) {
            tiles.push_back({x0, y0, x1, y1});
            return tiles;
        }
        const size_t n = rows.size();
        if (!n) return tiles;
        const size_t columns = std::clamp<size_t>(size_t(std::lround(std::sqrt(double(n) * (x1 - x0) / (2 * (y1 - y0))))), 1, n);
        const size_t lines = (n + columns - 1) / columns;
        const double w = (x1 - x0) / double(columns), h = (y1 - y0) / double(lines);
        for (size_t i = 0; i < n; ++i) {
            const double x = x0 + double(i % columns) * w, y = y0 + double(i / columns) * h;
            tiles.push_back({x + 3, y + 3, x + w - 3, y + h - 3});
        }
        return tiles;
    }
    // A µV limit for the averages shown: the largest |mean| ± SEM, rounded up to 1, 2 or 5 × 10^k.
    double epochLimit(const std::vector<size_t> &shownRows) const {
        double peak = 0;
        for (const auto &c : epochResults) {
            for (size_t r : shownRows) {
                if (r >= c.rows.size() || !c.rows[r].n) continue;
                const auto &a = c.rows[r];
                for (size_t i = 0; i < a.mean.size(); ++i) {
                    peak = std::max(peak, std::abs(a.mean[i]) + (std::isfinite(a.sem[i]) ? a.sem[i] : 0));
                }
            }
        }
        return niceCeiling(peak);
    }
    static double niceCeiling(double v) {
        if (!(v > 0)) return 1;
        const double p = std::pow(10, std::floor(std::log10(v)));
        for (double m : {1.0, 2.0, 5.0, 10.0}) {
            if (v <= m * p * (1 + 1e-9)) return m * p;
        }
        return 10 * p;
    }
    // One row's averages in a tile: the zero and event lines, a ±SEM band and the mean of each
    // condition; with axes, time and µV labels.
    void drawEpochTile(const std::array<double, 4> &tile, size_t r, double limit, bool axes) {
        auto ctx = context.get();
        const auto spec = epochSpec();
        const double x0 = tile[0] + (axes ? 40 : 0), x1 = tile[2], y0 = tile[1], y1 = tile[3] - (axes ? 22 : 0);
        const double polarity = negativeUp ? -1 : 1;
        auto fx = [&](double t) { return x0 + (x1 - x0) * (t - spec.startS) / (spec.endS - spec.startS); };
        auto fy = [&](double v) { return (y0 + y1) / 2 - polarity * v / limit * (y1 - y0) / 2; };
        ctx->strokeColor(.16, .22, .25, 1);
        outline(ctx, x0, y0, x1 - x0, y1 - y0);
        ctx->strokeColor(.30, .38, .42, 1);
        line(ctx, x0, fy(0), x1, fy(0));
        if (spec.startS < 0 && spec.endS > 0) line(ctx, fx(0), y0, fx(0), y1);
        ctx->stroke();
        if (axes) {
            ctx->fillColor(.62, .68, .72, 1);
            for (double v : {-limit, -limit / 2, 0.0, limit / 2, limit}) {
                const auto text = jst::fmt::format("{:g}", v);
                ctx->text(x0 - 6 - ctx->textWidth(text, true), fy(v) + 4, text, true);
            }
            const double step = majorStep(spec.endS - spec.startS) / 2;
            ctx->strokeColor(.20, .28, .31, 1);
            for (double t = std::ceil(spec.startS / step - 1e-9) * step; t <= spec.endS + 1e-9; t += step) {
                line(ctx, fx(t), y1, fx(t), y1 + 4);
                const auto text = jst::fmt::format("{:g}", std::abs(t) < 1e-9 ? 0.0 : t);
                ctx->text(fx(t) - ctx->textWidth(text, true) / 2, y1 + 16, text, true);
            }
            ctx->stroke();
        }
        ctx->save();
        ctx->clip(x0, y0, x1 - x0, y1 - y0);
        const double rate0 = rate;
        auto xs = [&](size_t i) { return fx((double(spec.first(rate0)) + double(i)) / rate0); };
        for (size_t c = 0; c < epochResults.size(); ++c) {
            if (r >= epochResults[c].rows.size()) continue;
            const auto &a = epochResults[c].rows[r];
            if (a.n < 2) continue;
            const auto col = rowColor(c);
            ctx->fillColor(col.r, col.g, col.b, .18);
            const double w = (x1 - x0) / double(std::max<size_t>(a.mean.size() - 1, 1));
            for (size_t i = 0; i < a.mean.size(); ++i) {
                const double top = fy(a.mean[i] + polarity * a.sem[i]), low = fy(a.mean[i] - polarity * a.sem[i]);
                ctx->fillRect(xs(i) - w / 2, std::min(top, low), w, std::abs(low - top));
            }
        }
        for (size_t c = 0; c < epochResults.size(); ++c) {
            if (r >= epochResults[c].rows.size()) continue;
            const auto &a = epochResults[c].rows[r];
            if (!a.n) continue;
            const auto col = rowColor(c);
            ctx->strokeColor(col.r, col.g, col.b, 1);
            for (size_t i = 0; i < a.mean.size(); ++i) {
                if (i) ctx->lineTo(xs(i), fy(a.mean[i]));
                else ctx->moveTo(xs(i), fy(a.mean[i]));
            }
            ctx->stroke();
        }
        ctx->restore();
        ctx->fillColor(.85, .90, .92, 1);
        ctx->text(x0 + 4, y0 + 13, rows[r].label, !axes);
    }
    // The butterfly page: per condition, every row's average in the condition's colour over the
    // global field power.
    void drawButterfly(double limit) {
        auto ctx = context.get();
        const auto spec = epochSpec();
        const size_t n = std::max<size_t>(epochResults.size(), 1), columns = std::min<size_t>(n, 4);
        const size_t lines = (n + columns - 1) / columns;
        const double x0 = left, y0 = plotTop + 14, w = (right - x0) / double(columns), h = (bottom - y0) / double(lines);
        const double polarity = negativeUp ? -1 : 1;
        double gfpTop = 0;
        for (const auto &c : epochResults) {
            for (double g : c.gfp) gfpTop = std::max(gfpTop, g);
        }
        gfpTop = niceCeiling(gfpTop);
        for (size_t c = 0; c < epochResults.size(); ++c) {
            const auto &cond = epochResults[c];
            const double px0 = x0 + double(c % columns) * w + 40, px1 = x0 + double(c % columns + 1) * w - 12;
            const double py0 = y0 + double(c / columns) * h + 4, py1 = py0 + (h - 40) * 0.68, gy0 = py1 + 8, gy1 = py0 + h - 40;
            auto fx = [&](double t) { return px0 + (px1 - px0) * (t - spec.startS) / (spec.endS - spec.startS); };
            auto fy = [&](double v) { return (py0 + py1) / 2 - polarity * v / limit * (py1 - py0) / 2; };
            auto gy = [&](double v) { return gy1 - v / gfpTop * (gy1 - gy0); };
            const auto col = rowColor(c);
            ctx->strokeColor(.16, .22, .25, 1);
            outline(ctx, px0, py0, px1 - px0, py1 - py0);
            outline(ctx, px0, gy0, px1 - px0, gy1 - gy0);
            ctx->strokeColor(.30, .38, .42, 1);
            line(ctx, px0, fy(0), px1, fy(0));
            if (spec.startS < 0 && spec.endS > 0) {
                line(ctx, fx(0), py0, fx(0), py1);
                line(ctx, fx(0), gy0, fx(0), gy1);
            }
            ctx->stroke();
            ctx->fillColor(.62, .68, .72, 1);
            for (double v : {-limit, 0.0, limit}) {
                const auto text = jst::fmt::format("{:g}", v);
                ctx->text(px0 - 6 - ctx->textWidth(text, true), fy(v) + 4, text, true);
            }
            ctx->text(px0 - 6 - ctx->textWidth("GFP", true), (gy0 + gy1) / 2 + 4, "GFP", true);
            const auto topText = jst::fmt::format("{:g}", gfpTop);
            ctx->text(px0 - 6 - ctx->textWidth(topText, true), gy0 + 8, topText, true);
            const double step = majorStep(spec.endS - spec.startS) / 2;
            for (double t = std::ceil(spec.startS / step - 1e-9) * step; t <= spec.endS + 1e-9; t += step) {
                const auto text = jst::fmt::format("{:g}", std::abs(t) < 1e-9 ? 0.0 : t);
                ctx->text(fx(t) - ctx->textWidth(text, true) / 2, gy1 + 15, text, true);
            }
            ctx->fillColor(col.r, col.g, col.b, 1);
            ctx->text(px0 + 4, py0 + 15, jst::fmt::format("{}  ·  n {}", cond.name, cond.kept));
            if (!cond.kept) continue;
            auto xs = [&](size_t i) { return fx((double(spec.first(rate)) + double(i)) / rate); };
            ctx->save();
            ctx->clip(px0, py0, px1 - px0, py1 - py0);
            ctx->strokeColor(col.r, col.g, col.b, .55);
            for (const auto &a : cond.rows) {
                for (size_t i = 0; i < a.mean.size(); ++i) {
                    if (i) ctx->lineTo(xs(i), fy(a.mean[i]));
                    else ctx->moveTo(xs(i), fy(a.mean[i]));
                }
                ctx->stroke();
            }
            ctx->restore();
            ctx->strokeColor(col.r, col.g, col.b, 1);
            for (size_t i = 0; i < cond.gfp.size(); ++i) {
                if (i) ctx->lineTo(xs(i), gy(cond.gfp[i]));
                else ctx->moveTo(xs(i), gy(cond.gfp[i]));
            }
            ctx->stroke();
            // Hover: time, GFP and the row whose average is nearest the pointer.
            if (mouseX >= px0 && mouseX < px1 && mouseY >= py0 && mouseY < gy1) {
                const size_t m = cond.gfp.size();
                const size_t i = std::min(m - 1, size_t(std::lround((mouseX - px0) / (px1 - px0) * double(m - 1))));
                size_t best = 0;
                for (size_t r = 1; r < cond.rows.size(); ++r) {
                    if (std::abs(fy(cond.rows[r].mean[i]) - mouseY) < std::abs(fy(cond.rows[best].mean[i]) - mouseY)) best = r;
                }
                ctx->strokeColor(.78, .82, .85, .7);
                line(ctx, mouseX, py0, mouseX, gy1);
                ctx->stroke();
                ctx->fillColor(0.055, 0.085, 0.105, 1);
                ctx->fillRect(420, 4, width - 420, 30);
                ctx->fillColor(col.r, col.g, col.b, 1);
                label(ctx, 430, 25,
                      jst::fmt::format("{}  {:+.3f} s  ·  GFP {:.2f} µV  ·  nearest {} {:.2f} µV", cond.name,
                                       (double(spec.first(rate)) + double(i)) / rate, cond.gfp[i], rows[best].label,
                                       cond.rows[best].mean[i]));
            }
        }
    }
    void drawEpochs() {
        auto ctx = context.get();
        ensureEpochs();
        const auto spec = epochSpec();
        ctx->fillColor(.85, .90, .92, 1);
        const std::string baselineText = spec.baselineEndS > spec.baselineStartS
                                             ? jst::fmt::format("baseline {:g} to {:g} s", spec.baselineStartS, spec.baselineEndS)
                                             : "no baseline";
        const std::string rejectText = spec.rejectUV > 0 ? jst::fmt::format("reject > {:g} µV p-p", spec.rejectUV) : "no rejection";
        label(ctx, 430, 25, jst::fmt::format("Epoch average  ·  {}  ·  {}  ·  {}", filterLabel(), baselineText, rejectText));
        auto message = [&](const std::string &text) {
            ctx->fillColor(.62, .68, .72, 1);
            label(ctx, left, plotTop + 30, text);
        };
        if (epochJob) return message(jst::fmt::format("Averaging epochs: {}%", int(100 * epochJob->progress())));
        if (!epochError.empty()) return message("Epochs not read: " + epochError);
        if (epochResults.empty()) {
            return message(epochEvents.empty() ? "No events to average in this recording."
                                               : "No markers match Epoch events \"" + epochEvents + "\".");
        }
        if (std::none_of(epochResults.begin(), epochResults.end(), [](const auto &c) { return c.kept > 0; })) {
            size_t rejected = 0;
            for (const auto &c : epochResults) rejected += c.rejected;
            message(rejected ? jst::fmt::format("All {} epochs exceed {:g} µV peak to peak: raise Reject above, or set it to 0 "
                                                "to keep every epoch.", rejected, spec.rejectUV)
                             : "No epoch fits in the recording.");
            if (!rejected) return;
        }
        // Legend: each condition's colour, epochs kept and why the others were not.
        double lx = left;
        for (size_t c = 0; c < epochResults.size(); ++c) {
            const auto &cond = epochResults[c];
            const auto col = rowColor(c);
            std::string text = jst::fmt::format("{}  n {} of {}", cond.name, cond.kept, cond.events);
            if (cond.rejected) text += jst::fmt::format(", {} rejected", cond.rejected);
            if (cond.outside) text += jst::fmt::format(", {} at edges or gaps", cond.outside);
            ctx->fillColor(col.r, col.g, col.b, 1);
            ctx->fillRect(lx, plotTop - 5, 14, 3);
            ctx->text(lx + 20, plotTop, text, true);
            lx += 20 + ctx->textWidth(text, true) + 24;
        }
        std::vector<size_t> all(rows.size());
        std::iota(all.begin(), all.end(), size_t(0));
        if (epochPage == "butterfly") {
            drawButterfly(epochLimit(all));
        } else {
            const auto tiles = epochTiles();
            const bool alone = epochExpanded >= 0 && size_t(epochExpanded) < rows.size();
            const double limit = alone ? epochLimit({size_t(epochExpanded)}) : epochLimit(all);
            for (size_t k = 0; k < tiles.size(); ++k) drawEpochTile(tiles[k], alone ? size_t(epochExpanded) : k, limit, alone);
            // Hover: the row, time and each condition's mean.
            for (size_t k = 0; k < tiles.size(); ++k) {
                const auto &t = tiles[k];
                const double x0 = t[0] + (alone ? 40 : 0);
                if (mouseX < x0 || mouseX >= t[2] || mouseY < t[1] || mouseY >= t[3]) continue;
                const size_t r = alone ? size_t(epochExpanded) : k;
                const size_t m = spec.size(rate);
                const size_t i = std::min(m - 1, size_t(std::lround((mouseX - x0) / (t[2] - x0) * double(m - 1))));
                std::string text = jst::fmt::format("{}  {:+.3f} s", rows[r].label, (double(spec.first(rate)) + double(i)) / rate);
                for (const auto &cond : epochResults) {
                    if (r < cond.rows.size() && cond.rows[r].n) text += jst::fmt::format("  ·  {} {:.2f} µV", cond.name, cond.rows[r].mean[i]);
                }
                ctx->fillColor(0.055, 0.085, 0.105, 1);
                ctx->fillRect(420, 4, width - 420, 30);
                ctx->fillColor(.85, .90, .92, 1);
                label(ctx, 430, 25, text);
                ctx->strokeColor(.78, .82, .85, .7);
                line(ctx, mouseX, t[1], mouseX, alone ? t[3] - 22 : t[3]);
                ctx->stroke();
            }
        }
        ctx->fillColor(.62, .68, .72, 1);
        label(ctx, left, bottom + 28,
              jst::fmt::format("Time from the event (s)  ·  bands: ±1 standard error  ·  {}{}{}",
                               epochPage == "butterfly" || epochExpanded >= 0
                                   ? std::string("µV")
                                   : jst::fmt::format("each tile ±{:g} µV", epochLimit(all)),
                               negativeUp ? ", negative up" : "", epochNote.empty() ? "" : "  ·  " + epochNote));
        const bool noted = !reviewNote.empty() && std::chrono::steady_clock::now() - reviewNoteAt < std::chrono::seconds(4);
        if (noted) ctx->fillColor(1, .86, .45, 1);
        label(ctx, left, bottom + 52,
              noted ? reviewNote
                    : epochPage == "butterfly" ? "Each condition's rows over its global field power  ·  E saves the averages as CSV"
                    : epochExpanded >= 0       ? "Click or Esc returns to all rows  ·  E saves the averages as CSV"
                                               : "Click a row to expand it  ·  E saves the averages as CSV");
    }
    void clickEpochs(double x, double y) {
        if (epochPage == "butterfly") return;
        if (epochExpanded >= 0) {
            epochExpanded = -1;
        } else {
            const auto tiles = epochTiles();
            for (size_t k = 0; k < tiles.size(); ++k) {
                if (x >= tiles[k][0] && x < tiles[k][2] && y >= tiles[k][1] && y < tiles[k][3]) epochExpanded = int(k);
            }
        }
        redraw = true;
    }
    // E on the epoch average: <recording>-epochs.csv, one line per condition, row and sample, and the
    // global field power as row GFP.
    void exportEpochs() {
        if (epochJob || epochResults.empty()) {
            noteReview(epochJob ? "The epochs are still being averaged" : "Nothing to save");
            return;
        }
        const auto header = EEG::reviewHeader(sourcePath);
        const auto path = header.parent_path() / (header.stem().string() + "-epochs.csv");
        auto temporary = path;
        temporary += ".tmp";
        const auto spec = epochSpec();
        size_t written = 0;
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) {
                noteReview("Averages not saved: cannot write in " + path.parent_path().string());
                return;
            }
            out << "Condition,Row,N,Rejected,Time,Mean,SD,SEM\n";
            auto number = [](double v) { return std::isfinite(v) ? jst::fmt::format("{:.6f}", v) : std::string(); };
            for (const auto &cond : epochResults) {
                if (!cond.kept) continue;
                auto time = [&](size_t i) { return number((double(spec.first(rate)) + double(i)) / rate); };
                for (size_t r = 0; r < cond.rows.size() && r < rows.size(); ++r) {
                    const auto &a = cond.rows[r];
                    for (size_t i = 0; i < a.mean.size(); ++i, ++written) {
                        out << EEG::csvField(cond.name) << ',' << EEG::csvField(rows[r].label) << ',' << a.n << ','
                            << cond.rejected << ',' << time(i) << ',' << number(a.mean[i]) << ',' << number(a.sd[i]) << ','
                            << number(a.sem[i]) << '\n';
                    }
                }
                for (size_t i = 0; i < cond.gfp.size(); ++i, ++written) {
                    out << EEG::csvField(cond.name) << ",GFP," << cond.kept << ',' << cond.rejected << ',' << time(i) << ','
                        << number(cond.gfp[i]) << ",,\n";
                }
            }
            if (!out) {
                noteReview("Averages not saved: cannot write " + temporary.filename().string());
                return;
            }
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (error) noteReview("Averages not saved: " + error.message());
        else noteReview(jst::fmt::format("Saved {} average samples to {}", written, path.filename().string()));
    }
    // --- Time-frequency (ERSP / ITC) -------------------------------------------------------------
    EEG::TfrSpec tfrSpec() const {
        EEG::TfrSpec s;
        s.startS = erspStart;
        s.endS = erspEnd;
        s.baselineStartS = erspBaselineStart;
        s.baselineEndS = erspBaselineEnd;
        s.rejectUV = rejectUV;
        s.freqMinHz = freqMinHz;
        s.freqMaxHz = freqMaxHz;
        s.cyclesPerHz = cyclesPerHz;
        return s;
    }
    // Starts a job whenever rows, filters, events or time-frequency settings change.
    void ensureTfr() {
        if (sourcePath.empty()) return;
        const auto s = tfrSpec();
        const std::string key =
            jst::fmt::format("{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}", channels, filter, highpassHz, lowpassHz, notch,
                             epochEvents, s.startS, s.endS, s.baselineStartS, s.baselineEndS, s.rejectUV, s.freqMinHz,
                             s.freqMaxHz, s.cyclesPerHz);
        if (key != tfrKey) {
            tfrKey = key;
            tfrJob.reset();
            tfrResults.clear();
            tfrError.clear();
            auto conditions = epochConditions(tfrNote);
            if (conditions.empty() || rows.empty()) return;
            std::vector<EEG::FilterSpec> filters;
            std::vector<bool> rejects;
            for (const auto &row : rows) {
                filters.push_back(EEG::presetFilter(filter, row.kind, customFilter()));
                rejects.push_back(row.kind == EEG::Kind::EEG);
            }
            tfrJob = std::make_unique<EEG::TfrJob>(sourcePath, rows, averaged, std::move(filters), std::move(rejects),
                                                   std::move(conditions), s);
        }
        if (tfrJob && tfrJob->finished()) {
            tfrError = tfrJob->error();
            tfrResults = tfrJob->results();
            tfrFreqs = tfrJob->frequencies();
            tfrTimes = tfrJob->times();
            tfrJob.reset();
            redraw = true;
        }
    }
    // Tiles: one per row and condition, the conditions of a row side by side where they fit.
    struct TfrTile {
        double x0, y0, x1, y1;
        size_t row, condition;
    };
    std::vector<TfrTile> tfrTiles() const {
        std::vector<TfrTile> tiles;
        const size_t conditions = tfrResults.size(), n = rows.size() * conditions;
        const double x0 = left, x1 = right - 70, y0 = plotTop + 14, y1 = bottom;
        if (!n) return tiles;
        if (tfrExpanded >= 0 && size_t(tfrExpanded) < n) {
            tiles.push_back({x0, y0, x1, y1, size_t(tfrExpanded) / conditions, size_t(tfrExpanded) % conditions});
            return tiles;
        }
        size_t columns = std::clamp<size_t>(size_t(std::lround(std::sqrt(double(n) * (x1 - x0) / (1.6 * (y1 - y0))))), 1, n);
        if (columns >= conditions) columns = std::min(n, std::max<size_t>(1, size_t(std::lround(double(columns) / double(conditions)))) * conditions);
        const size_t lines = (n + columns - 1) / columns;
        const double w = (x1 - x0) / double(columns), h = (y1 - y0) / double(lines);
        for (size_t i = 0; i < n; ++i) {
            const double x = x0 + double(i % columns) * w, y = y0 + double(i / columns) * h;
            tiles.push_back({x + 2, y + 2, x + w - 2, y + h - 2, i / conditions, i % conditions});
        }
        return tiles;
    }
    // The value of a cell on the current page: ERSP in dB or percent, or ITC.
    double tfrValue(const EEG::ConditionTfr &c, size_t r, size_t q, size_t j) const {
        if (r >= c.power.size() || c.power[r].empty()) return NAN;
        const size_t cell = q * tfrTimes.size() + j;
        if (erspPage == "itc") return c.itc[r][cell];
        return EEG::erspValue(c.power[r][cell], c.baseline[r][q], erspScale == "percent");
    }
    // Colour limit over the tiles shown: ITC from 0 to its largest value, the ERSP symmetric about 0
    // at the 98th percentile of |value|, each rounded up to 1, 2 or 5 × 10^k.
    double tfrLimit(const std::vector<TfrTile> &tiles) const {
        std::vector<double> values;
        for (const auto &t : tiles) {
            const auto &c = tfrResults[t.condition];
            for (size_t q = 0; q < tfrFreqs.size(); ++q) {
                for (size_t j = 0; j < tfrTimes.size(); ++j) {
                    const double v = tfrValue(c, t.row, q, j);
                    if (std::isfinite(v)) values.push_back(std::abs(v));
                }
            }
        }
        if (values.empty()) return 1;
        if (erspPage == "itc") return std::min(1.0, niceCeiling(*std::max_element(values.begin(), values.end())));
        const auto at = values.begin() + long(std::min(values.size() - 1, size_t(0.98 * double(values.size()))));
        std::nth_element(values.begin(), at, values.end());
        return niceCeiling(*at);
    }
    EEG::Color tfrColor(double v, double limit) const {
        return erspPage == "itc" ? waterfallColor(v / limit, false) : waterfallColor(0.5 + 0.5 * v / limit, true);
    }
    void drawTfrTile(const TfrTile &t, double limit, bool axes) {
        auto ctx = context.get();
        const auto s = tfrSpec();
        const double x0 = t.x0 + (axes ? 40 : 0), x1 = t.x1, y0 = t.y0 + (axes ? 0 : 16), y1 = t.y1 - (axes ? 22 : 0);
        const auto &c = tfrResults[t.condition];
        const size_t nf = tfrFreqs.size(), nt = tfrTimes.size();
        ctx->fillColor(.85, .90, .92, 1);
        const std::string name = rows[t.row].label + "  ·  " + c.name;
        if (!axes) ctx->text(t.x0 + 2, t.y0 + 12, name, true);
        if (x1 <= x0 + 2 || y1 <= y0 + 2 || !nf || !nt) return;
        if (t.row < c.power.size() && !c.power[t.row].empty()) {
            const int pw = std::max(1, int(std::lround((x1 - x0) * pixelScale)));
            const int ph = std::max(1, int(std::lround((y1 - y0) * pixelScale)));
            std::vector<uint8_t> pixels(size_t(pw) * size_t(ph) * 4);
            for (int y = 0; y < ph; ++y) {
                const size_t q = std::min(nf - 1, size_t((double(ph - y) - .5) / ph * double(nf)));
                for (int x = 0; x < pw; ++x) {
                    const size_t j = std::min(nt - 1, size_t((x + .5) / pw * double(nt)));
                    const double v = tfrValue(c, t.row, q, j);
                    const auto col = std::isfinite(v) ? tfrColor(v, limit) : EEG::Color{.055, .085, .105};
                    auto *p = pixels.data() + 4 * (size_t(y) * size_t(pw) + size_t(x));
                    p[0] = uint8_t(255 * std::clamp(col.r, 0., 1.));
                    p[1] = uint8_t(255 * std::clamp(col.g, 0., 1.));
                    p[2] = uint8_t(255 * std::clamp(col.b, 0., 1.));
                    p[3] = 255;
                }
            }
            ctx->image(pixels.data(), pw, ph, x0, y0, x1 - x0, y1 - y0);
        }
        // Time spans [times.front() - dt/2, times.back() + dt/2]; frequencies likewise in 1 Hz rows.
        const double dt = nt > 1 ? tfrTimes[1] - tfrTimes[0] : 1;
        const double ta = tfrTimes.front() - dt / 2, tb = tfrTimes.back() + dt / 2;
        const double fa = tfrFreqs.front() - .5, fb = tfrFreqs.back() + .5;
        auto fx = [&](double v) { return x0 + (x1 - x0) * (v - ta) / (tb - ta); };
        auto fy = [&](double f) { return y1 - (y1 - y0) * (f - fa) / (fb - fa); };
        ctx->strokeColor(.16, .22, .25, 1);
        outline(ctx, x0, y0, x1 - x0, y1 - y0);
        ctx->stroke();
        if (ta < 0 && tb > 0) {
            ctx->strokeColor(.92, .95, .97, .55);
            line(ctx, fx(0), y0, fx(0), y1);
            ctx->stroke();
        }
        if (!axes) return;
        ctx->fillColor(.62, .68, .72, 1);
        ctx->strokeColor(.20, .28, .31, 1);
        const double fstep = fb - fa > 30 ? 10 : fb - fa > 12 ? 5 : 2;
        for (double f = std::ceil(fa / fstep) * fstep; f <= fb; f += fstep) {
            line(ctx, x0 - 4, fy(f), x0, fy(f));
            const auto text = jst::fmt::format("{:g}", f);
            ctx->text(x0 - 7 - ctx->textWidth(text, true), fy(f) + 4, text, true);
        }
        const double step = majorStep(s.endS - s.startS) / 2;
        for (double v = std::ceil(s.startS / step - 1e-9) * step; v <= s.endS + 1e-9; v += step) {
            line(ctx, fx(v), y1, fx(v), y1 + 4);
            const auto text = jst::fmt::format("{:g}", std::abs(v) < 1e-9 ? 0.0 : v);
            ctx->text(fx(v) - ctx->textWidth(text, true) / 2, y1 + 16, text, true);
        }
        ctx->stroke();
        ctx->fillColor(.85, .90, .92, 1);
        ctx->text(x0 + 6, y0 + 16, name, false);
    }
    void drawTfr() {
        auto ctx = context.get();
        ensureTfr();
        const auto s = tfrSpec();
        const bool itc = erspPage == "itc", percent = erspScale == "percent";
        ctx->fillColor(.85, .90, .92, 1);
        const std::string rejectText = s.rejectUV > 0 ? jst::fmt::format("reject > {:g} µV p-p", s.rejectUV) : "no rejection";
        label(ctx, 430, 25,
              jst::fmt::format("{}  ·  Morlet {:g}–{:g} Hz, {:g} cycles per Hz  ·  {}  ·  {}",
                               itc ? "Inter-trial coherence" : "ERSP", s.freqMinHz, s.freqMaxHz, s.cyclesPerHz,
                               filterLabel(), rejectText));
        auto message = [&](const std::string &text) {
            ctx->fillColor(.62, .68, .72, 1);
            label(ctx, left, plotTop + 30, text);
        };
        if (tfrJob) return message(jst::fmt::format("Computing wavelets: {}%", int(100 * tfrJob->progress())));
        if (!tfrError.empty()) return message("Time-frequency not computed: " + tfrError);
        if (tfrResults.empty()) {
            return message(epochEvents.empty() ? "No events in this recording."
                                               : "No markers match Epoch events \"" + epochEvents + "\".");
        }
        if (std::none_of(tfrResults.begin(), tfrResults.end(), [](const auto &c) { return c.kept > 0; })) {
            size_t rejected = 0;
            for (const auto &c : tfrResults) rejected += c.rejected;
            return message(rejected ? jst::fmt::format("All {} epochs exceed {:g} µV peak to peak: raise Reject above, or set it "
                                                       "to 0 to keep every epoch.", rejected, s.rejectUV)
                                    : "No epoch fits in the recording with half a wavelet on either side.");
        }
        const bool noBaseline = std::none_of(tfrResults.begin(), tfrResults.end(), [](const auto &c) {
            return std::any_of(c.baseline.begin(), c.baseline.end(),
                               [](const auto &b) { return !b.empty() && std::isfinite(b.front()); });
        });
        if (!itc && noBaseline) return message("Set a baseline inside the epoch to see the power change.");
        // Legend: epochs kept per condition and why the others were not.
        double lx = left;
        ctx->fillColor(.85, .90, .92, 1);
        for (const auto &cond : tfrResults) {
            std::string text = jst::fmt::format("{}  n {} of {}", cond.name, cond.kept, cond.events);
            if (cond.rejected) text += jst::fmt::format(", {} rejected", cond.rejected);
            if (cond.outside) text += jst::fmt::format(", {} at edges or gaps", cond.outside);
            ctx->text(lx, plotTop, text, true);
            lx += ctx->textWidth(text, true) + 24;
        }
        const auto tiles = tfrTiles();
        const bool alone = tfrExpanded >= 0 && tiles.size() == 1;
        const double limit = tfrLimit(tiles);
        for (const auto &t : tiles) drawTfrTile(t, limit, alone);
        // Colour bar at the right.
        const double bx = right - 52, by0 = plotTop + 30, by1 = bottom - 10;
        for (int i = 0; i < 100; ++i) {
            const double v = itc ? limit * (i + .5) / 100 : -limit + 2 * limit * (i + .5) / 100;
            const auto col = tfrColor(v, limit);
            ctx->fillColor(col.r, col.g, col.b, 1);
            ctx->fillRect(bx, by1 - (by1 - by0) * (i + 1) / 100, 12, (by1 - by0) / 100 + .5);
        }
        ctx->fillColor(.62, .68, .72, 1);
        const std::string unit = itc ? "" : percent ? " %" : " dB";
        for (double f : {0.0, 0.5, 1.0}) {
            const double v = itc ? limit * f : -limit + 2 * limit * f;
            ctx->text(bx + 16, by1 - (by1 - by0) * f + 4, (itc || f == 0.5 ? jst::fmt::format("{:g}{}", std::abs(v), unit) : jst::fmt::format("{:+g}{}", v, unit)), true);
        }
        ctx->text(bx - 6, by0 - 8, itc ? "ITC" : percent ? "% change" : "dB change", true);
        // Hover: the tile's row and condition, time, frequency and the cell's values.
        for (const auto &t : tiles) {
            const double x0 = t.x0 + (alone ? 40 : 0), y0 = t.y0 + (alone ? 0 : 16), y1 = t.y1 - (alone ? 22 : 0);
            if (mouseX < x0 || mouseX >= t.x1 || mouseY < y0 || mouseY >= y1 || tfrTimes.empty() || tfrFreqs.empty()) continue;
            const auto &c = tfrResults[t.condition];
            if (t.row >= c.power.size() || c.power[t.row].empty()) continue;
            const size_t j = std::min(tfrTimes.size() - 1, size_t((mouseX - x0) / (t.x1 - x0) * double(tfrTimes.size())));
            const size_t q = std::min(tfrFreqs.size() - 1, size_t((y1 - mouseY) / (y1 - y0) * double(tfrFreqs.size())));
            const size_t cell = q * tfrTimes.size() + j;
            const double ersp = EEG::erspValue(c.power[t.row][cell], c.baseline[t.row][q], percent);
            const std::string text = jst::fmt::format(
                "{} · {}  {:+.3f} s  {:g} Hz  ·  {}  ·  power {:.3g} µV²  ·  ITC {:.2f}", rows[t.row].label, c.name,
                tfrTimes[j], tfrFreqs[q],
                !std::isfinite(ersp) ? std::string("no baseline") : percent ? jst::fmt::format("{:+.0f} %", ersp) : jst::fmt::format("{:+.2f} dB", ersp),
                c.power[t.row][cell], c.itc[t.row][cell]);
            ctx->fillColor(0.055, 0.085, 0.105, 1);
            ctx->fillRect(420, 4, width - 420, 30);
            ctx->fillColor(.85, .90, .92, 1);
            label(ctx, 430, 25, text);
        }
        ctx->fillColor(.62, .68, .72, 1);
        const std::string baselineText = s.baselineEndS > s.baselineStartS
                                             ? jst::fmt::format("baseline {:g} to {:g} s", s.baselineStartS, s.baselineEndS)
                                             : "no baseline";
        label(ctx, left, bottom + 28,
              jst::fmt::format("Time from the event (s)  ·  frequency (Hz)  ·  {}  ·  colours to {}{}{}",
                               itc ? "phase consistency across epochs, 0 to 1" : baselineText,
                               itc ? jst::fmt::format("{:g}", limit) : jst::fmt::format("±{:g}{}", limit, unit),
                               "", tfrNote.empty() ? "" : "  ·  " + tfrNote));
        const bool noted = !reviewNote.empty() && std::chrono::steady_clock::now() - reviewNoteAt < std::chrono::seconds(4);
        if (noted) ctx->fillColor(1, .86, .45, 1);
        label(ctx, left, bottom + 52,
              noted ? reviewNote
                    : alone ? "Click or Esc returns to all tiles  ·  E saves power, ERSP and ITC as CSV"
                            : "Click a tile to expand it  ·  E saves power, ERSP and ITC as CSV");
    }
    void clickTfr(double x, double y) {
        if (tfrExpanded >= 0) {
            tfrExpanded = -1;
        } else {
            const auto tiles = tfrTiles();
            for (size_t k = 0; k < tiles.size(); ++k) {
                if (x >= tiles[k].x0 && x < tiles[k].x1 && y >= tiles[k].y0 && y < tiles[k].y1) {
                    tfrExpanded = int(tiles[k].row * tfrResults.size() + tiles[k].condition);
                }
            }
        }
        redraw = true;
    }
    // E on the time-frequency display: <recording>-ersp.csv, one line per condition, row, frequency
    // and time with the average power, the ERSP in dB and percent, and the ITC.
    void exportTfr() {
        if (tfrJob || tfrResults.empty()) {
            noteReview(tfrJob ? "The wavelets are still being computed" : "Nothing to save");
            return;
        }
        const auto header = EEG::reviewHeader(sourcePath);
        const auto path = header.parent_path() / (header.stem().string() + "-ersp.csv");
        auto temporary = path;
        temporary += ".tmp";
        size_t written = 0;
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) {
                noteReview("Time-frequency not saved: cannot write in " + path.parent_path().string());
                return;
            }
            out << "Condition,Row,N,Rejected,Frequency,Time,Power,dB,Percent,ITC\n";
            auto number = [](double v) { return std::isfinite(v) ? jst::fmt::format("{:.6g}", v) : std::string(); };
            for (const auto &cond : tfrResults) {
                if (!cond.kept) continue;
                for (size_t r = 0; r < cond.power.size() && r < rows.size(); ++r) {
                    const auto prefix = EEG::csvField(cond.name) + ',' + EEG::csvField(rows[r].label) + ',' +
                                        std::to_string(cond.kept) + ',' + std::to_string(cond.rejected) + ',';
                    for (size_t q = 0; q < tfrFreqs.size(); ++q) {
                        for (size_t j = 0; j < tfrTimes.size(); ++j, ++written) {
                            const size_t cell = q * tfrTimes.size() + j;
                            const double p = cond.power[r][cell], b = cond.baseline[r][q];
                            out << prefix << jst::fmt::format("{:g}", tfrFreqs[q]) << ',' << jst::fmt::format("{:.6f}", tfrTimes[j])
                                << ',' << number(p) << ',' << number(EEG::erspValue(p, b, false)) << ','
                                << number(EEG::erspValue(p, b, true)) << ',' << number(cond.itc[r][cell]) << '\n';
                        }
                    }
                }
            }
            if (!out) {
                noteReview("Time-frequency not saved: cannot write " + temporary.filename().string());
                return;
            }
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (error) noteReview("Time-frequency not saved: " + error.message());
        else noteReview(jst::fmt::format("Saved {} time-frequency cells to {}", written, path.filename().string()));
    }
    void drawSummary() {
        auto ctx = context.get();
        ensureEvents();
        if (eventJob) eventPercent = int(100 * eventJob->progress());
        const bool staged = !stageSpans.empty();
        const auto &choice = EEG::stageChoice(summaryStage);
        const char *setName = summaryEvents == "accepted"   ? "accepted and added events"
                              : summaryEvents == "detected" ? "all detected events"
                                                            : "events not rejected";
        ctx->fillColor(.85, .90, .92, 1);
        label(ctx, 430, 25, jst::fmt::format("Sleep event summary  ·  {}  ·  {}  ·  {}",
                                            summaryPage == "waveforms" ? "Waveforms" : "Tables",
                                            staged ? choice.label : "whole recording (no sleep stages)", setName));
        auto message = [&](const std::string &text) { label(ctx, left, plotTop + 30, text); };
        if (!showEvents()) return message("Turn on Spindle candidates or Slow oscillations to summarise them.");
        if (!eventJob) return message("No EEG rows to search.");
        if (!eventsCollected) return message(jst::fmt::format("Searching the recording: {}%", int(100 * eventJob->progress())));
        if (auto error = eventJob->error(); !error.empty()) return message("Search failed: " + error);
        if (summaryPage == "waveforms") {
            drawWaveforms();
        } else {
            double y = plotTop - 4;
            if (showSpindles()) y = drawSummaryTable(false, y) + 22;
            if (showSlowWaves()) drawSummaryTable(true, y);
        }
        // Notes along the bottom; a fresh export note replaces the first.
        std::string density;
        if (!staged) {
            density = jst::fmt::format("Densities per minute of the recording ({:.1f} min)", frames / rate / 60);
        } else if (choice.stages.empty()) {
            density = "Densities per minute of the stages searched (spindles N1–N3, slow oscillations N2–N3)";
        } else {
            density = jst::fmt::format("Densities per minute of {} ({:.1f} min)", choice.label,
                                       EEG::stageMinutes(stageSpans, choice.stages, {}, frames, rate));
        }
        ctx->fillColor(.62, .68, .72, 1);
        const bool waveforms = summaryPage == "waveforms";
        label(ctx, left, bottom + 28,
              waveforms ? jst::fmt::format("Unfiltered signal of each row at {:g} Hz, as in YASA;  bands: 95% confidence "
                                           "interval of the mean",
                                           rate)
                        : density + ";  All rows: the mean density over rows, and every row's events pooled");
        const bool noted = !reviewNote.empty() && std::chrono::steady_clock::now() - reviewNoteAt < std::chrono::seconds(4);
        if (noted) ctx->fillColor(1, .86, .45, 1);
        label(ctx, left, bottom + 52,
              noted ? reviewNote
              : waveforms ? "Added events are aligned on the peak or trough found in their span  ·  E saves the averages as CSV"
                          : "Added events count in Count, Per min and Duration only  ·  E saves the summary as CSV");
    }
    // E in the summary: <recording>-summary.csv with every kind shown, stage choice and row.
    void exportSummary() {
        if (!showEvents() || !eventsCollected) {
            noteReview("Nothing to summarise yet");
            return;
        }
        const auto header = EEG::reviewHeader(sourcePath);
        const auto path = header.parent_path() / (header.stem().string() + "-summary.csv");
        std::vector<std::string> measures{"Duration", "Frequency", "Amplitude", "RMS", "RelPower",
                                          "ValNegPeak", "ValPosPeak", "PTP", "Slope"};
        std::vector<std::string> columns{"Kind", "Events", "Stage", "Row", "Count", "Density", "Minutes"};
        for (const auto &m : measures) {
            columns.push_back(m);
            columns.push_back(m + "_SD");
        }
        for (const char *c : {"PhaseAtSigmaPeak", "PhaseR", "Coupled", "ndPACSignificant", "WithSpindle"}) columns.push_back(c);
        auto number = [](double v, int digits) { return std::isfinite(v) ? jst::fmt::format("{:.{}f}", v, digits) : std::string(); };
        const bool staged = !stageSpans.empty();
        auto temporary = path;
        temporary += ".tmp";
        size_t written = 0;
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) {
                noteReview("Summary not saved: cannot write in " + path.parent_path().string());
                return;
            }
            for (size_t i = 0; i < columns.size(); ++i) out << (i ? "," : "") << columns[i];
            out << "\n";
            for (bool waves : {false, true}) {
                if (!(waves ? showSlowWaves() : showSpindles())) continue;
                const auto set = summarySet(waves);
                const auto &names = summaryMeasures(waves);
                std::vector<EEG::StageChoice> choices;
                if (staged) choices = EEG::stageChoices();
                else choices.push_back({"recording", "Recording", {}});
                for (const auto &choice : choices) {
                    double minutes = 0;
                    const auto lines = summaryLines(waves, choice, set, &minutes);
                    if (!lines) continue;
                    for (const auto &l : *lines) {
                        std::map<std::string, std::string> v{
                            {"Kind", waves ? waveKind : spindleKind}, {"Events", summaryEvents}, {"Stage", choice.label},
                            {"Row", l.row}, {"Count", std::to_string(l.count)}, {"Density", number(l.density, 4)},
                            {"Minutes", number(minutes, 2)}};
                        for (size_t m = 0; m < names.size(); ++m) {
                            v[names[m]] = l.measures[m].n ? number(l.measures[m].mean, 6) : "";
                            v[names[m] + "_SD"] = number(l.measures[m].sd, 6);
                        }
                        if (waves) {
                            v["Coupled"] = std::to_string(l.phase.n);
                            v["WithSpindle"] = std::to_string(l.withSpindle);
                            if (l.phase.n) {
                                v["PhaseAtSigmaPeak"] = number(l.phase.mean, 6);
                                v["PhaseR"] = number(l.phase.r, 6);
                                v["ndPACSignificant"] = std::to_string(l.significant);
                            }
                        }
                        for (size_t i = 0; i < columns.size(); ++i) {
                            auto it = v.find(columns[i]);
                            out << (i ? "," : "") << EEG::csvField(it == v.end() ? "" : it->second);
                        }
                        out << "\n";
                        ++written;
                    }
                }
            }
            if (!out) {
                noteReview("Summary not saved: cannot write " + temporary.filename().string());
                return;
            }
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (error) noteReview("Summary not saved: " + error.message());
        else noteReview(jst::fmt::format("Saved {} summary lines to {}", written, path.filename().string()));
    }

    // Spindles and slow waves are searched for the trace view's marks and for the summary.
    bool showSpindles() const { return spindles && (display == "traces" || display == "summary") && !sourcePath.empty(); }
    bool showSlowWaves() const { return slowWaves && (display == "traces" || display == "summary") && !sourcePath.empty(); }
    bool showEvents() const { return showSpindles() || showSlowWaves(); }
    static constexpr EEG::Color spindleColor{1.0, .58, .20};
    static constexpr EEG::Color waveColor{.96, .38, .86};
    // (Re)starts the spindle and slow-wave search when the EEG rows change, and collects its results
    // once finished.
    void ensureEvents() {
        if (!showEvents()) {
            return;
        }
        std::vector<EEG::SpindleRow> chosen;
        std::string key = jst::fmt::format("stages {};", stageSpans.size());
        for (size_t r = 0; r < rows.size() && chosen.size() < 8; ++r) {
            if (rows[r].kind != EEG::Kind::EEG) continue;
            chosen.push_back({r, rows[r]});
            key += jst::fmt::format("{}={}{};", r, rows[r].label, rows[r].minusAverage ? "~avg" : "");
            for (auto [c, w] : rows[r].terms) key += jst::fmt::format("{}:{};", c, w);
        }
        if (key != eventKey || !eventJob) {
            eventJob.reset();
            spindleFound.clear();
            waveFound.clear();
            spindleTrack = {};
            waveTrack = {};
            eventsCollected = false;
            eventPercent = -1;
            eventKey = key;
            if (!chosen.empty()) {
                eventJob = std::make_unique<EEG::SleepEventJob>(sourcePath, chosen, averaged, stageSpans);
            }
        }
        if (eventJob && !eventsCollected && eventJob->finished()) {
            spindleFound = eventJob->spindles();
            waveFound = eventJob->slowWaves();
            eventBinWidth = EEG::spindleBinFrames(frames, rate);
            const auto spans = eventJob->staged() ? stageSpans : std::vector<EEG::StageSpan>{};
            // The density strips count detected events only; stepping also visits added ones (regroup).
            auto fill = [&](EventTrack &track, const std::vector<EEG::SpindleGroup> &detected, bool withN1) {
                track.bins = EEG::spindleDensity(detected, spans, frames, eventBinWidth, withN1);
                // A fixed scale per recording, from bins searched for at least half their length, so
                // a short final bin with one event does not set it.
                double peak = 0;
                for (const auto &bin : track.bins) {
                    if (2 * bin.searched >= eventBinWidth) peak = std::max(peak, bin.perMinute(rate));
                }
                track.scale = std::max(5.0, std::ceil(peak));
            };
            fill(spindleTrack, EEG::groupSpindles(spindleFound), true);
            fill(waveTrack, EEG::groupEvents(waveFound), false);
            eventsCollected = true;
            regroup(false);
            regroup(true);
        }
    }
    // The group last stepped to, while it is in the window.
    static const EEG::SpindleGroup *currentGroup(const EventTrack &track, U64 first, U64 valid) {
        if (!track.current || *track.current >= track.groups.size()) return nullptr;
        const auto &g = track.groups[*track.current];
        return EEG::spindleGroupVisible(g, first, valid) ? &g : nullptr;
    }
    // Candidates as shaded spans on their own row, with a bar along the row's lower edge. Those in
    // the group last stepped to are shaded more strongly and outlined.
    void drawSpindles(U64 first, U64 valid, U64 stride, double rowHeight) {
        auto ctx = context.get();
        const auto *current = currentGroup(spindleTrack, first, valid);
        for (const auto &sp : spindleFound) {
            if (sp.display >= rows.size() || sp.first >= first + valid || sp.first + sp.length <= first) continue;
            const double x0 = left + double(std::max(first, sp.first) - first) * (right - left) / stride;
            const double x1 = left + double(std::min(first + valid, sp.first + sp.length) - first) * (right - left) / stride;
            const double y0 = top + sp.display * rowHeight;
            const bool chosen = current && sp.first >= current->first && sp.first < current->last;
            // Rejected candidates are grey and fainter; accepted and rejected ones carry a ✓ or ✗.
            const auto verdict = verdictOf(sp);
            const auto c = verdict == EEG::Verdict::Rejected ? EEG::Color{.55, .58, .62} : spindleColor;
            const double fade = verdict == EEG::Verdict::Rejected ? .6 : 1;
            ctx->fillColor(c.r, c.g, c.b, (chosen ? .34 : .16) * fade);
            ctx->fillRect(x0, y0, x1 - x0, rowHeight);
            ctx->fillColor(c.r, c.g, c.b, .9 * fade);
            if (chosen) ctx->fillRect(x0, y0 + 1, x1 - x0, 1);
            ctx->fillRect(x0, y0 + rowHeight - 4, x1 - x0, 3);
            if (sp.first >= first) ctx->fillRect(x0, y0 + 2, 1, rowHeight - 3);
            if (sp.first + sp.length <= first + valid) ctx->fillRect(x1 - 1, y0 + 2, 1, rowHeight - 3);
            if (verdict != EEG::Verdict::Unreviewed && x1 - x0 > 12) drawVerdictMark(verdict, x0 + 3, y0 + 4, c);
        }
    }
    // Slow waves as a faint span on their own row with a bar along the row's top edge, solid over the
    // negative half (start to the middle crossing) and lighter over the positive half, so a spindle
    // (bottom edge) riding the up-state shows both. The group last stepped to gets edge lines.
    void drawSlowWaves(U64 first, U64 valid, U64 stride, double rowHeight) {
        auto ctx = context.get();
        const auto *current = currentGroup(waveTrack, first, valid);
        auto x = [&](U64 frame) {
            return left + double(std::clamp(frame, first, first + valid) - first) * (right - left) / stride;
        };
        for (const auto &w : waveFound) {
            const U64 end = w.first + w.length;
            if (w.display >= rows.size() || w.first >= first + valid || end <= first) continue;
            const double x0 = x(w.first), xm = x(w.mid), x1 = x(end), y0 = top + w.display * rowHeight;
            const bool chosen = current && w.first >= current->first && w.first < current->last;
            const auto verdict = verdictOf(w);
            const auto c = verdict == EEG::Verdict::Rejected ? EEG::Color{.55, .58, .62} : waveColor;
            const double fade = verdict == EEG::Verdict::Rejected ? .6 : 1;
            ctx->fillColor(c.r, c.g, c.b, (chosen ? .26 : .10) * fade);
            ctx->fillRect(x0, y0, x1 - x0, rowHeight);
            ctx->fillColor(c.r, c.g, c.b, .95 * fade);
            ctx->fillRect(x0, y0 + 1, xm - x0, 3);
            ctx->fillColor(c.r, c.g, c.b, .5 * fade);
            ctx->fillRect(xm, y0 + 1, x1 - xm, 3);
            if (chosen) {
                ctx->fillColor(c.r, c.g, c.b, .95 * fade);
                if (w.first >= first) ctx->fillRect(x0, y0 + 1, 1, rowHeight - 2);
                if (end <= first + valid) ctx->fillRect(x1 - 1, y0 + 1, 1, rowHeight - 2);
            }
            if (verdict != EEG::Verdict::Unreviewed && x1 - x0 > 12) drawVerdictMark(verdict, x0 + 3, y0 + 6, c);
        }
    }
    // A tick from the row top at each slow wave's sigma (12-16 Hz) peak within ±1 s of its trough,
    // solid when the coupling is significant; drawn over the spindles, which often cover it.
    void drawSigmaTicks(U64 first, U64 valid, U64 stride, double rowHeight) {
        auto ctx = context.get();
        for (const auto &w : waveFound) {
            if (!w.wave.coupling || w.display >= rows.size() || w.sigmaPeak < first || w.sigmaPeak >= first + valid) continue;
            const double fade = verdictOf(w) == EEG::Verdict::Rejected ? .6 : 1;
            ctx->fillColor(1, 1, 1, (w.wave.ndPAC > 0 ? .95 : .4) * fade);
            ctx->fillRect(left + double(w.sigmaPeak - first) * (right - left) / stride - 1, top + w.display * rowHeight + 1, 2, 9);
        }
    }
    // Circular mean of the slow-wave phase at the sigma peak, its consistency R (0 = spread evenly,
    // 1 = always the same phase) and how many waves have a spindle with them, over waves whose
    // negative peak falls in [a, b).
    struct CouplingSummary {
        size_t waves = 0, withPhase = 0, withSpindle = 0;
        double phase = 0, r = 0;
    };
    CouplingSummary couplingIn(U64 a, U64 b) const {
        CouplingSummary out;
        double c = 0, s = 0;
        for (const auto &w : waveFound) {
            if (w.negPeak < a || w.negPeak >= b) continue;
            ++out.waves;
            out.withSpindle += w.withSpindle;
            if (!w.wave.coupling) continue;
            ++out.withPhase;
            c += std::cos(w.wave.phase);
            s += std::sin(w.wave.phase);
        }
        if (out.withPhase) {
            out.phase = std::atan2(s, c);
            out.r = std::hypot(c, s) / double(out.withPhase);
        }
        return out;
    }
    // A slow-wave phase as degrees from the positive (up-state) peak: 0 is the peak, ±180 the trough.
    static std::string phaseText(double radians) {
        const int degrees = int(std::lround(radians * 180 / std::numbers::pi));
        return degrees == 0 ? "at the up-peak" : jst::fmt::format("{}° {} up-peak", std::abs(degrees), degrees < 0 ? "before" : "after");
    }
    // "σ peak 25° after up-peak, R 0.47 · 12% with spindle"; compact: "σ +25°, R 0.47".
    static std::string couplingText(const CouplingSummary &c, bool compact = false) {
        if (!c.waves) return "";
        if (compact) {
            return c.withPhase ? jst::fmt::format("σ {:+.0f}°, R {:.2f}", c.phase * 180 / std::numbers::pi, c.r) : "";
        }
        std::string text = c.withPhase ? jst::fmt::format("σ peak {}, R {:.2f}", phaseText(c.phase), c.r) : "";
        return text + (text.empty() ? "" : " · ") +
               jst::fmt::format("{:.0f}% with spindle", 100.0 * double(c.withSpindle) / double(c.waves));
    }
    const EEG::SpindleCandidate *spindleAt(size_t row, U64 frame) const {
        for (const auto &sp : spindleFound) {
            if (sp.display == row && frame >= sp.first && frame < sp.first + sp.length) return &sp;
        }
        return nullptr;
    }
    const EEG::SlowWaveCandidate *slowWaveAt(size_t row, U64 frame) const {
        for (const auto &w : waveFound) {
            if (w.display == row && frame >= w.first && frame < w.first + w.length) return &w;
        }
        return nullptr;
    }
    // "Spindles: searching 40%", or the counts in the window and in the recording, for each kind shown.
    std::string eventStatus(U64 first, U64 valid, bool coupling = true) const {
        if (!showEvents()) return "";
        const std::string what = showSpindles() && showSlowWaves() ? "Spindles and slow waves"
                                 : showSpindles()                  ? "Spindles"
                                                                   : "Slow waves";
        if (!eventJob) return what + ": no EEG rows";
        if (!eventsCollected) return jst::fmt::format("{}: searching {}%", what, int(100 * eventJob->progress()));
        if (auto error = eventJob->error(); !error.empty()) return what + " unavailable: " + error;
        std::string status;
        auto add = [&](const char *name, const auto &found, const EventTrack &track, const char *stages, bool waves) {
            size_t inWindow = 0;
            for (const auto &e : found) inWindow += e.first < first + valid && e.first + e.length > first;
            // Compact, so both kinds fit on the line; the density strips show which stages were searched.
            (void)stages;
            std::string part = jst::fmt::format("{} {} here of {}", name, inWindow, found.size());
            if (currentGroup(track, first, valid)) {
                part += jst::fmt::format(" · {}/{}", *track.current + 1, track.groups.size());
            }
            part += reviewCounts(waves);
            if (waves && coupling && !found.empty()) part += " · " + couplingText(couplingIn(0, frames));
            status += (status.empty() ? "" : "   ·   ") + part;
        };
        if (showSpindles()) add("Spindles", spindleFound, spindleTrack, "N1–N3", false);
        if (showSlowWaves()) add("SO", waveFound, waveTrack, "N2–N3", true);
        if (!reviewError.empty()) status += "   ·   " + reviewError;
        return status;
    }
    static std::string stageText(EEG::Stage stage) {
        if (stage == EEG::Stage::None) return "not scored";
        if (stage == EEG::Stage::Unscored) return "unscored";
        return std::string("Stage ") + EEG::stageName(stage);
    }
    bool showHypnogram() const { return hypnogram && display == "traces" && !stageSpans.empty(); }
    int hypnogramTop() const { return showOverview() ? stripBottom + 8 : stripTop; }
    // The spindle density strip, then the slow-wave one, under the hypnogram or the overview.
    int densityTop() const {
        return showHypnogram() ? hypnogramTop() + hypnogramHeight + 8 : showOverview() ? stripBottom + 8 : stripTop;
    }
    int waveDensityTop() const { return densityTop() + (showSpindles() ? densityShift : 0); }
    // Whether a point lies on a whole-recording strip (overview, hypnogram, spindle or slow-wave
    // density), which seeks on click.
    bool overStrips(double x, double y) const {
        if (display != "traces" || x < left || x >= right) return false;
        return (showOverview() && y >= stripTop && y < stripBottom) ||
               (showHypnogram() && y >= hypnogramTop() && y < hypnogramTop() + hypnogramHeight) ||
               (showSpindles() && y >= densityTop() && y < densityTop() + densityHeight) ||
               (showSlowWaves() && y >= waveDensityTop() && y < waveDensityTop() + densityHeight);
    }
    // (Re)starts the background spectrogram when the rows it averages change.
    void ensureOverview() {
        if (!showOverview()) {
            return;
        }
        std::vector<Row> chosen;
        for (const auto &row : rows) {
            if (row.kind == EEG::Kind::EEG && chosen.size() < 6) chosen.push_back(row);
        }
        if (chosen.empty()) {
            chosen.assign(rows.begin(), rows.begin() + std::min<size_t>(6, rows.size()));
        }
        std::string key;
        for (const auto &row : chosen) {
            key += row.label + (row.minusAverage ? "~avg" : "") + ";";
            for (auto [c, w] : row.terms) key += jst::fmt::format("{}:{};", c, w);
        }
        if (key != overviewKey || !overviewJob) {
            overviewJob.reset();
            overviewJob = std::make_unique<EEG::Overview>(sourcePath, chosen, averaged);
            overviewKey = key;
            overviewImageDone = SIZE_MAX;
        }
    }
    // Renders the overview cells to a cached RGBA strip: absolute dB on a 2nd–98th percentile
    // range, or relative to each frequency's median over the recording (±10 dB).
    void buildOverviewImage() {
        const auto &job = *overviewJob;
        const size_t done = job.done();
        const bool relative = scale == "relative";
        const int w = std::max(1, int(std::lround((right - left) * pixelScale)));
        const int h = std::max(1, int(std::lround((stripBottom - stripTop) * pixelScale)));
        if (overviewImageJob == &job && overviewImageDone == done && overviewImageScale == scale &&
            overviewImageWidth == w && overviewImageHeight == h) {
            return;
        }
        overviewImage.assign(size_t(w) * h * 4, 0);
        const auto cells = job.snapshot();
        const size_t bins = job.bins(), columns = job.columns();
        std::vector<float> reference(bins, 0.f), finite;
        double lo = -10, hi = 10;
        if (relative) {
            for (size_t k = 0; k < bins; ++k) {
                finite.clear();
                for (size_t c = 0; c < done; ++c) {
                    if (std::isfinite(cells[c * bins + k])) finite.push_back(cells[c * bins + k]);
                }
                if (!finite.empty()) {
                    std::nth_element(finite.begin(), finite.begin() + finite.size() / 2, finite.end());
                    reference[k] = finite[finite.size() / 2];
                }
            }
        } else {
            for (size_t i = 0; i < done * bins; ++i) {
                if (std::isfinite(cells[i])) finite.push_back(cells[i]);
            }
            if (!finite.empty()) {
                std::nth_element(finite.begin(), finite.begin() + finite.size() / 50, finite.end());
                lo = finite[finite.size() / 50];
                std::nth_element(finite.begin(), finite.begin() + finite.size() * 49 / 50, finite.end());
                hi = std::max(lo + 1, double(finite[finite.size() * 49 / 50]));
            }
        }
        const double topHz = std::min(EEG::Overview::topHz, rate / 2);
        for (int x = 0; x < w; ++x) {
            const double centre = (x + .5) / w * double(frames);
            const double column = std::round((centre - job.length() / 2.0) / double(job.hop()));
            const size_t c = size_t(std::clamp(column, 0.0, double(columns ? columns - 1 : 0)));
            for (int y = 0; y < h; ++y) {
                const size_t k = std::min(bins - 1, size_t(std::lround((h - y - .5) / h * topHz / job.binHz())));
                uint8_t *dest = overviewImage.data() + 4 * (size_t(y) * w + x);
                const float v = c < done ? cells[c * bins + k] : NAN;
                if (!std::isfinite(v)) {
                    dest[0] = 20, dest[1] = 30, dest[2] = 36, dest[3] = 255;
                    continue;
                }
                const auto col = waterfallColor(std::clamp((v - reference[k] - lo) / (hi - lo), 0., 1.), relative);
                dest[0] = uint8_t(255 * col.r), dest[1] = uint8_t(255 * col.g), dest[2] = uint8_t(255 * col.b), dest[3] = 255;
            }
        }
        overviewImageJob = &job;
        overviewImageDone = done;
        overviewImageScale = scale;
        overviewImageWidth = w;
        overviewImageHeight = h;
    }
    void drawOverview(U64 first, U64 stride) {
        auto ctx = context.get();
        ensureOverview();
        ctx->fillColor(.62, .68, .72, 1);
        ctx->text(8, stripTop + 18, "Overview", true);
        ctx->text(8, stripTop + 34, jst::fmt::format("0–{:g} Hz", std::min(EEG::Overview::topHz, rate / 2)), true);
        if (!overviewJob || !overviewJob->ready()) {
            ctx->fillColor(.08, .12, .14, 1);
            ctx->fillRect(left, stripTop, right - left, stripBottom - stripTop);
            ctx->fillColor(.62, .68, .72, 1);
            ctx->text(left + 8, stripTop + 34, "Computing whole-recording spectrogram…", true);
            return;
        }
        buildOverviewImage();
        const int w = right - left;
        ctx->image(overviewImage.data(), overviewImageWidth, overviewImageHeight, left, stripTop, w,
                   stripBottom - stripTop);
        // Event ticks along the bottom edge, then the current window as a box.
        for (size_t i = 0; i < positions.size(); ++i) {
            if (!eventApplies(i) || eventTypes[i] == "New Segment") continue;
            if (showHypnogram() && eventStages[i] != EEG::Stage::None) continue; // shown in the hypnogram
            const auto &c = eventColors[i];
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(left + double(positions[i]) / frames * w, stripBottom - 5, 2, 5);
        }
        drawWindowBox(first, stride, stripTop, stripBottom);
        std::string status;
        if (auto error = overviewJob->error(); !error.empty()) {
            status = "Overview unavailable: " + error;
        } else if (!overviewJob->finished() && overviewJob->columns()) {
            status = jst::fmt::format("Computing overview… {}%", 100 * overviewJob->done() / overviewJob->columns());
        }
        if (!status.empty()) {
            const double tw = ctx->textWidth(status, true);
            ctx->fillColor(.055, .085, .105, .85);
            ctx->fillRect(right - tw - 14, stripTop + 2, tw + 10, 16);
            ctx->fillColor(.85, .90, .92, 1);
            ctx->text(right - tw - 9, stripTop + 14, status, true);
        }
        if (mouseX >= left && mouseX < right && mouseY >= stripTop && mouseY < stripBottom) {
            const double t = (mouseX - left) / w * double(frames) / rate;
            ctx->fillColor(.85, .90, .92, 1);
            label(ctx, 430, 25, jst::fmt::format("Overview  {:.1f} s {}  ·  click to go there", t, clockAt(t * rate)));
        }
    }

    // The current window on a whole-recording strip spanning y0..y1: a white box, or for a window
    // too narrow to box (e.g. 30 s of an 8 h night) a faint line with caps, so the strip stays visible.
    void drawWindowBox(U64 first, U64 stride, double y0, double y1) {
        auto ctx = context.get();
        const double w = right - left, bx = left + double(first) / frames * w, bw = double(stride) / frames * w;
        if (bw >= 6) {
            ctx->fillColor(1, 1, 1, .9);
            ctx->fillRect(bx, y0 - 2, bw, 2);
            ctx->fillRect(bx, y1, bw, 2);
            ctx->fillRect(bx, y0 - 2, 1.5, y1 - y0 + 4);
            ctx->fillRect(bx + bw - 1.5, y0 - 2, 1.5, y1 - y0 + 4);
            return;
        }
        const double cx = bx + bw / 2;
        ctx->fillColor(1, 1, 1, .45);
        ctx->fillRect(cx - .5, y0, 1, y1 - y0);
        ctx->fillColor(1, 1, 1, .95);
        ctx->fillRect(cx - 4, y0 - 3, 8, 3);
        ctx->fillRect(cx - 4, y1, 8, 3);
    }
    // Stepped hypnogram over the whole recording: a bar per stage run at its level (R thicker), grey
    // connectors between runs, unscored stretches shaded grey, and the current window as a box.
    void drawHypnogram(U64 first, U64 stride) {
        auto ctx = context.get();
        const double y0 = hypnogramTop(), w = right - left;
        auto levelY = [&](int level) { return y0 + 7 + level * 12.5; };
        auto frameX = [&](double frame) { return left + frame / double(frames) * w; };
        ctx->fillColor(.08, .12, .14, 1);
        ctx->fillRect(left, y0, w, hypnogramHeight);
        ctx->fillColor(.62, .68, .72, 1);
        ctx->text(8, y0 + 18, "Stages", true);
        for (int level = 0; level < EEG::stageLevels; ++level) {
            const auto stage = EEG::Stage(level);
            const auto c = EEG::stageColor(stage);
            const std::string name = EEG::stageName(stage);
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->text(left - 6 - ctx->textWidth(name, true), levelY(level) + 4.5, name, true);
            ctx->fillColor(.20, .28, .31, .6);
            ctx->fillRect(left, std::round(levelY(level)), w, 1);
        }
        std::optional<double> previous; // level y of the run before, if it touches this one
        U64 previousEnd = 0;
        for (const auto &span : stageSpans) {
            const double x0 = frameX(double(span.start)), x1 = frameX(double(span.start + span.length));
            if (span.stage == EEG::Stage::Unscored) {
                ctx->fillColor(.55, .58, .62, .25);
                ctx->fillRect(x0, y0, std::max(1.0, x1 - x0), hypnogramHeight);
                previous.reset();
                continue;
            }
            const double y = levelY(int(span.stage));
            if (previous && previousEnd == span.start) {
                ctx->fillColor(.62, .68, .72, .7);
                ctx->fillRect(x0 - .5, std::min(*previous, y), 1, std::abs(*previous - y));
            }
            const auto c = EEG::stageColor(span.stage);
            const double thick = span.stage == EEG::Stage::R ? 5 : 3;
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(x0, y - thick / 2, std::max(1.0, x1 - x0), thick);
            previous = y;
            previousEnd = span.start + span.length;
        }
        const double y1 = y0 + hypnogramHeight;
        drawWindowBox(first, stride, y0, y1);
        if (mouseX >= left && mouseX < right && mouseY >= y0 && mouseY < y1) {
            const double frame = (mouseX - left) / w * double(frames);
            const auto stage = EEG::stageAt(stageSpans, U64(frame));
            ctx->fillColor(.85, .90, .92, 1);
            label(ctx, 430, 25,
                  jst::fmt::format("Hypnogram  {:.1f} s {}  ·  {}  ·  click to go there", frame / rate, clockAt(frame),
                                   stageText(stage)));
        }
    }

    // Events per minute of searched time in each bin, with unsearched bins greyed when staged, a tick
    // at the group last stepped to, and the window box. One strip each for spindles and slow waves.
    void drawDensity(U64 first, U64 stride, double y0, const EventTrack &track, const EEG::Color &c,
                     const char *title, const char *noun, const char *stages) {
        auto ctx = context.get();
        const double y1 = y0 + densityHeight, w = right - left;
        auto frameX = [&](double frame) { return left + frame / double(frames) * w; };
        ctx->fillColor(.08, .12, .14, 1);
        ctx->fillRect(left, y0, w, densityHeight);
        ctx->fillColor(.62, .68, .72, 1);
        ctx->text(8, y0 + 12, title, true);
        const bool ready = eventsCollected && eventJob && eventJob->error().empty();
        if (ready) {
            ctx->text(8, y0 + 25, jst::fmt::format("0–{:g}/min", track.scale), true);
        } else {
            ctx->text(left + 8, y0 + 18,
                      !eventJob ? std::string("No EEG rows to search")
                      : !eventsCollected
                          ? jst::fmt::format("Searching for {} {}%", noun, int(100 * eventJob->progress()))
                          : std::string("Unavailable: ") + eventJob->error(),
                      true);
            drawWindowBox(first, stride, y0, y1);
            return;
        }
        const bool staged = eventJob->staged();
        for (size_t i = 0; i < track.bins.size(); ++i) {
            const auto &bin = track.bins[i];
            const double x0 = frameX(double(i * eventBinWidth));
            const double x1 = frameX(double(std::min<U64>(frames, (i + 1) * eventBinWidth)));
            if (staged && !bin.searched) {
                ctx->fillColor(.55, .58, .62, .16);
                ctx->fillRect(x0, y0, x1 - x0, densityHeight);
                continue;
            }
            if (!bin.count) continue;
            const double h = std::min(1.0, bin.perMinute(rate) / track.scale) * (densityHeight - 3);
            ctx->fillColor(c.r, c.g, c.b, .85);
            ctx->fillRect(x0, y1 - h, std::max(1.0, x1 - x0 - (x1 - x0 >= 3 ? 1 : 0)), h);
        }
        if (track.current && *track.current < track.groups.size()) {
            ctx->fillColor(1, 1, 1, .95);
            ctx->fillRect(frameX(track.groups[*track.current].centre()) - 1, y0, 2, 5);
        }
        drawWindowBox(first, stride, y0, y1);
        if (mouseX >= left && mouseX < right && mouseY >= y0 && mouseY < y1 && !track.bins.empty()) {
            const size_t i = std::min(track.bins.size() - 1, size_t((mouseX - left) / w * double(frames) / eventBinWidth));
            const auto &bin = track.bins[i];
            const double a = double(i * eventBinWidth), b = double(std::min<U64>(frames, (i + 1) * eventBinWidth));
            const std::string where = clockStart ? clockAt(a) + "–" + clockAt(b)
                                                 : jst::fmt::format("{:.0f}–{:.0f} s", a / rate, b / rate);
            std::string text = std::string(title) + " " + where + "  ·  ";
            if (!bin.searched) {
                text += jst::fmt::format("not searched (no {})", stages);
            } else {
                text += jst::fmt::format("{} in {:.1f} min{}  ·  {:.1f}/min", bin.count, double(bin.searched) / rate / 60,
                                         staged ? std::string(" of ") + stages : std::string(), bin.perMinute(rate));
            }
            std::vector<std::string> forms{text + "  ·  click to go there", text};
            if (&track == &waveTrack && bin.searched && bin.count) {
                const auto c = couplingIn(U64(a), U64(b));
                forms.insert(forms.begin(), {text + "  ·  " + couplingText(c), text + "  ·  " + couplingText(c, true)});
            }
            ctx->fillColor(.85, .90, .92, 1);
            // The longest form that fits beside the time readout.
            auto fitting = std::find_if(forms.begin(), forms.end(), [&](const auto &f) { return ctx->textWidth(f) <= width - 430 - 8; });
            label(ctx, 430, 25, fitting == forms.end() ? forms.back() : *fitting);
        }
    }

    // One vertical bar per row kind in the bottom-right corner, sized to a round voltage.
    void drawScaleBars(double rowHeight) {
        auto ctx = context.get();
        std::vector<EEG::Kind> kinds;
        for (const auto &row : rows) {
            if (std::find(kinds.begin(), kinds.end(), row.kind) == kinds.end()) kinds.push_back(row.kind);
        }
        double x = right - 14;
        for (auto it = kinds.rbegin(); it != kinds.rend(); ++it) {
            Row probe;
            probe.kind = *it;
            const double span = rowSpan(probe), limit = 0.8 * span;
            double value = 1;
            for (double decade = 1e-3; decade <= 1e6; decade *= 10) {
                for (double m : {1.0, 2.0, 2.5, 5.0, 7.5}) {
                    if (m * decade <= limit) value = m * decade;
                }
            }
            const double h = value / span * rowHeight;
            const auto c = kindColor(*it);
            std::string kind = EEG::kindName(*it);
            std::transform(kind.begin(), kind.end(), kind.begin(), [](unsigned char ch) { return char(std::toupper(ch)); });
            const std::string text = jst::fmt::format("{:g} µV", value) + (kinds.size() > 1 ? " " + kind : "");
            const double w = ctx->textWidth(text, true);
            ctx->fillColor(0.055, 0.085, 0.105, .92);
            ctx->fillRect(x - w - 12, bottom - h - 10, w + 18, h + 6);
            ctx->fillColor(c.r, c.g, c.b, 1);
            ctx->fillRect(x, bottom - h - 6, 2, h);
            ctx->fillRect(x - 3, bottom - h - 6, 8, 1);
            ctx->fillRect(x - 3, bottom - 7, 8, 1);
            ctx->text(x - w - 6, bottom - 6 - h / 2 + 5, text, true);
            x -= w + 26;
        }
    }

    void draw() {
        auto ctx = context.get();
        const auto stride = input.shape()[1];
        const U64 first = attribute<U64>(input, "eegFirstFrame");
        const U64 valid = std::min(stride, attribute<U64>(input, "eegValidFrames"));
        top = plotTop + (showOverview() ? overviewShift : 0) + (showHypnogram() ? hypnogramShift : 0) +
              (showSpindles() ? densityShift : 0) + (showSlowWaves() ? densityShift : 0);
        const double rowHeight = double(bottom - top) / rows.size();
        const double duration = stride / rate;
        ctx->fillColor(0.055, 0.085, 0.105, 1);
        ctx->fillRect(0, 0, width, height);
        auto ink = [&] { ctx->fillColor(0.85, 0.90, 0.92, 1); };
        ink();
        label(ctx, 12, 25,
              jst::fmt::format("{:.3f} – {:.3f} s    /    {:.3f} s", first / rate, (first + valid) / rate,
                               frames / rate));
        if (display == "summary") {
            drawSummary();
            return;
        }
        if (display == "epochs") {
            drawEpochs();
            return;
        }
        if (display == "ersp") {
            drawTfr();
            return;
        }
        if (display == "waterfall") {
            drawWaterfall(first, valid, stride);
            return;
        }
        if (display == "psd") {
            drawPsd(first, valid, stride);
            return;
        }
        const bool hovering = mouseX >= left && mouseX < right && mouseY >= top && mouseY < bottom &&
                              size_t((mouseX - left) * stride / (right - left)) < valid;
        const bool overStrip = overStrips(mouseX, mouseY);
        if (showOverview()) {
            drawOverview(first, stride);
        }
        if (showHypnogram()) {
            drawHypnogram(first, stride);
        }
        ensureEvents();
        if (showSpindles()) {
            drawDensity(first, stride, densityTop(), spindleTrack, spindleColor, "Spindles", "spindles", "N1–N3");
        }
        if (showSlowWaves()) {
            drawDensity(first, stride, waveDensityTop(), waveTrack, waveColor, "Slow osc.", "slow waves", "N2–N3");
        }
        const bool noted = !reviewNote.empty() && std::chrono::steady_clock::now() - reviewNoteAt < std::chrono::seconds(4);
        // A selection takes the header (after a fresh note about it), over the hover readouts.
        if (selection) {
            if (noted) ctx->fillColor(1, .86, .45, 1);
            label(ctx, 430, 25, noted ? reviewNote : selectionText());
            ink();
        } else if (!hovering && !overStrip && noted) {
            ctx->fillColor(1, .86, .45, 1);
            label(ctx, 430, 25, reviewNote);
            ink();
        } else if (!hovering && !overStrip) {
            label(ctx, 430, 25,
                  jst::fmt::format("{}  ·  {}{}{}", spanLabel(), filterLabel(), center ? "  ·  centered" : "",
                                   negativeUp ? "  ·  negative up" : ""));
        }
        // Time grid on whole recording seconds: faint 1 s lines for short windows (one per second
        // of a 30 s epoch), labelled majors at round steps.
        const double t0 = first / rate, step = majorStep(duration);
        auto timeX = [&](double t) { return left + (t - t0) / duration * (right - left); };
        if (duration <= 60 && step >= 2) {
            ctx->strokeColor(.13, .19, .22, 1);
            for (double t = std::ceil(t0 - 1e-9); t <= t0 + duration + 1e-9; t += 1) {
                line(ctx, timeX(t), top, timeX(t), bottom);
            }
            ctx->stroke();
        }
        ctx->strokeColor(.20, .28, .31, 1);
        const int decimals = step >= 1 ? 0 : 1;
        for (double t = std::ceil(t0 / step - 1e-9) * step; t <= t0 + duration + 1e-9; t += step) {
            const double x = timeX(t);
            line(ctx, x, top, x, bottom);
            const auto text = jst::fmt::format("{:.{}f}", std::abs(t) < 1e-9 ? 0.0 : t, decimals);
            const double w = ctx->textWidth(text);
            label(ctx, std::clamp(x - w / 2, 4.0, double(width) - w - 4), bottom + 28, text);
        }
        ctx->stroke();
        label(ctx, left, bottom + 52, "Recording time (s)");
        {
            std::string info;
            if (optionalAttribute<bool>(input, "eegPaging").value_or(false) && first % stride == 0) {
                info = jst::fmt::format("Epoch {} of {}", first / stride + 1, (frames + stride - 1) / stride);
            }
            if (const auto stage = EEG::stageAt(stageSpans, first + std::min(valid, stride) / 2);
                stage != EEG::Stage::None) {
                info += (info.empty() ? "" : "   ·   ") + stageText(stage);
            }
            // When the line would not fit, the clock range goes first, then the night's coupling summary.
            const std::string clock = clockStart ? clockAt(double(first)) + " – " + clockAt(double(first + stride)) : "";
            auto join = [](std::string a, const std::string &b) { return b.empty() ? a : a + (a.empty() ? "" : "   ·   ") + b; };
            auto fits = [&](const std::string &text) { return ctx->textWidth(text) <= width - (left + 220) - 8; };
            const auto status = eventStatus(first, valid);
            if (const auto full = join(join(info, clock), status); fits(full)) info = full;
            else if (const auto shorter = join(info, status); fits(shorter)) info = shorter;
            else info = join(info, eventStatus(first, valid, false));
            ctx->fillColor(.62, .68, .72, 1);
            label(ctx, left + 220, bottom + 52, info);
            ink();
        }
        prepareRows(first, valid, stride);
        drawEventSpans(first, valid, stride);
        if (eventJob) eventPercent = int(100 * eventJob->progress());
        if (showSlowWaves()) drawSlowWaves(first, valid, stride, rowHeight);
        if (showSpindles()) drawSpindles(first, valid, stride, rowHeight);
        if (showEvents()) drawManual(first, valid, stride, rowHeight);
        if (showSlowWaves()) drawSigmaTicks(first, valid, stride, rowHeight);
        if (showEvents()) drawStaleReview(first, valid, stride, rowHeight);
        drawSelection(first, valid, stride, rowHeight);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto *data = shown[i].data();
            double baseline = top + (i + .5) * rowHeight, offset = 0;
            if (center && valid) {
                std::vector<float> samples;
                samples.reserve(valid);
                for (size_t j = 0; j < valid; ++j) {
                    if (std::isfinite(data[j])) {
                        samples.push_back(data[j]);
                    }
                }
                if (!samples.empty()) {
                    auto mid = samples.begin() + samples.size() / 2;
                    std::nth_element(samples.begin(), mid, samples.end());
                    offset = *mid;
                    if (samples.size() % 2 == 0) {
                        offset = (offset + *std::max_element(samples.begin(), mid)) / 2;
                    }
                }
            }
            const auto colour = kindColor(rows[i].kind);
            const double span = rowSpan(rows[i]), polarity = negativeUp ? -1 : 1;
            if (rows[i].kind == EEG::Kind::EEG) {
                ink();
            } else {
                ctx->fillColor(colour.r, colour.g, colour.b, 1);
            }
            // Long derivation labels use the small font to stay inside the margin.
            const bool smallLabel = ctx->textWidth(rows[i].label) > left - 12;
            ctx->text(8, baseline + 5, rows[i].label, smallLabel);
            ctx->strokeColor(.18, .25, .28, 1);
            line(ctx, left, baseline, right, baseline);
            ctx->stroke();
            ctx->save();
            ctx->clip(left, baseline - rowHeight / 2, right - left, rowHeight);
            ctx->strokeColor(colour.r, colour.g, colour.b, 1);
            // Position in row heights, positive up; |level| > 0.5 leaves the row (clipped).
            auto level = [&](float v) { return polarity * (double(v) - offset) / span; };
            auto y = [&](float v) { return baseline - std::clamp(level(v), -2., 2.) * rowHeight; };
            std::vector<std::pair<double, bool>> clipped; // x, at top
            bool connected = false;
            const size_t bins = std::min<U64>(right - left, stride);
            for (size_t bin = 0; bin < bins; ++bin) {
                size_t a = bin * stride / bins, b = std::min<U64>((bin + 1) * stride / bins, valid);
                if (a >= b) {
                    break;
                }
                double x = left + double(a) * (right - left) / stride;
                float low = INFINITY, high = -INFINITY, last = 0, initial = 0;
                for (size_t j = a; j < b; ++j) {
                    if (std::isfinite(data[j])) {
                        if (low > high) {
                            initial = data[j];
                        }
                        low = std::min(low, data[j]);
                        high = std::max(high, data[j]);
                        last = data[j];
                    }
                }
                if (low > high) {
                    connected = false;
                    continue;
                }
                if (connected) {
                    ctx->lineTo(x, y(initial));
                } else {
                    ctx->moveTo(x, y(initial));
                }
                ctx->lineTo(x, y(low));
                ctx->lineTo(x, y(high));
                ctx->lineTo(x, y(last));
                connected = true;
                const double a1 = level(low), a2 = level(high);
                if (std::max(a1, a2) > .5) clipped.push_back({x, true});
                if (std::min(a1, a2) < -.5) clipped.push_back({x, false});
            }
            ctx->stroke();
            ctx->restore();
            // Red ticks on the row edge where the trace leaves its row.
            ctx->fillColor(.95, .30, .30, .95);
            for (auto [x, atTop] : clipped) {
                ctx->fillRect(x, atTop ? baseline - rowHeight / 2 : baseline + rowHeight / 2 - 3, 2, 3);
            }
        }
        drawScaleBars(rowHeight);
        drawEventMarks(first, valid, stride);
        if (hovering) {
            size_t j = (mouseX - left) * stride / (right - left);
            size_t r = std::min<size_t>((mouseY - top) / rowHeight, rows.size() - 1);
            if (j < valid) {
                ctx->strokeColor(.78, .82, .85, .7);
                line(ctx, mouseX, top, mouseX, bottom);
                ctx->stroke();
                ink();
                const auto added = selection ? std::nullopt : manualAt(r, first + j);
                if (selection) {
                    // the header shows the selection
                } else if (added) {
                    const bool wave = added->key.kind == waveKind;
                    const auto &c = wave ? waveColor : spindleColor;
                    ctx->fillColor(c.r, c.g, c.b, 1);
                    const double a = added->key.first / rate, b = (added->key.first + added->key.length) / rate;
                    auto ptp = added->values.find("PTP");
                    const std::string amplitude =
                        ptp != added->values.end() && !ptp->second.empty()
                            ? jst::fmt::format("  ·  {:.0f} µV p-p", std::atof(ptp->second.c_str()))
                            : "";
                    const std::string forms[] = {
                        jst::fmt::format("Added {}  {}  {:.2f} – {:.2f} s  ·  {:.2f} s{}  ·  Delete removes",
                                         wave ? "slow wave" : "spindle", rows[r].label, a, b, b - a, amplitude),
                        jst::fmt::format("Added {}  {}  {:.2f} – {:.2f} s{}", wave ? "slow wave" : "spindle",
                                         rows[r].label, a, b, amplitude),
                        jst::fmt::format("Added {}  {:.2f} s", wave ? "SO" : "spindle", a)};
                    std::string text = forms[2];
                    for (const auto &form : forms) {
                        if (ctx->textWidth(form) <= width - 430 - 8) {
                            text = form;
                            break;
                        }
                    }
                    label(ctx, 430, 25, text);
                } else if (const auto *sp = showSpindles() ? spindleAt(r, first + j) : nullptr) {
                    const auto &c = spindleColor;
                    ctx->fillColor(c.r, c.g, c.b, 1);
                    label(ctx, 430, 25,
                          jst::fmt::format("Spindle candidate  {}  {:.2f} – {:.2f} s  ·  {:.2f} s  ·  {:.1f} Hz  ·  {:.0f} µV p-p",
                                           rows[r].label, sp->first / rate, (sp->first + sp->length) / rate,
                                           sp->length / rate, sp->spindle.frequencyHz, sp->spindle.peakToPeakUV));
                } else if (const auto *w = showSlowWaves() ? slowWaveAt(r, first + j) : nullptr) {
                    const auto &c = waveColor;
                    ctx->fillColor(c.r, c.g, c.b, 1);
                    // The longest form that fits beside the time readout.
                    std::string coupling = w->wave.coupling
                                               ? jst::fmt::format("  ·  σ peak {:+.2f} s, {}  ·  ndPAC {:.2f}",
                                                                  (double(w->sigmaPeak) - double(w->negPeak)) / rate,
                                                                  phaseText(w->wave.phase), w->wave.ndPAC)
                                               : "";
                    if (w->withSpindle) coupling += "  ·  spindle";
                    const std::string forms[] = {
                        jst::fmt::format("Slow osc.  {}  {:.2f} – {:.2f} s  ·  {:.0f} µV p-p  ·  {:.2f} Hz{}", rows[r].label,
                                         w->first / rate, (w->first + w->length) / rate, w->wave.ptpUV,
                                         w->wave.frequencyHz, coupling),
                        jst::fmt::format("Slow osc.  {}  {:.2f} s  ·  {:.0f} µV{}", rows[r].label, w->first / rate,
                                         w->wave.ptpUV, coupling),
                        jst::fmt::format("SO  {:.2f} s{}", w->first / rate, coupling)};
                    std::string text = forms[2];
                    for (const auto &form : forms) {
                        if (ctx->textWidth(form) <= width - 430 - 8) {
                            text = form;
                            break;
                        }
                    }
                    label(ctx, 430, 25, text);
                } else {
                    label(ctx, 430, 25,
                          rowFilters[r].active()
                              ? jst::fmt::format("{}  {:.3f} s {} {:.2f} µV  (filt {:.2f})", rows[r].label,
                                                 (first + j) / rate, clockAt(double(first + j)), raw[r][j], shown[r][j])
                              : jst::fmt::format("{}  {:.3f} s {} {:.2f} µV", rows[r].label, (first + j) / rate,
                                                 clockAt(double(first + j)), raw[r][j]));
                }
            }
        }
    }
};
JST_REGISTER_MODULE(TraceView, DeviceType::CPU, RuntimeType::NATIVE, "generic");
} // namespace Jetstream::Modules
