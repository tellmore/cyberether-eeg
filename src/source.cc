#include "brainvision.hh"
#include "plugin.hh"
#include <jetstream/detail/module_impl.hh>
#include <jetstream/flowgraph_environment.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace Jetstream::Modules {
using Clock = std::chrono::steady_clock;
struct RecordingSource : Module::Impl,
                         DynamicConfig<BrainVision>,
                         NativeCpuRuntimeContext,
                         Scheduler::Context {
    std::unique_ptr<eeg::Recording> recording;
    Tensor output;
    std::shared_ptr<std::atomic<U64>> first = std::make_shared<std::atomic<U64>>(0);
    std::shared_ptr<std::atomic<bool>> pagingState = std::make_shared<std::atomic<bool>>(false);
    U64 width = 0, anchorFrame = 0;
    Clock::time_point anchorTime;
    std::atomic<Clock::duration::rep> nextTick{0};
    bool dirty = true;
    U64 seekSerial = 0;

    // Viewers post {seconds, serial} under this key to move the window (event jumps, paging,
    // overview clicks). Applying it as a config edit keeps "Seek to" in the UI in sync.
    std::string seekKey() const { return "eeg-seek/" + name(); }
    void pollSeekRequest() {
        if (!environment() || !configChangeEnabled("startSeconds")) {
            return;
        }
        Parser::Map request;
        if (environment()->get(seekKey(), request) != Result::SUCCESS || !request.contains("serial")) {
            return;
        }
        auto serial = std::any_cast<U64>(&request.at("serial"));
        auto seconds = std::any_cast<F64>(&request.at("seconds"));
        if (!serial || !seconds || *serial <= seekSerial) {
            return;
        }
        seekSerial = *serial;
        if (!recording) {
            return;
        }
        const double target = std::clamp(*seconds, 0.0, (recording->frames - 1) / recording->rate);
        if (target != startSeconds) {
            requestConfigChange({{"startSeconds", target}});
            return;
        }
        // Same value as the field (e.g. playback has moved on): no edit would fire, so seek here.
        anchorFrame = seekFrame();
        anchorTime = Clock::now();
        dirty = true;
        nextTick.store(0);
    }

    Result define() override {
        return defineInterfaceOutput("signal");
    }
    Result validate() override {
        if (!std::isfinite(candidate()->windowSeconds) || candidate()->windowSeconds <= 0 ||
            !std::isfinite(candidate()->startSeconds) || candidate()->startSeconds < 0) {
            JST_ERROR("[EEG] Window must be positive and seek time nonnegative.");
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }
    U64 seekFrame() const {
        double requested = std::round(startSeconds * recording->rate);
        U64 frame = requested >= recording->frames ? recording->frames - 1 : static_cast<U64>(requested);
        // Paging snaps to the start of the containing epoch (tolerating rounding of the seconds).
        return paging ? (frame + 1) / width * width : frame;
    }
    Result create() override {
        if (filepath.empty()) {
            JST_WARN("[EEG] Select a BrainVision .vhdr recording.");
            return Result::INCOMPLETE;
        }
        try {
            recording = std::make_unique<eeg::Recording>(filepath);
            double samples = std::round(windowSeconds * recording->rate);
            if (samples < 1 || samples > (1u << 25) / recording->channels.size()) {
                throw std::runtime_error("Window exceeds the supported sample range.");
            }
            width = static_cast<U64>(samples);
            JST_CHECK(output.create(DeviceType::CPU, DataType::F32, {recording->channels.size(), width}));
            JST_CHECK(SetSignalAxes(output, {.sample = Index{1}, .channel = Index{0}}));
            Parser::Sequence labels, references, events, types, descriptions;
            std::vector<U64> positions, lengths, eventChannels;
            for (const auto &channel : recording->channels) {
                labels.push_back(channel.name);
                references.push_back(channel.reference);
            }
            for (const auto &marker : recording->markers) {
                positions.push_back(marker.first);
                lengths.push_back(marker.length);
                eventChannels.push_back(marker.channel);
                events.push_back(marker.label);
                types.push_back(marker.type);
                descriptions.push_back(marker.description);
            }
            JST_CHECK(output.setAttribute("sampleRate", static_cast<F32>(recording->rate)));
            JST_CHECK(output.setAttribute("eegRateHz", recording->rate));
            JST_CHECK(output.setAttribute("eegChannels", labels));
            JST_CHECK(output.setAttribute("eegReferences", references));
            JST_CHECK(output.setAttribute("eegUnit", std::string("µV")));
            // Viewers open their own read-only reader on this path for context around the window.
            JST_CHECK(output.setAttribute("eegSourcePath", filepath));
            JST_CHECK(output.setAttribute("eegFrames", static_cast<U64>(recording->frames)));
            JST_CHECK(output.setAttribute("eegMarkerLabels", events));
            JST_CHECK(output.setAttribute("eegMarkerFrames", positions));
            JST_CHECK(output.setAttribute("eegMarkerLengths", lengths));
            JST_CHECK(output.setAttribute("eegMarkerChannels", eventChannels));
            JST_CHECK(output.setAttribute("eegMarkerTypes", types));
            JST_CHECK(output.setAttribute("eegMarkerDescriptions", descriptions));
            JST_CHECK(output.setAttribute("eegSeekKey", seekKey()));
            // Wall clock: the first New Segment marker that carries a date.
            for (const auto &marker : recording->markers) {
                if (marker.type == "New Segment" && !marker.date.empty()) {
                    JST_CHECK(output.setAttribute("eegClockDate", marker.date));
                    JST_CHECK(output.setAttribute("eegClockFrame", static_cast<U64>(marker.first)));
                    break;
                }
            }
            pagingState->store(paging);
            JST_CHECK(output.setDerivedAttribute(
                "eegPaging", [state = pagingState]() -> std::any { return state->load(); }));
            JST_CHECK(output.setDerivedAttribute(
                "eegFirstFrame", [cursor = first]() -> std::any { return cursor->load(); }));
            JST_CHECK(output.setDerivedAttribute(
                "eegValidFrames", [cursor = first, n = U64(recording->frames), w = width]() -> std::any {
                    return std::min(w, n - cursor->load());
                }));
            anchorFrame = seekFrame();
            anchorTime = Clock::now();
            recording->read(anchorFrame, width, output.data<F32>());
            first->store(anchorFrame);
            outputs()["signal"].produced(name(), "signal", output);
        } catch (const std::exception &e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }
    Result reconfigure() override {
        auto &c = *candidate();
        if (filepath != c.filepath || windowSeconds != c.windowSeconds) {
            return Result::RECREATE;
        }
        anchorFrame = first->load();
        if (startSeconds != c.startSeconds) {
            startSeconds = c.startSeconds;
            anchorFrame = seekFrame();
        }
        if (paging != c.paging) {
            paging = c.paging;
            pagingState->store(paging);
            startSeconds = anchorFrame / recording->rate;
            anchorFrame = seekFrame();
        }
        playing = c.playing;
        anchorTime = Clock::now();
        dirty = true;
        nextTick.store(0);
        NotifyPendingCompute();
        return Result::SUCCESS;
    }
    Result hasPendingCompute() override {
        pollSeekRequest();
        auto deadline = Clock::time_point(Clock::duration(nextTick.load()));
        if (deadline <= Clock::now()) {
            return Result::SUCCESS;
        }
        if (deadline != Clock::time_point::max()) {
            NotifyPendingComputeAt(deadline);
        }
        return Result::TIMEOUT;
    }
    Result computeSubmit() override {
        auto now = Clock::now();
        U64 last = std::max(anchorFrame, recording->frames - std::min<U64>(width, recording->frames));
        double elapsedFrames = std::chrono::duration<double>(now - anchorTime).count() * recording->rate;
        U64 frame = anchorFrame;
        if (playing) {
            // Paging plays one whole epoch per window duration instead of scrolling.
            double step = paging ? std::floor(elapsedFrames / double(width)) * double(width) : elapsedFrames;
            double limit = double(last - anchorFrame);
            if (paging) {
                limit = std::floor(limit / double(width)) * double(width);
            }
            frame += static_cast<U64>(std::min(step, limit));
        }
        if (dirty || first->load() != frame) {
            try {
                recording->read(frame, width, output.data<F32>());
            } catch (const std::exception &e) {
                JST_ERROR("[EEG] {}", e.what());
                return Result::ERROR;
            }
            first->store(frame);
            dirty = false;
        }
        auto next =
            playing && frame < last ? now + std::chrono::milliseconds(100) : Clock::time_point::max();
        nextTick.store(next.time_since_epoch().count());
        if (next != Clock::time_point::max()) {
            NotifyPendingComputeAt(next);
        }
        return Result::SUCCESS;
    }
};
JST_REGISTER_MODULE(RecordingSource, DeviceType::CPU, RuntimeType::NATIVE, "generic");
} // namespace Jetstream::Modules
