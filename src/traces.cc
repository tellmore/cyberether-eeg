#include "plugin.hh"
#include <jetstream/detail/module_impl.hh>
#include <jetstream/render/base.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <Accelerate/Accelerate.h>
#include <bit>
#include <array>
#include <map>
#include <cstring>
#include <numbers>
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>

namespace Jetstream::Modules {
namespace {
constexpr int width = 1280, height = 720, left = 84, right = 1250, top = 69, bottom = 660;

void line(CGContextRef ctx, double x, double y, double x2, double y2) {
    CGContextMoveToPoint(ctx, x, y);
    CGContextAddLineToPoint(ctx, x2, y2);
}
void label(CGContextRef ctx, CTFontRef font, double x, double y, const std::string &value) {
    auto text = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(value.data()),
                                        value.size(), kCFStringEncodingUTF8, false);
    if (!text) {
        return;
    }
    const void *keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
    const void *vals[] = {font, kCFBooleanTrue};
    auto attrs = CFDictionaryCreate(nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks,
                                    &kCFTypeDictionaryValueCallBacks);
    auto str = CFAttributedStringCreate(nullptr, text, attrs);
    auto row = CTLineCreateWithAttributedString(str);
    CGContextSetTextMatrix(ctx, CGAffineTransformMakeScale(1, -1));
    CGContextSetTextPosition(ctx, x, y);
    CTLineDraw(row, ctx);
    CFRelease(row);
    CFRelease(str);
    CFRelease(attrs);
    CFRelease(text);
}
std::vector<size_t> selectChannels(const std::vector<std::string> &names, const std::string &selection) {
    std::vector<size_t> result;
    if (selection.empty()) {
        result.resize(std::min<size_t>(8, names.size()));
        std::iota(result.begin(), result.end(), 0);
        return result;
    }
    std::stringstream stream(selection);
    for (std::string item; std::getline(stream, item, ',');) {
        auto a = item.find_first_not_of(" \t"), b = item.find_last_not_of(" \t");
        auto query = a == item.npos ? "" : item.substr(a, b - a + 1);
        auto it = std::find(names.begin(), names.end(), query);
        if (it == names.end()) {
            throw std::runtime_error("Unknown EEG channel: " + query);
        }
        result.push_back(it - names.begin());
    }
    if (result.empty() || result.size() > 24) {
        throw std::runtime_error("Select between 1 and 24 channels per view.");
    }
    return result;
}
template <typename T> T attribute(const Tensor &tensor, const char *key) {
    auto value = tensor.attribute(key);
    auto ptr = std::any_cast<T>(&value);
    if (!ptr) {
        throw std::runtime_error(std::string("Missing EEG tensor attribute: ") + key);
    }
    return *ptr;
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
    std::vector<std::string> names, eventNames;
    std::vector<U64> positions, lengths, eventChannels;
    std::vector<size_t> selected;
    std::vector<uint8_t> pixels;
    std::shared_ptr<Render::Texture> texture;
    CGContextRef context = nullptr;
    CTFontRef font = nullptr;
    double rate = 0;
    U64 frames = 0;
    double mouseX = -1, mouseY = -1;
    bool redraw = true;
    int expanded = -1;
    std::map<U64, std::vector<uint8_t>> spectra;
    size_t cachedN = 0;
    int columns() const { return static_cast<int>(std::ceil(std::sqrt(names.size()))); }
    int rows() const { return (names.size() + columns() - 1) / columns(); }
    void clickWaterfall(double x, double y) {
        if (!allChannels || x < left || x >= right || y < top || y >= bottom) {
            return;
        }
        int index = int((y - top) * rows() / (bottom - top)) * columns() +
                    int((x - left) * columns() / (right - left));
        if (expanded >= 0) {
            expanded = -1;
        } else if (index < int(names.size())) {
            expanded = index;
        }
        redraw = true;
    }

    ~TraceView() override {
        if (context) {
            CGContextRelease(context);
        }
        if (font) {
            CFRelease(font);
        }
    }
    Result define() override {
        JST_CHECK(defineTaint(Module::Taint::SURFACE));
        return defineInterfaceInput("signal");
    }
    Result validate() override {
        if (!std::isfinite(candidate()->spanUV) || candidate()->spanUV <= 0) {
            JST_ERROR("[EEG] Row span must be a positive voltage.");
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
            if (names.size() != input.shape()[0] || !frames || !std::isfinite(rate) || rate <= 0 ||
                positions.size() != lengths.size() || positions.size() != eventChannels.size() ||
                positions.size() != eventNames.size()) {
                throw std::runtime_error("Inconsistent EEG tensor metadata.");
            }
            selected = selectChannels(names, channels);
            attribute<U64>(input, "eegFirstFrame");
            attribute<U64>(input, "eegValidFrames");
        } catch (const std::exception &e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }
    Result reconfigure() override {
        try {
            selected = selectChannels(names, candidate()->channels);
        } catch (const std::exception &e) {
            JST_ERROR("[EEG] {}", e.what());
            return Result::ERROR;
        }
        channels = candidate()->channels;
        spanUV = candidate()->spanUV;
        center = candidate()->center;
        if (waterfall != candidate()->waterfall || allChannels != candidate()->allChannels) {
            expanded = -1;
        }
        allChannels = candidate()->allChannels;
        waterfall = candidate()->waterfall;
        redraw = true;
        return Result::SUCCESS;
    }
    Result presentInitialize() override {
        if (!render() || texture) {
            return Result::SUCCESS;
        }
        pixels.resize(width * height * 4);
        auto space = CGColorSpaceCreateDeviceRGB();
        context =
            CGBitmapContextCreate(pixels.data(), width, height, 8, width * 4, space,
                                  CGBitmapInfo(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        font = CTFontCreateWithName(CFSTR("Helvetica"), 17, nullptr);
        if (!context || !font) {
            JST_ERROR("[EEG] Could not create the trace canvas.");
            return Result::ERROR;
        }
        CGContextTranslateCTM(context, 0, height);
        CGContextScaleCTM(context, 1, -1);
        Render::Texture::Config config;
        config.size = {width, height};
        config.buffer = pixels.data();
        JST_CHECK(render()->build(texture, config));
        JST_CHECK(render()->bind(texture));
        return surfaceCreateManifest({.id = "default", .size = {width, height}, .surface = texture});
    }
    Result destroy() override {
        if (render() && texture) {
            JST_CHECK(render()->unbind(texture));
            texture.reset();
        }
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
        surfaceConsumeSurfaceEvents();
        for (const auto &event : surfaceConsumeInputEvents()) {
            if (auto click = SurfaceMouseEvent(event); waterfall && click &&
                                                       click->type == MouseEventType::Click &&
                                                       click->button == MouseButton::Left) {
                clickWaterfall(click->position.x * width, click->position.y * height);
            }
            if (auto mouse = SurfaceMouseEvent(event); mouse && !waterfall) {
                mouseX = mouse->type == MouseEventType::Leave ? -1 : mouse->position.x * width;
                mouseY = mouse->position.y * height;
                redraw = true;
            }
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
        return texture->fill();
    }

    void drawWaterfall(U64 first, U64 valid, U64 stride) {
        auto ctx = context;
        const bool grid = allChannels && expanded < 0;
        const size_t channel = expanded >= 0 ? size_t(expanded) : selected.front();
        label(ctx, font, 510, 25,
              grid ? "All channels · click to expand"
                   : names[channel] + (allChannels ? " · click to return" : " · spectral power"));
        // Fixed color limits keep power comparable while seeking and changing channels.
        auto color = [&](double level) {
            double t = std::clamp((level + 20.0) / 60.0, 0.0, 1.0);
            CGContextSetRGBFillColor(ctx, std::clamp(2 * t - 0.8, 0., 1.), std::min(1., 1.4 * t),
                                     0.15 + 0.65 * std::sin(std::numbers::pi * t), 1);
        };
        for (int i = 0; i < 100; ++i) {
            color(-20 + 60 * i / 99.);
            CGContextFillRect(ctx, CGRectMake(776 + i, 12, 1, 12));
        }
        CGContextSetRGBFillColor(ctx, .85, .90, .92, 1);
        label(ctx, font, 884, 25, "−20 to +40 dB re 1 µV²/Hz");
        if (valid < 8) {
            label(ctx, font, left, top, "Too few samples for a spectrum");
            return;
        }
        size_t target = std::bit_ceil(size_t(std::clamp(rate, 8., 8192.)));
        size_t n = std::min(target, std::bit_floor(size_t(valid)));
        auto exponent = std::countr_zero(n);
        auto plan = vDSP_create_fftsetup(exponent, kFFTRadix2);
        if (!plan) {
            throw std::runtime_error("Unable to initialize waterfall FFT.");
        }
        std::unique_ptr<std::remove_pointer_t<FFTSetup>, decltype(&vDSP_destroy_fftsetup)> owner(
            plan, vDSP_destroy_fftsetup);
        std::vector<float> taper(n), real(n), imag(n);
        double energy = 0;
        for (size_t i = 0; i < n; ++i) {
            taper[i] = 0.5 - 0.5 * std::cos(2 * std::numbers::pi * i / n);
            energy += taper[i] * taper[i];
        }
        DSPSplitComplex fft{real.data(), imag.data()};
        const double maxHz = std::min(50., rate / 2), binHz = rate / n;
        const size_t bins = 1 + std::min(n / 2, size_t(std::floor(maxHz / binHz + .5)));
        const size_t count = names.size();
        // Anchor FFTs to recording frames, so overlapping playback windows share exact rows.
        const size_t maxRows = std::clamp<size_t>((16u << 20) / (bins * count), 1, bottom - top);
        const U64 hop = std::max<U64>(n / 8, (stride - n) / maxRows + 1);
        const U64 end = first + valid - n;
        std::vector<U64> starts;
        for (U64 t = first + (hop - first % hop) % hop; t <= end; t += hop) {
            starts.push_back(t);
        }
        if (starts.empty()) {
            starts.push_back(first);
        }
        if (cachedN != n) {
            spectra.clear();
        }
        cachedN = n;
        std::erase_if(spectra, [&](const auto &entry) {
            return !std::binary_search(starts.begin(), starts.end(), entry.first);
        });
        std::vector<const uint8_t *> colors;
        for (U64 t : starts) {
            auto [row, fresh] = spectra.try_emplace(t);
            if (fresh) {
                row->second.resize(count * bins, 255); // 255 marks a missing spectrum.
                for (size_t c = 0; c < count; ++c) {
                    const float *samples = input.data<F32>() + c * stride + (t - first);
                    double mean = std::accumulate(samples, samples + n, 0.) / n;
                    if (!std::isfinite(mean)) {
                        continue;
                    }
                    for (size_t j = 0; j < n; ++j) {
                        real[j] = (samples[j] - mean) * taper[j];
                    }
                    std::fill(imag.begin(), imag.end(), 0);
                    vDSP_fft_zip(plan, &fft, 1, exponent, FFT_FORWARD);
                    for (size_t k = 0; k < bins; ++k) {
                        double power = (k == 0 || k == n / 2 ? 1. : 2.) *
                                       (double(real[k]) * real[k] + double(imag[k]) * imag[k]) /
                                       (rate * energy);
                        double db = 10 * std::log10(std::max(1e-20, power));
                        row->second[c * bins + k] =
                            std::lround(254 * std::clamp((db + 20) / 60., 0., 1.));
                    }
                }
            }
            colors.push_back(row->second.data());
        }
        static const auto palette = [] {
            std::array<std::array<uint8_t, 4>, 256> table{};
            for (int i = 0; i < 255; ++i) {
                double t = i / 254.;
                table[i] = {uint8_t(255 * std::clamp(2 * t - .8, 0., 1.)),
                            uint8_t(255 * std::min(1., 1.4 * t)),
                            uint8_t(255 * (.15 + .65 * std::sin(std::numbers::pi * t))), 255};
            }
            table[255] = {14, 22, 27, 255};
            return table;
        }();
        CGContextFlush(ctx);
        for (size_t tile = 0; tile < (grid ? count : 1); ++tile) {
            int col = grid ? tile % columns() : 0, row = grid ? tile / columns() : 0;
            int nx = grid ? columns() : 1, ny = grid ? rows() : 1;
            int x0 = left + (right - left) * col / nx,
                x1 = left + (right - left) * (col + 1) / nx - (grid ? 4 : 0);
            int y0 = top + (bottom - top) * row / ny,
                y1 = top + (bottom - top) * (row + 1) / ny - (grid ? 2 : 0);
            size_t c = grid ? tile : channel;
            if (grid) {
                label(ctx, font, x0 + 2, y0 + 16, names[c]);
                y0 += 20;
            }
            if (x1 <= x0 || y1 <= y0) {
                continue;
            }
            std::vector<size_t> xbins(x1 - x0);
            for (int x = x0; x < x1; ++x) {
                xbins[x - x0] =
                    std::min(bins - 1, size_t(std::round((x - x0 + .5) / (x1 - x0) * maxHz / binHz)));
            }
            for (int y = y0; y < y1; ++y) {
                double offset = (y1 - y - .5) * stride / (y1 - y0);
                if (offset >= valid) {
                    continue;
                }
                auto idx = std::clamp<long>(
                    std::lround((offset - double(starts.front() - first) - n / 2.) / hop), 0,
                    starts.size() - 1);
                auto *dest = pixels.data() + 4 * (y * width + x0);
                auto *src = colors[idx] + c * bins;
                for (auto k : xbins) {
                    std::memcpy(dest, palette[src[k]].data(), 4);
                    dest += 4;
                }
            }
        }
        if (grid) {
            label(
                ctx, font, left, bottom + 30,
                jst::fmt::format("Each tile: 0–{:g} Hz left to right   ·   {:.3f}–{:.3f} s bottom to top",
                                 maxHz, first / rate, (first + stride) / rate));
            return;
        }
        auto timeY = [&](double sample) { return bottom - (bottom - top) * sample / stride; };
        CGContextSetRGBFillColor(ctx, .85, .90, .92, 1);
        for (int i = 0; i <= 5; ++i) {
            label(ctx, font, left + (right - left) * i / 5. - 10, bottom + 28,
                  jst::fmt::format("{:g}", maxHz * i / 5));
            label(ctx, font, 5, timeY(stride * i / 5.) + 5,
                  jst::fmt::format("{:.2f}", (first + stride * i / 5.) / rate));
        }
        label(ctx, font, 5, top - 22, "Time (s)");
        label(ctx, font, left, bottom + 52, "Frequency (Hz)");
    }

    void draw() {
        auto ctx = context;
        const auto stride = input.shape()[1];
        const U64 first = attribute<U64>(input, "eegFirstFrame");
        const U64 valid = std::min(stride, attribute<U64>(input, "eegValidFrames"));
        const double rowHeight = double(bottom - top) / selected.size();
        const double duration = stride / rate;
        CGContextSetRGBFillColor(ctx, 0.055, 0.085, 0.105, 1);
        CGContextFillRect(ctx, CGRectMake(0, 0, width, height));
        auto ink = [&] { CGContextSetRGBFillColor(ctx, 0.85, 0.90, 0.92, 1); };
        ink();
        label(ctx, font, 12, 25,
              jst::fmt::format("{:.3f} – {:.3f} s    /    {:.3f} s", first / rate, (first + valid) / rate,
                               frames / rate));
        if (waterfall) {
            drawWaterfall(first, valid, stride);
            return;
        }
        label(ctx, font, 530, 25,
              jst::fmt::format("{:g} µV per row    ·    {}", spanUV,
                               center ? "median centered" : "absolute voltage"));
        CGContextSetRGBStrokeColor(ctx, .18, .25, .28, 1);
        for (int i = 0; i <= 5; ++i) {
            double x = left + (right - left) * i / 5.0;
            line(ctx, x, top, x, bottom);
            label(ctx, font, std::min(x - 12.0, right - 46.0), bottom + 28,
                  jst::fmt::format("{:.3f}", first / rate + duration * i / 5));
        }
        CGContextStrokePath(ctx);
        label(ctx, font, left, bottom + 52, "Recording time (s)");
        for (size_t i = 0; i < selected.size(); ++i) {
            size_t c = selected[i];
            const auto *data = input.data<F32>() + c * stride;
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
            ink();
            label(ctx, font, 12, baseline + 5, names[c]);
            CGContextSetRGBStrokeColor(ctx, .18, .25, .28, 1);
            line(ctx, left, baseline, right, baseline);
            CGContextStrokePath(ctx);
            CGContextSaveGState(ctx);
            CGContextClipToRect(ctx, CGRectMake(left, baseline - rowHeight / 2, right - left, rowHeight));
            CGContextSetRGBStrokeColor(ctx, .43, .86, .81, 1);
            auto y = [&](float v) {
                return baseline - std::clamp((double(v) - offset) / spanUV, -2., 2.) * rowHeight;
            };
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
                    CGContextAddLineToPoint(ctx, x, y(initial));
                } else {
                    CGContextMoveToPoint(ctx, x, y(initial));
                }
                CGContextAddLineToPoint(ctx, x, y(low));
                CGContextAddLineToPoint(ctx, x, y(high));
                CGContextAddLineToPoint(ctx, x, y(last));
                connected = true;
            }
            CGContextStrokePath(ctx);
            CGContextRestoreGState(ctx);
        }
        for (size_t i = 0; i < positions.size(); ++i) {
            if (positions[i] >= first + valid ||
                (positions[i] < first && first - positions[i] >= lengths[i])) {
                continue;
            }
            if (eventChannels[i] &&
                std::find(selected.begin(), selected.end(), eventChannels[i] - 1) == selected.end()) {
                continue;
            }
            double x = left + double(std::max(first, positions[i]) - first) * (right - left) / stride;
            CGContextSetRGBStrokeColor(ctx, .95, .67, .26, .8);
            line(ctx, x, top - 8, x, bottom);
            CGContextStrokePath(ctx);
            CGContextSetRGBFillColor(ctx, .99, .76, .43, 1);
            label(ctx, font, std::min(x + 4., right - 125.), top - 13, eventNames[i]);
        }
        if (mouseX >= left && mouseX < right && mouseY >= top && mouseY < bottom) {
            size_t j = (mouseX - left) * stride / (right - left);
            size_t c = selected.at((mouseY - top) / rowHeight);
            if (j < valid) {
                CGContextSetRGBStrokeColor(ctx, .78, .82, .85, .7);
                line(ctx, mouseX, top, mouseX, bottom);
                CGContextStrokePath(ctx);
                ink();
                label(ctx, font, 890, 25,
                      jst::fmt::format("{}  {:.3f} s  {:.2f} µV", names[c], (first + j) / rate,
                                       input.data<F32>()[c * stride + j]));
            }
        }
    }
};
JST_REGISTER_MODULE(TraceView, DeviceType::CPU, RuntimeType::NATIVE, "generic");
} // namespace Jetstream::Modules
