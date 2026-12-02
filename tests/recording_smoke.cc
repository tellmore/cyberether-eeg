// Integration check against two private 64-channel, 1 kHz reference recordings (the expected lengths,
// markers and channel names are specific to them), including the Metal trace surface.
#include <jetstream/instance.hh>
#include <jetstream/plugin.hh>
#include <jetstream/flowgraph_view.hh>
#include <jetstream/module_surface.hh>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <thread>

using namespace Jetstream;
static void require(bool ok, const std::string &message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}
static void success(Result result, const std::string &message) {
    require(result == Result::SUCCESS || result == Result::RELOAD, message);
}
int main(int argc, char **argv) try {
    if (argc != 6) {
        throw std::runtime_error("Usage: recording_smoke plugin.cep viewer.yml first.vhdr second.vhdr capture.ppm");
    }
    success(Plugin::Load(argv[1]), "load plugin");
    auto instance = std::make_shared<Instance>();
    success(instance->create({.device = DeviceType::Metal, .headless = true}), "create Metal instance");
    std::shared_ptr<Flowgraph> graph;
    success(instance->flowgraphCreate("test", {}, graph), "create graph");
    success(graph->importFromFile(argv[2]), "open viewer graph");
    success(graph->blockReconfigure("recording", {{"filepath", std::string(argv[3])}}),
            "choose recording");
    // Fixed-coordinate checks assume the plot starts at y=69 (no overview strip).
    success(graph->blockReconfigure("traces", {{"overview", false}}), "overview off");
    success(instance->start(), "start instance");
    auto state = [&](const char *name) {
        Flowgraph::View::BlockData block;
        success(graph->view().block(name, block), name);
        require(block.state == Block::State::Created, std::string(name) + " " + block.diagnostic);
        return block;
    };
    auto compute = [&] {
        for (int i = 0; i < 3; ++i) {
            success(graph->compute(), "compute");
        }
    };
    compute();
    state("traces");
    auto tensor = state("recording").outputs.at("signal").tensor;
    for (const auto &key : tensor.attributeKeys()) {
        std::string tooltip;
        success(Parser::TypedToString(tensor.attribute(key), tooltip), "editor tooltip for " + key);
    }
    require(tensor.shape() == Shape{64, 10000}, "output shape");
    require(std::any_cast<U64>(tensor.attribute("eegFrames")) == 1805350, "recording length");
    require(std::abs(tensor.data<F32>()[0] + 28179.834) < 0.01, "first calibrated Fp1 sample");
    success(graph->blockReconfigure("recording", {{"startSeconds", F64{60}}}), "seek");
    compute();
    require(std::abs(tensor.data<F32>()[0] + 28396.387) < 0.01, "Fp1 at 60 seconds");
    for (int i = 0; i < 4; ++i) {
        success(instance->present(), "present trace surface");
    }
    auto surface = state("traces").surfaces.at(0);
    auto texture = surface->manifests().at(0).surface;
    Extent2D<U64> size;
    std::vector<U8> rgba;
    success(graph->view().capture(texture, size, rgba), "capture Metal texture");
    require(size.x == 1280 && size.y == 720 && rgba.size() == size.x * size.y * 4, "capture dimensions");
    size_t waveformPixels = 0;
    std::ofstream ppm(argv[5], std::ios::binary);
    ppm << "P6\n" << size.x << " " << size.y << "\n255\n";
    for (size_t i = 0; i < rgba.size(); i += 4) {
        if (rgba[i + 1] > 175 && rgba[i + 2] > 165 && rgba[i] < 160) {
            ++waveformPixels;
        }
        ppm.write(reinterpret_cast<const char *>(rgba.data() + i), 3);
    }
    require(ppm.good() && waveformPixels > 1000, "verify rendered traces");
    // Insert a known tone into the paused test tensor. Disk data is read-only.
    auto samples = tensor.data<F32>();
    std::vector<float> original(samples, samples + 10000);
    for (int i = 0; i < 10000; i++) {
        samples[i] = 100 * std::sin(2 * 3.141592653589793 * 10 * i / 1000);
    }
    success(graph->blockReconfigure("traces", {{"display", std::string("waterfall")}}), "toggle waterfall");
    for (int i = 0; i < 4; ++i) {
        success(instance->present(), "present waterfall");
    }
    success(graph->view().capture(texture, size, rgba), "capture waterfall");
    auto gridImage = rgba;
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            int x = 84 + col * (1250 - 84) / 8 + 8, y = 69 + row * (660 - 69) / 8 + 30;
            const auto offset = 4 * (y * size.x + x);
            require(rgba[offset + 2] > 30, "all 64 waterfall tiles rendered");
        }
    }
    auto click = [&](float x, float y) {
        surface->pushInputEvent(
            MouseEvent{.type = MouseEventType::Click, .button = MouseButton::Left, .position = {x, y}});
        for (int i = 0; i < 3; ++i) {
            success(instance->present(), "present waterfall selection");
        }
        success(graph->view().capture(texture, size, rgba), "capture waterfall selection");
    };
    click(.11f, .15f);
    auto green = [&](int hz) { return rgba[(360 * size.x + 84 + (1250 - 84) * hz / 50) * 4 + 1]; };
    require(green(10) > 210 && green(30) < 80, "10 Hz spectral peak");
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame")) == 60000,
            "toggle preserves recording position");
    click(.5f, .5f);
    require(gridImage == rgba, "click expanded channel to restore the grid");
    std::copy(original.begin(), original.end(), samples);
    auto benchmarkStart = std::chrono::steady_clock::now();
    for (int i = 1; i <= 10; ++i) {
        success(graph->blockReconfigure("recording", {{"startSeconds", F64(60 + i * .1)}}),
                "advance grid");
        compute();
        success(instance->present(), "present moving grid");
    }
    std::cout << "Ten overlapping grid updates (ms): "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                           benchmarkStart)
                     .count()
              << "\n";
    for (int i = 0; i < 3; ++i) {
        success(instance->present(), "present real EEG grid");
    }
    success(graph->view().capture(texture, size, rgba), "capture real EEG grid");
    std::ofstream gridFile(std::string(argv[5]) + ".grid.ppm", std::ios::binary);
    gridFile << "P6\n" << size.x << " " << size.y << "\n255\n";
    for (size_t i = 0; i < rgba.size(); i += 4) {
        gridFile.write(reinterpret_cast<const char *>(rgba.data() + i), 3);
    }
    success(graph->blockReconfigure("traces", {{"display", std::string("traces")}}), "restore raw traces");
    success(graph->blockReconfigure("recording", {{"playing", true}}), "play");
    compute();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    compute();
    auto cursor = [&] { return std::any_cast<U64>(tensor.attribute("eegFirstFrame")); };
    require(cursor() > 60000, "play advances");
    success(graph->blockReconfigure("recording", {{"playing", false}}), "pause");
    compute();
    auto paused = cursor();
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    compute();
    require(cursor() == paused, "pause holds");
    success(graph->blockReconfigure("recording", {{"startSeconds", F64{1805.349}}}), "seek end");
    compute();
    require(std::any_cast<U64>(tensor.attribute("eegValidFrames")) == 1 &&
                std::isnan(tensor.data<F32>()[1]),
            "partial final window");
    success(graph->blockReconfigure("recording",
                                    {{"filepath", std::string(argv[4])}, {"startSeconds", F64{634}}}),
            "switch recording");
    compute();
    success(graph->blockReconfigure("traces",
                                    {{"channels", std::string("Cz,LOc,Aux1")}, {"spanUV", F64{400}}}),
            "select named channels");
    state("traces");
    auto second = state("recording").outputs.at("signal").tensor;
    auto positions = std::any_cast<std::vector<U64>>(second.attribute("eegMarkerFrames"));
    auto events = std::any_cast<Parser::Sequence>(second.attribute("eegMarkerLabels"));
    bool found = false;
    for (size_t i = 0; i < events.size(); ++i) {
        if (positions[i] == 636714 && std::any_cast<std::string>(events[i]) == "Response R  1") {
            found = true;
        }
    }
    require(found, "known response at 636.714 seconds");
    for (int i = 0; i < 3; ++i) {
        success(instance->present(), "render response");
    }
    auto marked = state("traces").surfaces.at(0)->manifests().at(0).surface;
    success(graph->view().capture(marked, size, rgba), "capture marker");
    // The response lies 2.714 seconds into a 10-second window, at x ~= 400.
    size_t markerPixels = 0;
    for (size_t y = 70; y < 660; ++y) {
        for (size_t x = 398; x <= 403; ++x) {
            auto pixel = &rgba[(y * size.x + x) * 4];
            if (pixel[0] > 100 && pixel[0] > pixel[1] && pixel[1] > pixel[2]) {
                ++markerPixels;
            }
        }
    }
    require(markerPixels > 400, "visible response at the expected time");
    success(instance->stop(), "stop instance");
    success(instance->destroy(), "destroy instance");
    std::cout << "Verified calibrated samples, seek, play/pause, EOF, channel selection and Metal "
                 "rendering of traces and a timed response.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
