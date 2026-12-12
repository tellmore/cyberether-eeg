// Render the EEG Trace View surface to PPM images with arbitrary block settings, for visual review.
//   snapshot bundle.cep viewer.yml recording.vhdr out-prefix [step ...]
// Each step is `block.key=value` (applied in order) or `@name` (capture to out-prefix-name.ppm),
// `wait:ms` (keep presenting while background work runs), `click:x,y` (normalized surface click),
// `move:x,y` (normalized pointer position, for hover readouts),
// `key:Name` (Left, Right, PageUp, PageDown, N, P, Home, End) or `size:W,H,SCALE` (resize the view
// to W x H framebuffer pixels at SCALE pixels per point, as CyberEther does for a node or window).
// Values `true`/`false` become booleans, numbers become F64 and anything else a string;
// a leading ' forces a string (key='60).
#include <jetstream/instance.hh>
#include <jetstream/plugin.hh>
#include <jetstream/flowgraph_view.hh>
#include <jetstream/module_surface.hh>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <fstream>
#include <iostream>
#include <map>
using namespace Jetstream;
#ifdef _WIN32
// Declared here rather than via <windows.h>, whose macros (ERROR, ...) clash with Jetstream headers.
extern "C" __declspec(dllimport) void* __stdcall GetCurrentProcess();
extern "C" __declspec(dllimport) int __stdcall TerminateProcess(void* process, unsigned int code);
#endif
static void ok(Result r, const std::string &what) {
    if (r != Result::SUCCESS && r != Result::RELOAD) throw std::runtime_error(what);
}
int main(int argc, char **argv) try {
    if (argc < 5) throw std::runtime_error("Usage: snapshot bundle graph recording.vhdr out-prefix [steps]");
    ok(Plugin::Load(argv[1]), "load plugin");
    auto instance = std::make_shared<Instance>();
#ifdef _WIN32
    constexpr auto device = DeviceType::Vulkan;
#else
    constexpr auto device = DeviceType::Metal;
#endif
    ok(instance->create({.device = device, .headless = true}), "create instance");
    std::shared_ptr<Flowgraph> graph;
    ok(instance->flowgraphCreate("snapshot", {}, graph), "create graph");
    ok(graph->importFromFile(argv[2]), "import graph");
    ok(graph->blockReconfigure("recording", {{"filepath", std::string(argv[3])}}), "open recording");
    ok(instance->start(), "start");
    auto settle = [&] {
        for (int i = 0; i < 4; ++i) {
            ok(graph->compute(), "compute");
            ok(instance->present(), "present");
        }
    };
    auto block = [&](const std::string &name) {
        Flowgraph::View::BlockData data;
        ok(graph->view().block(name, data), "read " + name);
        if (data.state != Block::State::Created) throw std::runtime_error(name + ": " + data.diagnostic);
        return data;
    };
    settle();
    const std::map<std::string, KeyCode> keys{{"Left", KeyCode::LeftArrow}, {"Right", KeyCode::RightArrow},
        {"PageUp", KeyCode::PageUp}, {"PageDown", KeyCode::PageDown}, {"Home", KeyCode::Home},
        {"End", KeyCode::End}, {"N", KeyCode::N}, {"P", KeyCode::P}, {"A", KeyCode::A}, {"X", KeyCode::X},
        {"U", KeyCode::U}, {"E", KeyCode::E}};
    for (int i = 5; i < argc; ++i) {
        std::string step = argv[i];
        if (step.starts_with("@")) {
            settle();
            auto texture = block("traces").surfaces.at(0)->manifests().at(0).surface;
            Extent2D<U64> size;
            std::vector<U8> rgba;
            ok(graph->view().capture(texture, size, rgba), "capture");
            std::ofstream f(std::string(argv[4]) + "-" + step.substr(1) + ".ppm", std::ios::binary);
            f << "P6\n" << size.x << ' ' << size.y << "\n255\n";
            for (size_t p = 0; p < rgba.size(); p += 4) f.write(reinterpret_cast<char *>(&rgba[p]), 3);
            continue;
        }
        if (step.starts_with("click:")) {
            auto comma = step.find(',');
            float x = std::stof(step.substr(6, comma - 6)), y = std::stof(step.substr(comma + 1));
            block("traces").surfaces.at(0)->pushInputEvent(
                MouseEvent{.type = MouseEventType::Click, .button = MouseButton::Left, .position = {x, y}});
            settle();
            continue;
        }
        if (step.starts_with("move:")) {
            auto comma = step.find(',');
            float x = std::stof(step.substr(5, comma - 5)), y = std::stof(step.substr(comma + 1));
            block("traces").surfaces.at(0)->pushInputEvent(
                MouseEvent{.type = MouseEventType::Move, .button = MouseButton::Left, .position = {x, y}});
            settle();
            continue;
        }
        if (step.starts_with("size:")) {
            auto a = step.find(',', 5), b = step.find(',', a + 1);
            SurfaceEvent resize;
            resize.type = SurfaceEventType::Resize;
            resize.size = {std::stoull(step.substr(5, a - 5)), std::stoull(step.substr(a + 1, b - a - 1))};
            resize.scale = b == step.npos ? 1.f : std::stof(step.substr(b + 1));
            block("traces").surfaces.at(0)->pushSurfaceEvent(resize);
            settle();
            continue;
        }
        if (step.starts_with("wait:")) { // let background work (the overview) progress
            auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::stoi(step.substr(5)));
            while (std::chrono::steady_clock::now() < until) {
                settle();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            continue;
        }
        if (step.starts_with("key:")) { // key:N, key:shift+N, key:alt+P
            std::string name = step.substr(4);
            KeyModifiers mods;
            for (auto [prefix, flag] : {std::pair{"shift+", &mods.shift}, std::pair{"alt+", &mods.alt}}) {
                if (name.starts_with(prefix)) {
                    *flag = true;
                    name = name.substr(std::string(prefix).size());
                }
            }
            block("traces").surfaces.at(0)->pushInputEvent(
                KeyEvent{.type = KeyEventType::Press, .key = keys.at(name), .modifiers = mods});
            settle();
            continue;
        }
        auto dot = step.find('.'), eq = step.find('=');
        if (dot == step.npos || eq == step.npos) throw std::runtime_error("Bad step: " + step);
        auto name = step.substr(0, dot), key = step.substr(dot + 1, eq - dot - 1), value = step.substr(eq + 1);
        std::any typed = value;
        char *end = nullptr;
        double number = std::strtod(value.c_str(), &end);
        if (value.starts_with("'")) typed = value.substr(1); // force a string, e.g. '60
        else if (value == "true" || value == "false") typed = value == "true";
        else if (!value.empty() && end && *end == '\0') typed = F64(number);
        ok(graph->blockReconfigure(name, {{key, typed}}), "set " + step);
        settle();
        block(name);
    }
    for (const auto &name : {"recording", "traces"}) block(name);
    ok(instance->stop(), "stop");
    ok(instance->destroy(), "destroy");
    std::cout << "PASS: snapshot\n";
#ifdef _WIN32
    // Same workaround as integration_smoke.cc: CyberEther 2.0.0's Vulkan teardown in jetstream.dll's
    // DLL shutdown crashes with 0xC0000005, so end the process without running it.
    std::cout.flush();
    std::cerr.flush();
    TerminateProcess(GetCurrentProcess(), 0);
#endif
} catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
