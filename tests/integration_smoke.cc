// Synthetic data only. Tests the installed runtime and real GPU texture capture.
#include <jetstream/instance.hh>
#include <jetstream/plugin.hh>
#include <jetstream/flowgraph_view.hh>
#include <jetstream/module_surface.hh>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <iostream>
#include <thread>
using namespace Jetstream;
#ifdef _WIN32
// Declared here rather than via <windows.h>, whose macros (ERROR, ...) clash with Jetstream headers.
extern "C" __declspec(dllimport) void* __stdcall GetCurrentProcess();
extern "C" __declspec(dllimport) int __stdcall TerminateProcess(void* process, unsigned int code);
#endif
using EEG_RGB = std::array<int,3>;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void ok(Result r, const char* message) { require(r == Result::SUCCESS || r == Result::RELOAD, message); }
int main(int argc, char** argv) try {
    require(argc == 5, "Usage: integration_smoke bundle graph synthetic.vhdr capture-prefix");
    ok(Plugin::Load(argv[1]), "load plugin");
    auto instance = std::make_shared<Instance>();
#ifdef _WIN32
    constexpr auto device = DeviceType::Vulkan;
#else
    constexpr auto device = DeviceType::Metal;
#endif
    ok(instance->create({.device=device, .headless=true}), "create GPU instance");
    std::shared_ptr<Flowgraph> graph;
    ok(instance->flowgraphCreate("eegtest", {}, graph), "create graph");
    ok(graph->importFromFile(argv[2]), "import graph");
    ok(graph->blockReconfigure("recording", {{"filepath", std::string(argv[3])}}), "open synthetic recording");
    // Fixed-coordinate checks below assume the plot starts at y=69; the overview is tested last.
    ok(graph->blockReconfigure("traces", {{"overview", false}}), "overview off");
    ok(instance->start(), "start instance");
    auto compute = [&] { for (int i=0;i<3;++i) ok(graph->compute(), "compute"); };
    auto state = [&](const char* name) {
        Flowgraph::View::BlockData block;
        ok(graph->view().block(name, block), "read block");
        if (block.state != Block::State::Created) throw std::runtime_error(block.diagnostic);
        return block;
    };
    compute();
    auto tensor = state("recording").outputs.at("signal").tensor;
    require(tensor.shape() == Shape{4,10000}, "tensor dimensions");
    require(std::any_cast<U64>(tensor.attribute("eegFrames")) == 30000, "recording duration");
    require(std::abs(tensor.data<F32>()[25]-100.f) < .001, "calibrated 10Hz tone");
    auto capture = [&](const char* suffix) {
        for(int i=0;i<4;++i) ok(instance->present(), "present");
        auto texture = state("traces").surfaces.at(0)->manifests().at(0).surface;
        Extent2D<U64> size;
        std::vector<U8> pixels;
        ok(graph->view().capture(texture,size,pixels), "capture GPU texture");
        require(size.x==1280 && size.y==720 && pixels.size()==1280*720*4, "capture dimensions");
        std::ofstream f(std::string(argv[4])+suffix+".ppm",std::ios::binary);
        f << "P6\n1280 720\n255\n";
        for(size_t i=0;i<pixels.size();i+=4) f.write(reinterpret_cast<char*>(pixels.data()+i),3);
        return pixels;
    };
    auto pixels=capture("-traces");
    size_t cyan=0, amber=0;
    for(size_t i=0;i<pixels.size();i+=4) {
        if(pixels[i]<160 && pixels[i+1]>175 && pixels[i+2]>165) ++cyan;
    }
    for(int y=70;y<660;++y) for(int x=315;x<320;++x) {
        auto p=&pixels[(y*1280+x)*4];
        if(p[0]>100 && p[0]>p[1] && p[1]>p[2]) ++amber;
    }
    require(cyan>1000, "visible cyan waveforms");
    require(amber>400, "event marker at 2 seconds");
    // Display filter: a 7 Hz low-pass flattens C3 (10 Hz tone) but keeps O1 (5 Hz tone).
    auto rowSpan=[&](const std::vector<U8>& px, int row, int rowsShown) {
        int y0=69+(660-69)*row/rowsShown, y1=69+(660-69)*(row+1)/rowsShown, low=y1, high=y0;
        for(int y=y0;y<y1;++y) for(int x=300;x<1000;++x) {
            auto p=&px[(y*1280+x)*4];
            if(p[0]<160 && p[1]>175 && p[2]>165) { low=std::min(low,y); high=std::max(high,y); }
        }
        return high-low;
    };
    require(rowSpan(pixels,0,4)>100, "raw C3 tone spans its row");
    ok(graph->blockReconfigure("traces", {{"filter",std::string("custom")},{"highpassHz",F64{0.5}},{"lowpassHz",F64{7}}}), "custom filter");
    auto filtered=capture("-filtered");
    require(rowSpan(filtered,0,4)<20, "7 Hz low-pass removes the 10 Hz tone");
    require(rowSpan(filtered,3,4)>100, "7 Hz low-pass keeps the 5 Hz tone");
    require(std::abs(tensor.data<F32>()[25]-100.f) < .001, "output tensor stays raw");
    ok(graph->blockReconfigure("traces", {{"filter",std::string("sleep")},{"notch",std::string("60")}}), "sleep preset");
    require(rowSpan(capture("-sleep"),0,4)>100, "sleep preset keeps the 10 Hz tone");
    ok(graph->blockReconfigure("traces", {{"filter",std::string("mi")}}), "motor-imagery preset");
    require(rowSpan(capture("-mi"),0,4)>100, "motor-imagery preset keeps the 10 Hz tone");
    ok(graph->blockReconfigure("traces", {{"filter",std::string("raw")},{"notch",std::string("off")}}), "raw again");
    // Montage expressions: C3-C3 is flat; C3 alone spans its row.
    ok(graph->blockReconfigure("traces", {{"channels",std::string("C3-C3, C3, Cz-avg, O1:eog")}}), "derivations");
    auto derived=capture("-derived");
    require(rowSpan(derived,0,4)<8 && rowSpan(derived,1,4)>100, "bipolar self-derivation is flat");
    // Negative up mirrors a single row about its baseline (364.5).
    auto centroid=[&](const std::vector<U8>& px){ double sum=0; int n=0;
        for(int y=69;y<660;++y) for(int x=300;x<303;++x){ auto p=&px[(y*1280+x)*4]; if(p[0]<160&&p[1]>175&&p[2]>165){sum+=y;++n;} }
        return n? sum/n : 0.0; };
    ok(graph->blockReconfigure("traces", {{"channels",std::string("C3")},{"spanUV",F64{400}}}), "one row");
    double up=centroid(capture("-posup"));
    ok(graph->blockReconfigure("traces", {{"negativeUp",true}}), "negative up");
    double down=centroid(capture("-negup"));
    require(up>0 && down>0 && std::abs(up+down-729)<6 && std::abs(up-down)>10, "negative up mirrors the trace");
    ok(graph->blockReconfigure("traces", {{"negativeUp",false},{"spanUV",F64{200}}}), "positive up");
    // A montage preset writes its expression into Channels; editing Channels reverts to Custom.
    ok(graph->blockReconfigure("traces", {{"montage",std::string("frontal")}}), "frontal preset");
    for(int i=0;i<3;++i){ compute(); ok(instance->present(),"present"); }
    require(std::any_cast<std::string>(state("traces").config.at("channels"))=="C3-avg, Cz-avg, C4-avg", "preset fills Channels");
    ok(graph->blockReconfigure("traces", {{"channels",std::string("C3,Cz,C4,O1")}}), "edit channels");
    for(int i=0;i<3;++i){ compute(); ok(instance->present(),"present"); }
    require(std::any_cast<std::string>(state("traces").config.at("montage"))=="custom", "editing reverts to Custom");
    ok(graph->blockReconfigure("traces", {{"waterfall",true}}), "legacy waterfall toggle");
    require(std::any_cast<std::string>(state("traces").config.at("display"))=="waterfall", "legacy toggle migrates to Display");
    auto grid=capture("-grid");
    auto surface=state("traces").surfaces.at(0);
    surface->pushInputEvent(MouseEvent{.type=MouseEventType::Click,.button=MouseButton::Left,.position={.11f,.2f}});
    pixels=capture("-spectrum");
    auto green=[&](int hz){ return pixels[(360*1280+84+(1250-84)*hz/50)*4+1]; };
    require(green(10)>210 && green(30)<80, "spectral peak at 10Hz");
    // Relative scale: a stationary tone equals its own median, so it maps to the dark centre.
    ok(graph->blockReconfigure("traces", {{"scale",std::string("relative")}}), "relative dB");
    pixels=capture("-relative");
    require(green(10)<60, "relative scale removes the stationary 10 Hz tone");
    ok(graph->blockReconfigure("traces", {{"scale",std::string("absolute")},{"estimator",std::string("hann")}}), "Hann estimator");
    pixels=capture("-hann");
    require(green(10)>210 && green(30)<80, "Hann estimator keeps the 10 Hz peak");
    ok(graph->blockReconfigure("traces", {{"estimator",std::string("multitaper")}}), "multitaper again");
    pixels=capture("-spectrum-mt");
    surface->pushInputEvent(MouseEvent{.type=MouseEventType::Click,.button=MouseButton::Left,.position={.5f,.5f}});
    require(capture("-grid-restored")==grid, "expand and restore grid");
    ok(graph->blockReconfigure("recording", {{"startSeconds",F64{5}}}), "seek");
    compute();
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))==5000, "seek position");
    // Event navigation: P puts the previous event (2 s) 20% into the window, via the source.
    surface->pushInputEvent(KeyEvent{.type=KeyEventType::Press,.key=KeyCode::P});
    for(int i=0;i<3;++i){ ok(instance->present(),"present key"); compute(); }
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))==0, "previous event jump");
    require(std::any_cast<F64>(state("recording").config.at("startSeconds"))==0, "jump updates Seek to");
    ok(graph->blockReconfigure("recording", {{"startSeconds",F64{5}}}), "seek again");
    compute();
    ok(graph->blockReconfigure("recording", {{"playing",true}}), "play");
    compute(); std::this_thread::sleep_for(std::chrono::milliseconds(150)); compute();
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))>5000, "play advances");
    ok(graph->blockReconfigure("recording", {{"playing",false}}), "pause");
    compute();
    auto paused=std::any_cast<U64>(tensor.attribute("eegFirstFrame"));
    std::this_thread::sleep_for(std::chrono::milliseconds(150)); compute();
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))==paused, "pause holds");
    ok(graph->blockReconfigure("recording", {{"startSeconds",F64{29.999}}}), "seek last sample");
    compute();
    require(std::any_cast<U64>(tensor.attribute("eegValidFrames"))==1, "last partial window");
    require(std::isnan(tensor.data<F32>()[1]), "EOF NaN padding");
    // Paging: seeks snap to whole windows; arrow keys and End step by pages; play holds a page.
    auto frameNow=[&]{ return std::any_cast<U64>(tensor.attribute("eegFirstFrame")); };
    auto key=[&](KeyCode k){ surface->pushInputEvent(KeyEvent{.type=KeyEventType::Press,.key=k});
        for(int i=0;i<3;++i){ ok(instance->present(),"present key"); compute(); } };
    ok(graph->blockReconfigure("recording", {{"paging",true},{"startSeconds",F64{13}}}), "paging on");
    compute();
    require(frameNow()==10000, "paging snaps 13 s to the 10 s page");
    key(KeyCode::RightArrow);
    require(frameNow()==20000, "Right steps one page");
    key(KeyCode::LeftArrow);
    require(frameNow()==10000, "Left steps back one page");
    key(KeyCode::End);
    require(frameNow()==20000, "End goes to the last page");
    key(KeyCode::Home);
    require(frameNow()==0, "Home goes to the first page");
    ok(graph->blockReconfigure("recording", {{"playing",true}}), "paged play");
    compute(); std::this_thread::sleep_for(std::chrono::milliseconds(150)); compute();
    require(frameNow()==0, "paged play holds a page until its duration passes");
    ok(graph->blockReconfigure("recording", {{"playing",false},{"paging",false}}), "paging off");
    compute();
    // PSD: the C3 curve (10 Hz tone) peaks at 10 Hz; plot spans x 84..1100 for 0..50 Hz.
    ok(graph->blockReconfigure("traces", {{"display",std::string("psd")},{"channels",std::string("C3,Cz")}}), "PSD view");
    ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek start for PSD");
    compute();
    auto psd=capture("-psd");
    int peakX=-1, peakY=10000;
    for(int y=69;y<660;++y) for(int x=85;x<1100;++x) {
        auto p=&psd[(y*1280+x)*4];
        if(p[0]<160 && p[1]>175 && p[2]>165 && y<peakY) { peakY=y; peakX=x; }
    }
    require(std::abs(peakX-(84+1016/5))<12, "PSD peak at 10 Hz");
    ok(graph->blockReconfigure("traces", {{"display",std::string("traces")},{"channels",std::string("C4,C3")}}), "select channels");
    capture("-eof");
    // Overview strip (y 38..98, 0..25 Hz, low at bottom): the mean of C3/Cz/C4/O1 has tones at
    // 5/10/15/20 Hz, so 10 Hz is bright and 12.5 Hz dark. Clicking mid-strip centres 15 s.
    ok(graph->blockReconfigure("traces", {{"overview", true},{"channels",std::string("")}}), "overview on");
    for(int i=0;i<40;++i){ ok(instance->present(),"present overview"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
    auto strip=capture("-overview");
    auto stripGreen=[&](double hz){ int y=int(98-hz/25*60); return int(strip[(y*1280+667)*4+1]); };
    require(stripGreen(10)>stripGreen(12.5)+80, "overview shows the 10 Hz band");
    ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek start");
    compute();
    surface->pushInputEvent(MouseEvent{.type=MouseEventType::Click,.button=MouseButton::Left,.position={(84+0.5f*1166)/1280.f,60/720.f}});
    for(int i=0;i<3;++i){ ok(instance->present(),"present click"); compute(); }
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))==10000, "overview click centres the window");
    // Hypnogram (staged copy: W 0-10 s, N3 10-20 s, R 20-30 s): strip at y 106..170 under the
    // overview, levels W 113, R 125.5, N1 138, N2 150.5, N3 163; the plot starts at y=207.
    {
        std::string staged=argv[3];
        staged.replace(staged.rfind("synthetic.vhdr"),14,"synthetic-staged.vhdr");
        ok(graph->blockReconfigure("recording", {{"filepath",staged}}), "open staged recording");
        compute();
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek staged start");
        compute();
        tensor=state("recording").outputs.at("signal").tensor;
        surface=state("traces").surfaces.at(0);
        auto hyp=capture("-hypnogram");
        auto near=[&](int x,int y,EEG_RGB c){ auto p=&hyp[(y*1280+x)*4];
            return std::abs(p[0]-c[0])<30 && std::abs(p[1]-c[1])<30 && std::abs(p[2]-c[2])<30; };
        require(near(278,113,{250,199,77}), "hypnogram: W at its level for 0-10 s");
        require(near(667,163,{158,122,250}), "hypnogram: N3 at its level for 10-20 s");
        require(near(1056,125,{245,102,115}), "hypnogram: R at its level for 20-30 s");
        require(!near(278,163,{158,122,250}) && !near(667,113,{250,199,77}), "hypnogram: one level per epoch");
        require(near(300,205,{213,170,66}), "plot moves below the hypnogram; W span bar in the stage colour");
        surface->pushInputEvent(MouseEvent{.type=MouseEventType::Click,.button=MouseButton::Left,.position={(84+0.5f*1166)/1280.f,135/720.f}});
        for(int i=0;i<3;++i){ ok(instance->present(),"present click"); compute(); }
        require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))==10000, "hypnogram click centres the window");
        ok(graph->blockReconfigure("traces", {{"hypnogram",false}}), "hypnogram off");
        hyp=capture("-hypnogram-off");
        require(!near(667,163,{158,122,250}), "hypnogram off hides the strip");
        ok(graph->blockReconfigure("traces", {{"hypnogram",true}}), "hypnogram on");
    }
    // Spindle candidates (60 s Cz at 250 Hz, spindles planted at 12.3, 25.1, 38.4 and 51.0 s, no
    // stages): with the overview on, the spindle density strip spans y 106..134, the single Cz row
    // y 171..660, and each candidate has an orange bar along its lower edge (y 656..658). The
    // 10-20 s window shows the 12.3 s spindle only.
    {
        std::string spindles=argv[3];
        spindles.replace(spindles.rfind("synthetic.vhdr"),14,"synthetic-spindles.vhdr");
        ok(graph->blockReconfigure("recording", {{"filepath",spindles}}), "open spindle recording");
        compute();
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{10}}}), "seek 10 s");
        compute();
        tensor=state("recording").outputs.at("signal").tensor;
        surface=state("traces").surfaces.at(0);
        ok(graph->blockReconfigure("traces", {{"spindles",true}}), "spindles on");
        for(int i=0;i<40;++i){ ok(instance->present(),"present spindles"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        auto sp=capture("-spindles");
        auto orange=[&](int x){ auto p=&sp[(657*1280+x)*4]; return p[0]>200 && p[1]>100 && p[1]<170 && p[2]<100; };
        require(orange(420), "spindle candidate bar under the 12.3 s spindle");
        require(!orange(800) && !orange(1150), "no candidate bars away from it");
        // Density: six 10 s bins, x 84 + (i + .5) * 194.3. Bins 1, 2, 3 and 5 hold one spindle each
        // (6/min, the full height of a 0-6/min scale); bins 0 and 4 are empty.
        auto bar=[&](const std::vector<U8>& img,int i){ auto p=&img[(128*1280+int(84+(i+.5)*1166/6.))*4]; return p[0]>200 && p[1]>100 && p[1]<170 && p[2]<100; };
        require(bar(sp,1) && bar(sp,2) && bar(sp,3) && bar(sp,5), "density bars in the four spindle bins");
        require(!bar(sp,0) && !bar(sp,4), "no density bars in the empty bins");
        // Shift+N/P centre each spindle in turn (window 10 s, so its centre is frame first+1250; the
        // detected spans start near each planted onset and last about 1.2 s). The stepped-to group
        // gets an orange outline along the row top at the window centre (x 667); the row starts at
        // y 171 rather than 135 because the density strip sits above it.
        auto top=[&](const std::vector<U8>& img){ auto p=&img[(172*1280+667)*4]; return p[0]>200 && p[1]>100 && p[1]<170 && p[2]<100; };
        auto shiftKey=[&](KeyCode k){ surface->pushInputEvent(KeyEvent{.type=KeyEventType::Press,.key=k,.modifiers={.shift=true}});
            for(int i=0;i<3;++i){ ok(instance->present(),"present key"); compute(); } };
        auto centredOn=[&](double onset){ return std::abs(double(frameNow())+1250-250*(onset+.6))<75; };
        require(!top(sp), "no outline before stepping");
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek start for spindle steps");
        compute();
        for(double onset: {12.3,25.1,38.4}){
            shiftKey(KeyCode::N);
            require(centredOn(onset), "Shift+N centres the next spindle");
        }
        require(top(capture("-spindle-step")), "the stepped-to spindle is outlined");
        shiftKey(KeyCode::P);
        require(centredOn(25.1), "Shift+P goes back one spindle");
        key(KeyCode::N);
        require(frameNow()==7000, "plain N still jumps to the 30 s marker, 20% into the window");
        // Clicking the density strip at 38 s centres the window there (first frame 33 s).
        surface->pushInputEvent(MouseEvent{.type=MouseEventType::Click,.button=MouseButton::Left,.position={(84+38/60.f*1166)/1280.f,120/720.f}});
        for(int i=0;i<3;++i){ ok(instance->present(),"present click"); compute(); }
        require(std::abs(double(frameNow())-8250)<=2, "clicking the density strip centres the window on that time");
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{10}}}), "seek back to 10 s");
        compute();
        // Slow oscillations (planted at 5.5, 24.0 and 44.5 s; detected 5.46-6.70, 23.51-25.45 and
        // 44.46-45.70 s). With spindles also on, the slow-wave strip spans y 142..170 under the spindle
        // strip and the row starts at y 207, with each wave's bar along its top edge (y 208..210).
        ok(graph->blockReconfigure("traces", {{"slowWaves",true}}), "slow waves on");
        for(int i=0;i<10;++i){ ok(instance->present(),"present slow waves"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        auto magentaAt=[&](const std::vector<U8>& img,int x,int y){ auto p=&img[(y*1280+x)*4]; return p[0]>190 && p[1]<130 && p[2]>160; };
        auto orangeAt=[&](const std::vector<U8>& img,int x,int y){ auto p=&img[(y*1280+x)*4]; return p[0]>200 && p[1]>100 && p[1]<170 && p[2]<100; };
        auto binX=[&](int i){ return int(84+(i+.5)*1166/6.); };
        auto so=capture("-slow-waves");
        require(magentaAt(so,binX(0),165) && magentaAt(so,binX(2),165) && magentaAt(so,binX(4),165),
                "slow-wave density bars in the three wave bins");
        require(!magentaAt(so,binX(1),165) && !magentaAt(so,binX(3),165) && !magentaAt(so,binX(5),165),
                "no slow-wave density bars in the other bins");
        require(bar(so,1) && bar(so,2), "the spindle strip stays above the slow-wave strip");
        auto altKey=[&](KeyCode k){ surface->pushInputEvent(KeyEvent{.type=KeyEventType::Press,.key=k,.modifiers={.alt=true}});
            for(int i=0;i<3;++i){ ok(instance->present(),"present key"); compute(); } };
        // Alt+N from the 10-20 s window (centre 15 s) centres the 23.51-25.45 s wave: first frame
        // (24.48 - 5) * 250 = 4870. Its negative half is solid along the row top (24.0 s, x 611) and
        // the spindle it carries keeps its bar along the bottom (25.8 s, x 821).
        altKey(KeyCode::N);
        require(std::abs(double(frameNow())-4870)<=3, "Alt+N centres the next slow oscillation");
        so=capture("-slow-step");
        require(magentaAt(so,611,209), "slow-wave bar along the row top");
        require(orangeAt(so,821,657), "the spindle on the wave's up-state keeps its bottom bar");
        // Its sigma peak (25.40 s, x 774, in the spindle) is marked by a white tick from the row top.
        {
            auto whiteAt=[&](int x,int y){ auto p=&so[(y*1280+x)*4]; return p[0]>215 && p[1]>215 && p[2]>215; };
            bool tick=false, elsewhere=false;
            for(int x=771;x<=777;++x) tick=tick||whiteAt(x,213);
            for(int x=700;x<=760;++x) elsewhere=elsewhere||whiteAt(x,213);
            require(tick && !elsewhere, "a tick marks the wave's sigma peak");
        }
        // Alt+P goes back to the 5.46-6.70 s wave: first frame (6.08 - 5) * 250 = 270.
        altKey(KeyCode::P);
        require(std::abs(double(frameNow())-270)<=3, "Alt+P goes back one slow oscillation");
        ok(graph->blockReconfigure("traces", {{"slowWaves",false}}), "slow waves off");
        so=capture("-slow-waves-off");
        require(!magentaAt(so,binX(0),165) && !magentaAt(so,binX(2),165), "slow waves off removes their strip");
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{10}}}), "seek back to 10 s again");
        compute();
        // Review: from 0 s, Shift+N centres the 12.3 s spindle; A accepts it and moves on to the 25.1 s
        // one; X rejects that and moves on to 38.4 s. Shift+P goes back to the rejected spindle, whose
        // bottom bar at the window centre (x 667) is grey, and U makes it unreviewed (orange) again.
        const auto folder=std::filesystem::path(spindles).parent_path();
        const auto reviewCsv=folder/"synthetic-spindles-review.csv", reviewedVmrk=folder/"synthetic-spindles-reviewed.vmrk";
        std::filesystem::remove(reviewCsv);
        std::filesystem::remove(reviewedVmrk);
        auto slurp=[](const std::filesystem::path& path){ std::ifstream in(path, std::ios::binary); std::stringstream text; text<<in.rdbuf(); return text.str(); };
        auto occurrences=[](const std::string& text,const std::string& what){ size_t n=0; for(size_t at=text.find(what); at!=std::string::npos; at=text.find(what,at+1)) ++n; return n; };
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek start for review");
        compute();
        shiftKey(KeyCode::N);
        require(centredOn(12.3), "Shift+N centres the first spindle for review");
        key(KeyCode::A);
        require(centredOn(25.1), "A accepts the spindle and moves on to the next unreviewed one");
        key(KeyCode::X);
        require(centredOn(38.4), "X rejects the spindle and moves on");
        shiftKey(KeyCode::P);
        require(centredOn(25.1), "Shift+P goes back to the rejected spindle");
        auto rv=capture("-review-rejected");
        {
            auto p=&rv[(657*1280+667)*4];
            require(!orangeAt(rv,667,657) && p[0]>60 && std::abs(int(p[0])-int(p[2]))<40, "a rejected spindle's bar is grey");
        }
        std::string csv=slurp(reviewCsv);
        require(csv.starts_with("Kind,Row,Status,") && occurrences(csv,"\nSpindle,Cz,")==4 &&
                occurrences(csv,",accepted,")==1 && occurrences(csv,",rejected,")==1,
                "the review file lists the four spindles with one accepted and one rejected");
        key(KeyCode::U);
        rv=capture("-review-cleared");
        require(orangeAt(rv,667,657), "U makes the spindle unreviewed again");
        csv=slurp(reviewCsv);
        require(occurrences(csv,",accepted,")==1 && occurrences(csv,",rejected,")==0, "the cleared decision is saved");
        key(KeyCode::E);
        require(occurrences(slurp(reviewedVmrk),"=Comment,Spindle accepted,")==1, "E exports the accepted spindle as a marker");
        // Reopening the recording reloads the review: a fresh export still has the accepted spindle.
        std::filesystem::remove(reviewedVmrk);
        ok(graph->blockReconfigure("recording", {{"filepath",std::string(argv[3])}}), "open another recording");
        compute();
        ok(graph->blockReconfigure("recording", {{"filepath",spindles}}), "reopen the reviewed recording");
        compute();
        surface=state("traces").surfaces.at(0);
        tensor=state("recording").outputs.at("signal").tensor;
        for(int i=0;i<40;++i){ ok(instance->present(),"present reopened"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        key(KeyCode::E);
        require(occurrences(slurp(reviewedVmrk),"=Comment,Spindle accepted,")==1, "reopening the recording restores the review");
        // Adding a missed spindle: in the 10-20 s window (x = 84 + (t - 10) / 10 * 1166) a drag on the Cz
        // row from 15.0 s (x 667) to 16.0 s (x 784) selects that span and S adds it as a spindle. It is
        // drawn with a full outline (orange along the row top, y 172, where detected spindles have
        // none), saved as a manual row, stepped to by Shift+N and exported as "Spindle added"; Delete
        // over it removes it.
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{10}}}), "seek 10 s to add a spindle");
        compute();
        for(int i=0;i<3;++i){ ok(instance->present(),"present before adding"); compute(); }
        require(!orangeAt(capture("-before-adding"),720,172), "no outline where the missed spindle will be added");
        auto mouse=[&](MouseEventType type,double x,double y){
            surface->pushInputEvent(MouseEvent{.type=type,.button=MouseButton::Left,.position={float(x/1280),float(y/720)}});
            for(int i=0;i<2;++i){ ok(instance->present(),"present mouse"); compute(); } };
        mouse(MouseEventType::Click,667,400);
        mouse(MouseEventType::Move,730,400);
        mouse(MouseEventType::Move,784,400);
        mouse(MouseEventType::Release,784,400);
        {
            auto sel=capture("-selection");
            auto p=&sel[(300*1280+720)*4], q=&sel[(300*1280+560)*4];
            require(p[0]>q[0]+15 && p[1]>q[1]+15 && p[2]>q[2]+15, "the dragged span is highlighted on its row");
        }
        key(KeyCode::S);
        auto added=capture("-added");
        require(orangeAt(added,720,172) && orangeAt(added,720,657), "the added spindle is outlined on its row");
        csv=slurp(reviewCsv);
        require(occurrences(csv,",accepted,manual,")==1 && occurrences(csv,"\nSpindle,Cz,")==5,
                "the added spindle is saved as a manual row beside the detected ones");
        // The selection is gone: a second S adds nothing.
        key(KeyCode::S);
        require(occurrences(slurp(reviewCsv),",manual,")==1, "S without a selection adds nothing");
        // From the start, Shift+N visits the 12.3 s spindle, then the added one (15.0-16.0 s, centred:
        // first frame 15.5 * 250 - 1250 = 2625).
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek start to step to the added spindle");
        compute();
        shiftKey(KeyCode::N);
        require(centredOn(12.3), "Shift+N centres the first detected spindle");
        shiftKey(KeyCode::N);
        require(std::abs(double(frameNow())-2625)<=3, "Shift+N then centres the added spindle");
        std::filesystem::remove(reviewedVmrk);
        key(KeyCode::E);
        {
            const auto vmrk=slurp(reviewedVmrk);
            require(occurrences(vmrk,"=Comment,Spindle added,3751,")==1 && occurrences(vmrk,"=Comment,Spindle accepted,")==1,
                    "E exports the added spindle as its own marker");
        }
        // Window 10.5-20.5 s: the added spindle spans x 609..725. Delete with the pointer on it removes it.
        mouse(MouseEventType::Move,660,400);
        key(KeyCode::Delete);
        require(occurrences(slurp(reviewCsv),",manual,")==0, "Delete removes the added spindle under the pointer");
        require(!orangeAt(capture("-removed"),660,172), "the removed spindle is no longer drawn");
        // Summary display: the review now has one accepted spindle (12.3 s) of the four. E writes
        // <recording>-summary.csv; the recording is unscored, so its one stage line per row is "Recording".
        // The title "Spindles" is drawn in orange at the top left.
        const auto summaryCsv=folder/"synthetic-spindles-summary.csv";
        auto summaryCount=[&](const std::string& kind){
            std::filesystem::remove(summaryCsv);
            key(KeyCode::E);
            const auto text=slurp(summaryCsv);
            const auto at=text.find("\n"+kind+",");
            if(at==std::string::npos) return -1;
            auto fields=text.substr(at+1, text.find('\n',at+1)-at-1);
            for(int i=0;i<4;++i) fields=fields.substr(fields.find(',')+1);
            return std::stoi(fields.substr(0,fields.find(',')));
        };
        ok(graph->blockReconfigure("traces", {{"display",std::string("summary")}}), "summary display");
        for(int i=0;i<5;++i){ ok(instance->present(),"present summary"); compute(); }
        {
            auto sm=capture("-summary");
            bool title=false;
            for(int y=64;y<84 && !title;++y) for(int x=84;x<150 && !title;++x) title=orangeAt(sm,x,y);
            require(title, "the summary shows the spindle table");
        }
        require(summaryCount("Spindle,reviewed,Recording,Cz")==4, "the summary counts the four spindles not rejected");
        ok(graph->blockReconfigure("traces", {{"summaryEvents",std::string("accepted")}}), "summarise accepted only");
        require(summaryCount("Spindle,accepted,Recording,Cz")==1, "accepted only counts the one accepted spindle");
        ok(graph->blockReconfigure("traces", {{"slowWaves",true},{"summaryEvents",std::string("detected")}}), "summarise all detected, with slow waves");
        for(int i=0;i<40;++i){ ok(instance->present(),"present summary slow waves"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        require(summaryCount("Slow wave,detected,Recording,Cz")==3, "the summary counts the three slow waves");
        // Waveforms page: the event windows are read in the background; E then writes the averages.
        // The averaged spindle (four, aligned on their peaks) oscillates at about 13 Hz: some 8 rising
        // zero crossings of its mean within ±0.3 s; the averaged slow wave is lowest at 0.
        ok(graph->blockReconfigure("traces", {{"summaryPage",std::string("waveforms")}}), "waveforms page");
        const auto averagesCsv=folder/"synthetic-spindles-averages.csv";
        for(int i=0;i<80;++i){ ok(instance->present(),"present waveforms"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        std::filesystem::remove(averagesCsv);
        key(KeyCode::E);
        {
            std::ifstream in(averagesCsv);
            std::string line;
            std::getline(in, line);
            std::vector<double> spindleTime, spindleMean, waveTime, waveMean;
            size_t spindleN=0;
            while(std::getline(in, line)){
                std::vector<std::string> f;
                std::stringstream fields(line);
                for(std::string x; std::getline(fields, x, ',');) f.push_back(x);
                if(f.size()<7) continue;
                if(f[0]=="Spindle"){ spindleN=std::stoul(f[4]); spindleTime.push_back(std::stod(f[5])); spindleMean.push_back(std::stod(f[6])); }
                if(f[0]=="Slow wave"){ waveTime.push_back(std::stod(f[5])); waveMean.push_back(std::stod(f[6])); }
            }
            int rising=0;
            for(size_t i=1;i<spindleMean.size();++i){
                if(std::abs(spindleTime[i])<=0.3 && spindleMean[i-1]<0 && spindleMean[i]>=0) ++rising;
            }
            require(spindleN==4 && spindleTime.size()==501 && rising>=6 && rising<=10,
                    "the averaged spindle oscillates at about 13 Hz around its peak");
            require(!waveMean.empty() && std::abs(waveTime[size_t(std::min_element(waveMean.begin(),waveMean.end())-waveMean.begin())])<=0.05,
                    "the averaged slow wave is lowest at its negative peak");
        }
        {
            auto wv=capture("-waveforms");
            bool title=false;
            for(int y=64;y<84 && !title;++y) for(int x=84;x<150 && !title;++x) title=orangeAt(wv,x,y);
            require(title, "the waveforms page shows the spindle panel");
        }
        ok(graph->blockReconfigure("traces", {{"summaryPage",std::string("tables")}}), "tables page");
        ok(graph->blockReconfigure("traces", {{"display",std::string("traces")},{"slowWaves",false},{"summaryEvents",std::string("reviewed")}}),
           "back to traces");
        compute();
        ok(graph->blockReconfigure("recording", {{"startSeconds",F64{10}}}), "seek back to 10 s for the last checks");
        compute();
        ok(graph->blockReconfigure("traces", {{"spindles",false}}), "spindles off");
        sp=capture("-spindles-off");
        require(!orange(420), "spindles off hides the candidates");
        require(!bar(sp,1) && !bar(sp,2), "spindles off removes the density strip");
        ok(graph->blockReconfigure("recording", {{"filepath",std::string(argv[3])}}), "reopen synthetic recording");
        compute();
        tensor=state("recording").outputs.at("signal").tensor;
        surface=state("traces").surfaces.at(0);
    }
    // Epoch average (100 s Fz/Pz at 250 Hz, 32 stimuli alternating S  1 and S  2; two S  1 epochs
    // hold a 400 µV artefact): with every marker taken, S  1 keeps 14 of 16 epochs and peaks at
    // +0.3 s on Pz (10 µV), S  2 keeps 16 and dips at +0.17 s; E writes the averages and the GFP.
    {
        const auto savedChannels=std::any_cast<std::string>(state("traces").config.at("channels"));
        const auto savedFilter=std::any_cast<std::string>(state("traces").config.at("filter"));
        std::string erp=argv[3];
        erp.replace(erp.rfind("synthetic.vhdr"),14,"synthetic-erp.vhdr");
        ok(graph->blockReconfigure("recording", {{"filepath",erp}}), "open ERP recording");
        compute();
        tensor=state("recording").outputs.at("signal").tensor;
        surface=state("traces").surfaces.at(0);
        ok(graph->blockReconfigure("traces", {{"channels",std::string("Fz,Pz")},{"filter",std::string("raw")},
                                              {"display",std::string("epochs")}}), "epoch average");
        for(int i=0;i<40;++i){ ok(instance->present(),"present epochs"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        const auto folder=std::filesystem::path(erp).parent_path();
        const auto epochsCsv=folder/"synthetic-erp-epochs.csv";
        std::filesystem::remove(epochsCsv);
        key(KeyCode::E);
        std::map<std::string,std::vector<std::pair<double,double>>> curves; // "condition|row" -> (time, mean)
        std::map<std::string,std::pair<int,int>> counts;                   // condition -> (n, rejected)
        {
            std::ifstream in(epochsCsv);
            std::string line;
            std::getline(in, line);
            require(line=="Condition,Row,N,Rejected,Time,Mean,SD,SEM", "epoch CSV header");
            while(std::getline(in, line)){
                std::vector<std::string> f;
                std::stringstream fields(line);
                for(std::string x; std::getline(fields, x, ',');) f.push_back(x);
                if(f.size()<6) continue;
                curves[f[0]+"|"+f[1]].push_back({std::stod(f[4]),std::stod(f[5])});
                counts[f[0]]={std::stoi(f[2]),std::stoi(f[3])};
            }
        }
        auto extreme=[&](const std::string& curve,bool highest){
            const auto& c=curves[curve];
            auto it=std::max_element(c.begin(),c.end(),[&](auto a,auto b){ return highest ? a.second<b.second : a.second>b.second; });
            return it==c.end() ? std::pair<double,double>{NAN,NAN} : *it;
        };
        require(counts["S  1"]==std::pair<int,int>{14,2} && counts["S  2"]==std::pair<int,int>{16,0},
                "epochs with the artefact are rejected, the others kept");
        require(curves["S  1|Pz"].size()==251 && std::abs(curves["S  1|Pz"].front().first+0.2)<1e-9, "epochs run from -0.2 to 0.8 s");
        const auto p3=extreme("S  1|Pz",true), n1=extreme("S  2|Pz",false);
        require(std::abs(p3.first-0.3)<=0.03 && p3.second>7 && p3.second<14, "S  1 averages to its 300 ms peak");
        require(std::abs(n1.first-0.17)<=0.03 && n1.second<-5, "S  2 averages to its 170 ms dip");
        require(!curves["S  1|GFP"].empty(), "the global field power is saved");
        capture("-epochs");
        ok(graph->blockReconfigure("traces", {{"epochPage",std::string("butterfly")}}), "butterfly page");
        for(int i=0;i<4;++i) ok(instance->present(),"present butterfly");
        capture("-butterfly");
        // Time-frequency on the same epochs (-0.5 to 1 s, baseline -0.5 to -0.1 s, 2-20 Hz): the same
        // epochs are kept, and S  1's peak at 300 ms on Pz is phase-locked and above the baseline at
        // 3 Hz, unlike the baseline itself.
        ok(graph->blockReconfigure("traces", {{"display",std::string("ersp")},{"erspStart",F64{-0.5}},{"erspEnd",F64{1}},
                                              {"erspBaselineStart",F64{-0.5}},{"erspBaselineEnd",F64{-0.1}},
                                              {"freqMaxHz",F64{20}}}), "time-frequency");
        for(int i=0;i<40;++i){ ok(instance->present(),"present time-frequency"); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
        const auto erspCsv=folder/"synthetic-erp-ersp.csv";
        std::filesystem::remove(erspCsv);
        key(KeyCode::E);
        std::map<std::string,std::pair<int,int>> tfrCounts;
        std::map<std::string,std::vector<std::array<double,4>>> cells; // "condition|row|Hz" -> (time, dB, percent, ITC)
        {
            std::ifstream in(erspCsv);
            std::string line;
            std::getline(in, line);
            require(line=="Condition,Row,N,Rejected,Frequency,Time,Power,dB,Percent,ITC", "time-frequency CSV header");
            while(std::getline(in, line)){
                std::vector<std::string> f;
                std::stringstream fields(line);
                for(std::string x; std::getline(fields, x, ',');) f.push_back(x);
                if(f.size()<10) continue;
                tfrCounts[f[0]]={std::stoi(f[2]),std::stoi(f[3])};
                cells[f[0]+"|"+f[1]+"|"+f[4]].push_back({std::stod(f[5]),std::stod(f[7]),std::stod(f[8]),std::stod(f[9])});
            }
        }
        require(tfrCounts==counts, "time-frequency keeps and rejects the same epochs");
        require(cells.size()==2*2*19 && std::abs(cells["S  1|Pz|3"].front()[0]+0.5)<0.013, "19 frequencies per row and condition from -0.5 s");
        auto at=[&](const std::string& curve,double t){
            const auto& c=cells[curve];
            return *std::min_element(c.begin(),c.end(),[&](auto a,auto b){ return std::abs(a[0]-t)<std::abs(b[0]-t); });
        };
        const auto peak=at("S  1|Pz|3",0.3), before=at("S  1|Pz|3",-0.3);
        require(peak[3]>0.7 && peak[3]>before[3]+0.3, "the 300 ms peak is phase-locked at 3 Hz");
        require(peak[1]>3 && std::abs(peak[2]-100*(std::pow(10,peak[1]/10)-1))<0.5, "and above the baseline power, in dB and percent");
        capture("-ersp");
        ok(graph->blockReconfigure("traces", {{"erspPage",std::string("itc")}}), "ITC page");
        for(int i=0;i<4;++i) ok(instance->present(),"present ITC");
        capture("-itc");
        ok(graph->blockReconfigure("traces", {{"display",std::string("traces")},{"epochPage",std::string("rows")},
                                              {"erspPage",std::string("ersp")},{"channels",savedChannels},
                                              {"filter",savedFilter}}), "back to traces");
        ok(graph->blockReconfigure("recording", {{"filepath",std::string(argv[3])}}), "reopen synthetic recording");
        compute();
        tensor=state("recording").outputs.at("signal").tensor;
        surface=state("traces").surfaces.at(0);
    }
    // A 2x (Retina/HiDPI) node of 1280 x 720 points: the surface follows the framebuffer size and
    // the layout is unchanged in points, so every coordinate doubles in pixels.
    SurfaceEvent resize;
    resize.type=SurfaceEventType::Resize;
    resize.size={2560,1440};
    resize.scale=2;
    surface->pushSurfaceEvent(resize);
    ok(graph->blockReconfigure("recording", {{"startSeconds",F64{0}}}), "seek start");
    compute();
    for(int i=0;i<4;++i) ok(instance->present(),"present resized");
    {
        auto texture = state("traces").surfaces.at(0)->manifests().at(0).surface;
        Extent2D<U64> size;
        std::vector<U8> big;
        ok(graph->view().capture(texture,size,big), "capture resized texture");
        require(size.x==2560 && size.y==1440 && big.size()==2560*1440*4, "surface follows the view size");
        auto bigGreen=[&](double hz){ int y=int(2*(98-hz/25*60)); return int(big[(size_t(y)*2560+2*667)*4+1]); };
        require(bigGreen(10)>bigGreen(12.5)+80, "resized overview shows the 10 Hz band");
    }
    surface->pushInputEvent(MouseEvent{.type=MouseEventType::Click,.button=MouseButton::Left,.position={(84+0.5f*1166)/1280.f,60/720.f}});
    for(int i=0;i<3;++i){ ok(instance->present(),"present click"); compute(); }
    require(std::any_cast<U64>(tensor.attribute("eegFirstFrame"))==10000, "resized overview click centres the window");
    ok(instance->stop(), "stop");
    ok(instance->destroy(), "destroy");
    std::cout << "PASS: plugin, calibration, traces, event timing, hypnogram, spindle candidates, slow oscillations, event review, added events, sleep event summary and averages, epoch average, time-frequency, waterfall peak, grid clicks, seek, play/pause, channel selection, EOF, HiDPI resize.\n";
#ifdef _WIN32
    // CyberEther 2.0.0 destroys its Vulkan backend in jetstream.dll's DLL shutdown, after the NVIDIA
    // driver has detached, and crashes with 0xC0000005. Everything above has already been torn down
    // explicitly. std::exit and std::_Exit still run DLL shutdown, so end the process without it.
    std::cout.flush();
    std::cerr.flush();
    TerminateProcess(GetCurrentProcess(), 0);
#endif
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
