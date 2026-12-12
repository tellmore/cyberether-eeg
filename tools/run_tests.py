#!/usr/bin/env python3
"""Run the EEG plugin test suite after building with tools/build.py (macOS) or
tools/build_windows.py (Windows x64).

    python3 tools/run_tests.py [--cyberether VERSION] [--reference FIRST.vhdr SECOND.vhdr]
                               [--snapshots RECORDING.vhdr]

Runs the DSP unit tests, then the GPU integration test against a freshly generated
synthetic recording. --reference adds the regression against the two private reference recordings
the checks in tests/recording_smoke.cc were written for (macOS only). --snapshots renders a
few PNG/PPM views of any recording into build/snapshots for visual review. --cyberether picks the
CyberEther version to test when more than one has been built; the tests run against the runtime
that version was built against.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from cyberether import ROOT, bundle as bundle_path

root = ROOT
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--reference", type=Path, nargs=2, metavar=("FIRST", "SECOND"),
                    help="the two reference recordings for the regression in tests/recording_smoke.cc")
parser.add_argument("--snapshots", type=Path, help="recording to render for visual review")
parser.add_argument("--cyberether", metavar="VERSION", help="CyberEther version to test (default: the only one built)")
args = parser.parse_args()

windows = sys.platform == "win32"
# Builds made by tools/build.py (build/<version>) or tools/build_windows.py
# (build/windows-x86_64-<version>), each with the runtime it was built against in runtime.txt.
prefix = "windows-x86_64-" if windows else ""
built = {d.name[len(prefix):]: d for d in (root / "build").glob(prefix + "*.*.*") if (d / "runtime.txt").exists()}
if args.cyberether:
    if args.cyberether not in built:
        parser.error(f"CyberEther {args.cyberether} has not been built; built: {', '.join(sorted(built)) or 'none'}.")
    version = args.cyberether
elif len(built) == 1:
    version = next(iter(built))
else:
    parser.error("Build first with tools/build.py or tools/build_windows.py." if not built else
                 f"Choose a version with --cyberether: {', '.join(sorted(built))}.")
runtime = (built[version] / "runtime.txt").read_text().strip()
print(f"CyberEther {version}, runtime {runtime}")
if windows:
    build = built[version] / "cmake/Release"
    exe = lambda name: build / f"{name}.exe"
    bundle = bundle_path(version, "windows-x86_64")
    env = dict(os.environ, PATH=str(build) + os.pathsep + os.environ["PATH"])
    integration = exe("integration_verify")
else:
    build = built[version]
    exe = lambda name: build / name
    bundle = bundle_path(version, "macos-arm64")
    env = dict(os.environ, DYLD_LIBRARY_PATH=runtime)
    integration = exe("integration_smoke")
graph = root / "examples/eeg-viewer.yml"
failures = []


def run(title, command):
    print(f"\n== {title}")
    result = subprocess.run([str(c) for c in command], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [l for l in (result.stdout + result.stderr).splitlines()
             if not l.startswith("JETSTREAM [INFO]") and "still has" not in l]
    print("\n".join(lines[-12:]))
    if result.returncode:
        failures.append(title)


run("DSP unit tests", [exe("dsp_test")])
if not windows and exe("dsp_test_portable").exists():
    run("DSP unit tests (portable FFT, as on Windows)", [exe("dsp_test_portable")])
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, root / "tests/make_synthetic.py", tmp], check=True, capture_output=True)
    run("GPU integration test (synthetic recording)",
        [integration, bundle, graph, Path(tmp) / "synthetic.vhdr", Path(tmp) / "capture"])
if args.reference:
    run("Reference recordings", [exe("recording_smoke"), bundle, graph, *args.reference,
                                 build / "reference-capture.ppm"])
if args.snapshots:
    out = root / "build/snapshots"
    out.mkdir(parents=True, exist_ok=True)
    run("Snapshots", [exe("snapshot"), bundle, graph, args.snapshots, out / "view",
                      "@traces", "traces.display=waterfall", "@waterfall", "traces.display=psd", "@psd"])
    print(f"Images: {out}")
print("\nFAILED: " + ", ".join(failures) if failures else "\nALL TESTS PASSED")
sys.exit(1 if failures else 0)
