#!/usr/bin/env python3
"""Build the macOS plugin bundle for the CyberEther release of a configured source tree.

    python3 tools/build.py ../CyberEther-2.1.0 ../CyberEther-2.1.0-sdk

The CyberEther version comes from the source tree; the SDK must be configured from the same
release. The plugin links against the installed app's runtime when it is that release, otherwise
against the runtime the SDK built (configure it with --default-library=shared). Output:
build/<version>/ and dist/CyberEtherEEG-<version>-macos-arm64.cep.
"""
import argparse
import os
from pathlib import Path
import subprocess

from cyberether import ROOT, app_version, bundle, plugin_version, source_version

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("source", type=Path)
parser.add_argument("sdk", type=Path, help="Meson build directory for the matching release")
parser.add_argument("--app", type=Path, default=Path("/Applications/CyberEther.app"))
args = parser.parse_args()
source, sdk = args.source.resolve(), args.sdk.resolve()
version = source_version(source)
pc = (sdk / "meson-uninstalled/jetstream-uninstalled.pc").read_text().splitlines()
sdk_version = next((line.split(":", 1)[1].strip() for line in pc if line.startswith("Version:")), None)
if sdk_version != version:
    parser.error(f"The SDK is configured for CyberEther {sdk_version}, the source tree is {version}.")
app_lib = args.app.resolve() / "Contents/MacOS"
if app_version(app_lib / "cyberether") == version:
    runtime = app_lib
elif (sdk / "libjetstream.dylib").exists():
    runtime = sdk
else:
    parser.error(f"Neither {args.app} nor the SDK provides the CyberEther {version} runtime.")
build = ROOT / "build" / version
pc_dir = build / "sdk-pkgconfig"
pc_dir.mkdir(parents=True, exist_ok=True)
# Use the chosen runtime and the configured release's generated headers.
(pc_dir / "jetstream.pc").write_text("\n".join(
    'Libs: -L"' + str(runtime) + '" -ljetstream' if line.startswith("Libs:") else line
    for line in pc) + "\n")
# tools/run_tests.py runs the tests against the same runtime.
(build / "runtime.txt").write_text(str(runtime) + "\n")
env = dict(os.environ, PKG_CONFIG_PATH=os.pathsep.join(filter(None, [str(pc_dir), os.getenv("PKG_CONFIG_PATH")])))
setup = ["meson", "setup", str(build), str(ROOT), f"-Dcyberether={version}"]
if (build / "meson-private/coredata.dat").exists():
    setup += ["--reconfigure", "--clearcache"]
subprocess.run(setup, check=True, env=env)
subprocess.run(["meson", "compile", "-C", build], check=True, env=env)
output = bundle(version, "macos-arm64")
output.parent.mkdir(exist_ok=True)
subprocess.run(["python3", source / "examples/plugins/blueprint/tools/bundler.py",
                "--output", output, "--id", "eeg", "--title", "BrainVision EEG Viewer",
                "--version", plugin_version(), "--cyberether", version, "--build", "macos-arm64",
                "--library", build / "cyberether_eeg.dylib",
                "--example", ROOT / "examples/eeg-viewer.yml"], check=True)
print(output)
