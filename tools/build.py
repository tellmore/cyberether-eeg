#!/usr/bin/env python3
"""Build the macOS plugin against a configured CyberEther 2.0.0 source tree."""
import argparse
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("sdk", type=Path, help="Meson build directory for the matching release")
parser.add_argument("--app", type=Path, default=Path("/Applications/CyberEther.app"))
args = parser.parse_args()
source, sdk = args.source.resolve(), args.sdk.resolve()
app_lib = args.app.resolve() / "Contents/MacOS"
if subprocess.check_output([app_lib / "cyberether", "--version"], text=True).strip() != "CyberEther v2.0.0-release":
    parser.error("This build targets the CyberEther 2.0.0 release.")
build = root / "build" / "2.0.0"
pc_dir = build / "sdk-pkgconfig"
pc_dir.mkdir(parents=True, exist_ok=True)
pc = (sdk / "meson-uninstalled/jetstream-uninstalled.pc").read_text().splitlines()
# Use the installed runtime and the configured release's generated headers.
(pc_dir / "jetstream.pc").write_text("\n".join(
    'Libs: -L"' + str(app_lib) + '" -ljetstream' if line.startswith("Libs:") else line
    for line in pc) + "\n")
env = dict(os.environ, PKG_CONFIG_PATH=os.pathsep.join(filter(None,[str(pc_dir),os.getenv("PKG_CONFIG_PATH")])))
setup = ["meson", "setup", str(build), str(root)]
if (build / "meson-private/coredata.dat").exists():
    setup += ["--reconfigure", "--clearcache"]
subprocess.run(setup, check=True, env=env)
subprocess.run(["meson", "compile", "-C", build], check=True, env=env)
bundle = root / "dist/CyberEtherEEG.cep"
bundle.parent.mkdir(exist_ok=True)
subprocess.run(["python3", source / "examples/plugins/blueprint/tools/bundler.py",
                "--output", bundle, "--id", "eeg", "--title", "BrainVision EEG Viewer",
                "--version", "0.5.0", "--cyberether", "2.0.0", "--build", "macos-arm64",
                "--library", build / "cyberether_eeg.dylib",
                "--example", root / "examples/eeg-viewer.yml"], check=True)
print(bundle)
