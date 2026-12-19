"""Versions and bundle names shared by the build, test and launcher scripts.

A CyberEther plugin loads only in the exact CyberEther version and build it was made for, so each
supported version gets its own bundle, dist/CyberEtherEEG-<cyberether>-<build>.cep.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDS = {"darwin": "macos-arm64", "win32": "windows-x86_64"}


def plugin_version():
    """The plugin's own version, from the project() line of meson.build."""
    text = (ROOT / "meson.build").read_text(encoding="utf-8")
    return re.search(r"project\([^)]*version\s*:\s*'([^']+)'", text)[1]


def source_version(source):
    """The CyberEther version of a source tree, from its meson.build."""
    text = (Path(source) / "meson.build").read_text(encoding="utf-8")
    match = re.search(r"version\s*:\s*'(\d+\.\d+\.\d+)'", text)
    if not match:
        raise SystemExit(f"{source} is not a CyberEther source tree.")
    return match[1]


def app_version(executable):
    """The version an installed or unpacked CyberEther reports, or None if it does not run."""
    try:
        text = subprocess.check_output([str(executable), "--version"], text=True, timeout=60).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.fullmatch(r"CyberEther v(\d+\.\d+\.\d+)-release", text)
    return match[1] if match else None


# Manifest metadata shown in CyberEther's plugin lists, detail page and gallery card.
SUMMARY = "Browse BrainVision EEG: events, hypnograms, spindle and slow-wave detection, ERPs, ERSP and ITC."
DESCRIPTION = """\
Opens BrainVision recordings (.vhdr, .vmrk and .eeg) and shows them in two blocks:

- **BrainVision Source** reads the recording, with seeking, paging and playback.
- **EEG Trace View** draws stacked traces with markers, montages, display filters and scale bars. It also offers:
  - a spectral waterfall and power spectra;
  - a whole-recording overview and a hypnogram from stage markers;
  - sleep spindle and slow-oscillation detection (after YASA), with review and export;
  - epoch averages (ERPs) and time-frequency displays (ERSP and inter-trial coherence).

Source, demos and documentation: https://github.com/tellmore/cyberether-eeg"""
DIAGRAM = "src[BrainVision Source] --> view[EEG Trace View]"


def manifest_args(version):
    """Bundler arguments for the manifest. CyberEther before 2.1.0 rejects the diagram key."""
    args = ["--id", "eeg", "--title", "BrainVision EEG Viewer", "--version", plugin_version(),
            "--summary", SUMMARY, "--description", DESCRIPTION, "--author", "Timothy Ellmore", "--license", "MIT"]
    if tuple(int(p) for p in version.split(".")) >= (2, 1, 0):
        args += ["--diagram", DIAGRAM]
    return args


def bundle(version, build):
    return ROOT / "dist" / f"CyberEtherEEG-{version}-{build}.cep"


def bundles(build):
    """{CyberEther version: bundle path} for the bundles in dist/ for one build, newest first."""
    found = {}
    for path in (ROOT / "dist").glob(f"CyberEtherEEG-*-{build}.cep"):
        match = re.fullmatch(rf"CyberEtherEEG-(\d+\.\d+\.\d+)-{re.escape(build)}\.cep", path.name)
        if match:
            found[match[1]] = path
    key = lambda v: tuple(int(p) for p in v.split("."))
    return dict(sorted(found.items(), key=lambda item: key(item[0]), reverse=True))
