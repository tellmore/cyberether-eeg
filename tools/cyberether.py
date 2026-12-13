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
