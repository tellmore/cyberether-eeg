#!/usr/bin/env python3
"""Open the native CyberEther flowgraph with a selected recording."""
import argparse
import hashlib
import re
import os
import sys
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from cyberether import BUILDS, app_version, bundles

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("header", type=Path, nargs="?")
parser.add_argument("--filter", choices=["raw", "sleep", "erp", "mi", "custom"],
                    help="display filter to open with: raw, sleep (the default for new recordings), "
                         "erp (0.1-30 Hz), mi (motor imagery, 8-30 Hz) or custom; saved in the "
                         "recording's flowgraph")
args = parser.parse_args()
header = args.header
if header is None and sys.platform == 'win32':
    import tkinter as tk
    from tkinter import filedialog
    window = tk.Tk()
    window.withdraw()
    choice = filedialog.askopenfilename(title='Open BrainVision recording', filetypes=[('BrainVision header', '*.vhdr')])
    window.destroy()
    if not choice:
        raise SystemExit(0)
    header = Path(choice)
if header is None:
    choices = [root / "recordings"] if (root / "recordings").is_dir() else []
    # No 'of type' filter: it matches content types (UTIs), and .vhdr has no registered UTI, so
    # macOS greys the headers out. The extension is checked after the choice instead.
    # Pass the directory as an argument so AppleScript need not interpret path text.
    chooser = '''on run argv
        try
            if (count of argv) > 0 then
                set chosen to choose file with prompt "Open a BrainVision EEG header" default location (POSIX file (item 1 of argv))
            else
                set chosen to choose file with prompt "Open a BrainVision EEG header"
            end if
            return POSIX path of chosen
        on error number -128
            return ""
        end try
    end run'''
    result = subprocess.run(["osascript", "-e", chooser, *choices[:1]], check=True,
                            stdout=subprocess.PIPE, text=True).stdout.rstrip("\n")
    if not result:
        raise SystemExit(0)
    header = Path(result)
header = header.expanduser().resolve()
if header.suffix.lower() != ".vhdr" or not header.is_file():
    parser.error("Choose an existing .vhdr file.")
app = Path("/Applications/CyberEther.app/Contents/MacOS/cyberether")
if sys.platform == 'win32':
    app = Path(os.environ['LOCALAPPDATA']) / 'CyberEther/current/cyberether.exe'
# The bundle made for the installed CyberEther; a plugin loads only in that exact version.
available = bundles(BUILDS[sys.platform])
version = app_version(app) if app.is_file() else None
if version is None:
    parser.error("CyberEther is not installed. Install " +
                 (" or ".join(available) if available else "a supported version") + " from its release page.")
if version not in available:
    parser.error(f"This project has no plugin bundle for the installed CyberEther {version}; "
                 f"bundles in dist/ are for {', '.join(available) or 'no version'}. Earlier releases on GitHub "
                 "have bundles for older versions (v0.7.0 for CyberEther 2.0.0).")
plugin = available[version]
if any(ord(c) < 32 for c in str(header)):
    parser.error("The recording path contains an unsupported control character.")
# Keep a saved flowgraph per path so CyberEther's normal Save action persists edits.
directory = root / "recordings"
directory.mkdir(exist_ok=True)
suffix = hashlib.sha256(os.fsencode(header)).hexdigest()[:10]
legacy = directory / f"{header.stem}-{suffix}.yml"
graph = directory / f"{header.stem}-{suffix}-{version}.yml"
# A recording first opened in an earlier CyberEther keeps its saved flowgraph.
def saved_version(path):
    match = re.fullmatch(rf"{re.escape(header.stem)}-{suffix}-(\d+)\.(\d+)\.(\d+)\.yml", path.name)
    return tuple(int(p) for p in match.groups()) if match else None
earlier = sorted((p for p in directory.glob(f"{header.stem}-{suffix}-*.yml") if saved_version(p)), key=saved_version)
if not graph.exists() and earlier:
    graph.write_text(earlier[-1].read_text(encoding="utf-8"), encoding="utf-8")
if not graph.exists():
    template = (root / "examples/eeg-viewer.yml").read_text(encoding="utf-8")
    path = str(header).replace("'", "''")
    template = template.replace("filepath: ''", f"filepath: '{path}'", 1)
    if legacy.exists():
        template = re.sub(r"(?m)^(\s*module: )brainvision_source\s*$", r"\g<1>eeg_brainvision_source", legacy.read_text(encoding="utf-8"))
        if "\nplugins:" not in template:
            template = template.replace("\ngraph:", "\nplugins:\n  - eeg\ngraph:", 1)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as draft:
        draft.write(template)
    try:
        os.link(draft.name, graph)
    except FileExistsError:
        pass
    finally:
        os.unlink(draft.name)
def set_trace_option(text, key, value, replace=True):
    """Set a trace view config key in flowgraph YAML text, or return None. With replace=False an
    existing value is kept."""
    start = re.search(r"(?m)^(\s+)module: eeg_trace_view$", text)
    if not start:
        return None
    indent = start.group(1)
    # The block ends at the next flowgraph entry or top-level key.
    end = re.compile(rf"(?m)^(?:\S|{indent[:-2]}- )").search(text, start.end())
    stop = end.start() if end else len(text)
    block = text[start.start():stop]
    if re.search(rf"(?m)^{indent}  {key}:", block):
        if not replace:
            return text
        block = re.sub(rf"(?m)^({indent}  {key}:).*$", rf"\g<1> {value}", block, count=1)
    elif re.search(rf"(?m)^{indent}config:\n", block):
        block = re.sub(rf"(?m)^{indent}config:\n", rf"\g<0>{indent}  {key}: {value}\n", block, count=1)
    else:
        block = re.sub(rf"(?m)^{indent}provider:.*\n", rf"\g<0>{indent}config:\n{indent}  {key}: {value}\n",
                       block, count=1)
        if "config:" not in block:
            return None
    return text[:start.start()] + block + text[stop:]


# Flowgraphs saved before the recording overview existed have no `overview:` key, and the block
# defaults to off. Turn it on once per flowgraph, as new flowgraphs from the template have it, and
# record that so a later choice to turn it off (which CyberEther may save as a missing key) is kept.
migrated_list = directory / ".overview-migrated"
try:
    migrated = set(migrated_list.read_text(encoding="utf-8").split("\n"))
except FileNotFoundError:
    migrated = set()
if graph.name not in migrated:
    original = graph.read_text(encoding="utf-8")
    text = set_trace_option(original, "overview", "true", replace=False)
    if text is not None and text != original:
        graph.write_text(text, encoding="utf-8")
    with migrated_list.open("a", encoding="utf-8") as listing:
        listing.write(graph.name + "\n")

if args.filter:
    text = set_trace_option(graph.read_text(encoding="utf-8"), "filter", args.filter)
    if text is None:
        parser.error(f"Cannot set the display filter in {graph}.")
    graph.write_text(text, encoding="utf-8")
raise SystemExit(subprocess.run([app, "--plugin", plugin, graph]).returncode)
