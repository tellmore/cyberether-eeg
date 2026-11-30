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

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("header", type=Path, nargs="?")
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
    choices = sorted((Path.home() / "Library/CloudStorage").glob("*/reference/Raw"))
    # Pass the directory as an argument so AppleScript need not interpret path text.
    chooser = '''on run argv
        try
            if (count of argv) > 0 then
                set chosen to choose file with prompt "Open a BrainVision EEG header" of type {"vhdr"} default location (POSIX file (item 1 of argv))
            else
                set chosen to choose file with prompt "Open a BrainVision EEG header" of type {"vhdr"}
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
plugin = root / "dist/CyberEtherEEG.cep"
if sys.platform == 'win32':
    app = Path(os.environ['LOCALAPPDATA']) / 'CyberEther/current/cyberether.exe'
    plugin = root / 'dist/CyberEtherEEG-windows-x86_64.cep' 
if not (app.is_file() and plugin.is_file()):
    parser.error("CyberEther 2.0.0 and the project's dist/CyberEtherEEG.cep are required.")
if any(ord(c) < 32 for c in str(header)):
    parser.error("The recording path contains an unsupported control character.")
# Keep a saved flowgraph per path so CyberEther's normal Save action persists edits.
directory = root / "recordings"
directory.mkdir(exist_ok=True)
suffix = hashlib.sha256(os.fsencode(header)).hexdigest()[:10]
legacy = directory / f"{header.stem}-{suffix}.yml"
graph = directory / f"{header.stem}-{suffix}-2.0.0.yml"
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
raise SystemExit(subprocess.run([app, "--plugin", plugin, graph]).returncode)
