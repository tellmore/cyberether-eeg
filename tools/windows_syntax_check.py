#!/usr/bin/env python3
"""Syntax-check the plugin's Windows code paths on macOS/Linux with mingw-w64.

Not a substitute for the MSVC build in tools/build_windows.py: it compiles each source with
_WIN32 defined against the public Windows release config, which catches GDI+ canvas, portable
FFT and other Windows-only branches before a Windows machine is involved.
    python3 tools/windows_syntax_check.py CYBERETHER_SOURCE [--out DIR]
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from cyberether import ROOT, source_version

root = ROOT
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("source", type=Path)
parser.add_argument("--compiler", default="x86_64-w64-mingw32-g++")
args = parser.parse_args()
source = args.source.resolve()
with tempfile.TemporaryDirectory() as tmp:
    sdk = Path(tmp) / "jetstream"
    sdk.mkdir()
    # Same substitutions as tools/build_windows.py.
    version = source_version(source)
    major, minor, patch = version.split('.')
    values = dict(version=version, version_major=major, version_minor=minor, version_patch=patch,
                  build_id='windows-x86_64', buildtype='release', optimization='3', debug='false', native='false')
    enabled = {'JST_IS_SHARED', 'JST_RELEASE_MODE', 'JST_OS_WINDOWS', 'JETSTREAM_BACKEND_CPU_AVAILABLE',
               'JETSTREAM_LOADER_FMT_AVAILABLE'}
    config = (source / 'include/jetstream/config.hh.in').read_text()
    for k, v in values.items():
        config = config.replace('@' + k + '@', v)
    config = re.sub(r'^#mesondefine (\w+)$', lambda m: '#define ' + m[1] + ' 1' if m[1] in enabled else '// #undef ' + m[1], config, flags=re.M)
    (sdk / 'config.hh').write_text(config)
    fmt = next((source / 'subprojects').glob('fmt-*/include'))
    flags = ['-std=c++20', '-fsyntax-only', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Wno-attributes',
             '-DJST_FMT_COMPILED', '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN',
             f'-I{tmp}', f'-I{source / "include"}', f'-I{fmt}']
    failed = False
    for unit in ['src/brainvision.cc', 'src/blocks.cc', 'src/source.cc', 'src/traces.cc',
                 'tests/dsp_test.cc', 'tests/snapshot.cc', 'tests/integration_smoke.cc']:
        result = subprocess.run([args.compiler, *flags, str(root / unit)], capture_output=True, text=True)
        errors = [l for l in result.stderr.splitlines() if 'error' in l]
        print(('ok    ' if result.returncode == 0 else 'FAIL  ') + unit)
        if result.returncode:
            failed = True
            print('\n'.join(errors[:20]))
    print('FAILED' if failed else 'PASS: Windows syntax check')
    sys.exit(1 if failed else 0)
