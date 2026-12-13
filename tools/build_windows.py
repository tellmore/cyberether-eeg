#!/usr/bin/env python3
r"""Build the Windows x64 plugin bundle against a CyberEther runtime.

    python tools/build_windows.py C:\src\CyberEther-2.1.0 C:\src\fmt-11.2.0 [--app RUNTIME]

The runtime is the installed CyberEther, or with --app a folder holding cyberether.exe and its
DLLs, such as an unpacked cyberether-windows-x86_64.tar.gz from the release page. Its version
picks the build: the source tree must be the same release. Requires fmt 11.2.0 source, CMake and
MSVC x64 tools. Does not rebuild or replace CyberEther. The release ships no import library; one
is generated from the runtime's actual exports. Output: build/windows-x86_64-<version>/ and
dist/CyberEtherEEG-<version>-windows-x86_64.cep.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import shutil

from cyberether import ROOT, app_version, bundle, plugin_version, source_version

def run(*args, **kw):
    return subprocess.run([str(a) for a in args], check=True, **kw)

def main():
    root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('fmt', type=Path)
    parser.add_argument('--app', type=Path, default=Path(os.environ['LOCALAPPDATA']) / 'CyberEther/current')
    args = parser.parse_args()
    source, fmt, app = args.source.resolve(), args.fmt.resolve(), args.app.resolve()
    exe, dll = app / 'cyberether.exe', app / 'jetstream.dll'
    version = app_version(exe)
    if version is None:
        parser.error(f'{exe} is not a CyberEther release.')
    if source_version(source) != version:
        parser.error(f'The runtime is CyberEther {version}; use the v{version} source tree, not {source_version(source)}.')
    build = root / f'build/windows-x86_64-{version}'
    sdk = build / 'sdk/jetstream'
    sdk.mkdir(parents=True, exist_ok=True)
    # The plugin uses backend-independent public interfaces only, never backend
    # implementation headers. These are the public Windows release definitions.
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
    patcher = source / 'subprojects/packagefiles/fmt/patch.py'
    run(sys.executable, patcher, fmt / 'include/fmt')
    fmt_source = build / 'jetstream-format.cc'
    run(sys.executable, patcher, '--source', fmt / 'src/format.cc', fmt_source)
    vswhere = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    vs = Path(subprocess.check_output([str(vswhere), '-latest', '-products', '*', '-requires',
        'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'], text=True).strip())
    toolsets = sorted((vs / 'VC/Tools/MSVC').iterdir())
    bin_dir = toolsets[-1] / 'bin/Hostx64/x64'
    exports = subprocess.check_output([str(bin_dir / 'dumpbin.exe'), '/exports', str(dll)], text=True)
    names = re.findall(r'^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)', exports, re.M)
    if not names:
        raise RuntimeError('No Jetstream exports found.')
    definition = build / 'jetstream.def'
    definition.write_text('LIBRARY jetstream.dll\nEXPORTS\n' + '\n'.join(names) + '\n')
    library = build / 'jetstream.lib'
    run(bin_dir / 'lib.exe', '/nologo', '/machine:x64', '/def:' + str(definition), '/out:' + str(library))
    # Let CMake select the installed Visual Studio generator, including VS 2026.
    run('cmake', '-S', root, '-B', build / 'cmake', '-A', 'x64',
        '-DCYBERETHER_SOURCE=' + str(source), '-DEEG_SDK=' + str(sdk.parent),
        '-DFMT_INCLUDE=' + str(fmt / 'include'), '-DFMT_SOURCE=' + str(fmt_source),
        '-DJETSTREAM_LIBRARY=' + str(library))
    run('cmake', '--build', build / 'cmake', '--config', 'Release', '--parallel', '4')
    # The tests run against this runtime: jetstream.dll and the DLLs it loads (2.1.0 adds FFmpeg
    # and libdatachannel for remote sharing).
    for runtime_dll in app.glob('*.dll'):
        copy = build / 'cmake/Release' / runtime_dll.name
        if not copy.exists() or copy.read_bytes() != runtime_dll.read_bytes():
            shutil.copy2(runtime_dll, copy)
    (build / 'runtime.txt').write_text(str(app) + '\n')
    output = bundle(version, 'windows-x86_64')
    output.parent.mkdir(exist_ok=True)
    run(sys.executable, source / 'examples/plugins/blueprint/tools/bundler.py',
        '--output', output, '--id', 'eeg', '--title', 'BrainVision EEG Viewer', '--version', plugin_version(),
        '--cyberether', version, '--build', 'windows-x86_64',
        '--library', build / 'cmake/Release/cyberether_eeg.dll', '--example', root / 'examples/eeg-viewer.yml')
    print(output)

if __name__ == '__main__':
    main()
