project('cyberether-eeg', 'cpp', version: '0.7.0', default_options: ['cpp_std=c++20', 'buildtype=release'])
jetstream = dependency('jetstream', version: '=' + get_option('cyberether'), method: 'pkg-config')
apple = dependency('appleframeworks', modules: ['Accelerate', 'CoreGraphics', 'CoreText', 'CoreFoundation', 'Foundation', 'Metal', 'QuartzCore'])
plugin = shared_module('cyberether_eeg', ['src/brainvision.cc', 'src/blocks.cc', 'src/source.cc', 'src/traces.cc'],
  dependencies: [jetstream, apple], name_prefix: '', gnu_symbol_visibility: 'hidden',
  build_rpath: '@executable_path')
executable('recording_smoke', 'tests/recording_smoke.cc', dependencies: [jetstream, apple])
executable('integration_smoke', 'tests/integration_smoke.cc', dependencies: [jetstream, apple])
executable('snapshot', 'tests/snapshot.cc', dependencies: [jetstream, apple])
executable('dsp_test', ['tests/dsp_test.cc', 'src/brainvision.cc'], dependencies: apple)
executable('spindle_detect', ['tests/spindle_detect.cc', 'src/brainvision.cc'], dependencies: apple)
executable('dsp_test_portable', ['tests/dsp_test.cc', 'src/brainvision.cc'], cpp_args: '-DEEG_PORTABLE_FFT')
