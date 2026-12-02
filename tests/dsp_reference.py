# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Compare dsp_test's dumped filters with SciPy. Usage: uv run tests/dsp_reference.py DIR"""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

d = Path(sys.argv[1])
rate = 160.0
ours = np.loadtxt(d / "sos.txt").reshape(-1, 6)
hp = signal.butter(2, 0.3, "highpass", fs=rate, output="sos")
lp = signal.butter(4, 35, "lowpass", fs=rate, output="sos")
b, a = signal.iirnotch(60, 30, fs=rate)
ref = np.vstack([hp, lp])
freqs = np.linspace(0.01, 79.9, 2000)
_, h_ours = signal.sosfreqz(ours, worN=freqs, fs=rate)
_, h_ref = signal.sosfreqz(ref, worN=freqs, fs=rate)
_, h_notch = signal.freqz(b, a, worN=freqs, fs=rate)
h_ref = h_ref * h_notch
err = np.max(np.abs(np.abs(h_ours) - np.abs(h_ref)))
print(f"max |H| difference vs scipy butter+iirnotch: {err:.2e}")
assert err < 1e-6, "frequency response differs from SciPy"

x = np.loadtxt(d / "input.txt")
y = np.loadtxt(d / "filtfilt.txt")
ref_y = signal.sosfiltfilt(ref[:3], x, padtype=None)  # HP+LP only, as in the dump
# Edges use different initial conditions; compare the interior.
inner = slice(400, len(x) - 400)
err = np.max(np.abs(y[inner] - ref_y[inner]))
print(f"max filtfilt difference vs scipy sosfiltfilt (interior): {err:.2e} uV")
assert err < 1e-3
f, ref_psd = signal.welch(x, fs=rate, window="hann", nperseg=512, noverlap=256, detrend="constant")
ours_psd = np.loadtxt(d / "welch.txt")
rel = np.max(np.abs(ours_psd - ref_psd)) / np.max(ref_psd)
print(f"max Welch PSD difference vs scipy.signal.welch: {rel:.2e} (relative to peak)")
assert rel < 1e-4
for n in (256, 1024):
    ours_t = np.loadtxt(d / f"dpss{n}.txt").reshape(3, n)
    ref_t = signal.windows.dpss(n, 2.0, Kmax=3)
    err = max(np.max(np.abs(np.abs(o) - np.abs(r))) for o, r in zip(ours_t, ref_t))
    sign = all(np.dot(o, r) > 0 for o, r in zip(ours_t, ref_t))
    print(f"max DPSS difference vs scipy (n={n}, NW=2, K=3): {err:.2e}; same signs: {sign}")
    assert err < 1e-5 and sign
print("PASS: matches SciPy")
