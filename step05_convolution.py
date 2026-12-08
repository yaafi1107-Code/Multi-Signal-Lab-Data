
from pathlib import Path
from scipy import signal
from scipy.integrate import trapezoid
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==========================================
# 1. KONFIGURASI PROJECT
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_DIR = ROOT / "exports" / "learning"

INPUT_FILE = EXPORT_DIR / "02_beef_cleaning.csv"
AUDIT_FILE = EXPORT_DIR / "02_beef_audit.json"

# Pilihan kernel:
# moving_average, triangular, gaussian, identity

kernel_type = "moving_average"

kernel_size = 5

gaussian_sigma = 1.0

# Pilihan boundary:
# zero, reflect, edge

boundary = "reflect"

# ==========================================
# 2. MEMBACA HASIL CLEANING
# ==========================================

data = pd.read_csv(INPUT_FILE)

with open(AUDIT_FILE, encoding="utf-8") as file:
    provenance = json.load(file)

t = data["time_seconds"].to_numpy(dtype=float)

raw = data["raw"].to_numpy(dtype=float)

x = data["cleaned"].to_numpy(dtype=float)

sensor = provenance["sensor"]

if provenance["audit"]["excluded"]:
    raise ValueError(
        "Sinyal belum lolos cleaning."
    )

if not np.all(np.isfinite(x)):
    raise ValueError(
        "Sinyal masih mengandung NaN atau Inf."
    )

if not np.all(np.isfinite(t)):
    raise ValueError("Sumbu waktu tidak valid.")

N = len(x)

if N < 3 or len(t) != N:
    raise ValueError("Dimensi data tidak valid.")

dt = np.diff(t)

if np.any(dt <= 0):
    raise ValueError("Timestamp tidak monoton.")

Ts = float(np.median(dt))

if not np.allclose(
    dt,
    Ts,
    rtol=1e-6,
    atol=1e-9
):
    raise ValueError(
        "Frequency response dalam Hz membutuhkan "
        "sampling waktu regular."
    )

fs = 1 / Ts
nyquist = fs / 2

print("=" * 60)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 05 - CONVOLUTION LAB")
print("=" * 60)

print("Dataset:", provenance["dataset"])
print("Recording:", provenance["recording"])
print("Sensor:", sensor)
print("Jumlah sampel:", N)
print("Sampling period:", Ts)
print("Sampling frequency:", fs)
print("Nyquist frequency:", nyquist)

# ==========================================
# 3. MEMBUAT KERNEL
# ==========================================

def make_kernel(kind, size, sigma=1.0):

    if size < 1 or size % 2 == 0:
        raise ValueError(
            "Kernel size harus positif dan ganjil."
        )

    center = size // 2

    index = np.arange(size) - center

    if kind == "moving_average":

        h = np.ones(size, dtype=float)

    elif kind == "triangular":

        h = center + 1 - np.abs(index)

        h = h.astype(float)

    elif kind == "gaussian":

        if sigma <= 0:
            raise ValueError(
                "Gaussian sigma harus positif."
            )

        h = np.exp(
            -0.5 * (index / sigma) ** 2
        )

    elif kind == "identity":

        h = np.zeros(size, dtype=float)

        h[center] = 1.0

    else:

        raise ValueError(
            "Jenis kernel tidak dikenal."
        )

    return h / np.sum(h)


h = make_kernel(
    kernel_type,
    kernel_size,
    gaussian_sigma
)

M = len(h)

if M > N:
    raise ValueError(
        "Kernel lebih panjang dari sinyal."
    )

half = M // 2

print("\nKERNEL INFORMATION")
print("-" * 40)

print("Kernel type:", kernel_type)
print("Kernel size:", M)
print("Coefficients:", h)
print("Sum coefficients:", np.sum(h))
print("Boundary:", boundary)

# ==========================================
# 4. KONVOLUSI MANUAL
# ==========================================

def manual_convolution(x, h):

    N = len(x)
    M = len(h)

    y = np.zeros(
        N + M - 1,
        dtype=float
    )

    for n in range(len(y)):

        for k in range(M):

            index = n - k

            if 0 <= index < N:

                y[n] += x[index] * h[k]

    return y


start = perf_counter()

y_manual = manual_convolution(x, h)

manual_ms = (
    perf_counter() - start
) * 1000

# ==========================================
# 5. KONVOLUSI NUMPY
# ==========================================

start = perf_counter()

y_numpy = np.convolve(
    x,
    h,
    mode="full"
)

numpy_ms = (
    perf_counter() - start
) * 1000

# ==========================================
# 6. KONVOLUSI SCIPY
# ==========================================

start = perf_counter()

y_scipy = signal.convolve(
    x,
    h,
    mode="full",
    method="direct"
)

scipy_ms = (
    perf_counter() - start
) * 1000

# ==========================================
# 7. MODE FULL, SAME, VALID
# ==========================================

y_full = y_numpy

y_same = signal.convolve(
    x,
    h,
    mode="same",
    method="direct"
)

y_valid = signal.convolve(
    x,
    h,
    mode="valid",
    method="direct"
)

# Sumbu waktu untuk representasi kernel
# terpusat dengan panjang ganjil.

t_full = (
    t[0]
    + (np.arange(len(y_full)) - half) * Ts
)

t_same = t.copy()

t_valid = (
    t[0]
    + (np.arange(len(y_valid)) + half) * Ts
)

print("\nCONVOLUTION LENGTH")
print("-" * 40)

print("Input length:", N)
print("Kernel length:", M)
print("Full length:", len(y_full))
print("Same length:", len(y_same))
print("Valid length:", len(y_valid))

# ==========================================
# 8. BOUNDARY PADDING
# ==========================================

def padded_convolution(x, h, mode):

    padding = len(h) // 2

    if mode == "zero":

        padded = np.pad(
            x,
            padding,
            mode="constant",
            constant_values=0
        )

    elif mode == "reflect":

        padded = np.pad(
            x,
            padding,
            mode="reflect"
        )

    elif mode == "edge":

        padded = np.pad(
            x,
            padding,
            mode="edge"
        )

    else:

        raise ValueError(
            "Boundary tidak dikenal."
        )

    return signal.convolve(
        padded,
        h,
        mode="valid",
        method="direct"
    )


y_zero = padded_convolution(
    x, h, "zero"
)

y_reflect = padded_convolution(
    x, h, "reflect"
)

y_edge = padded_convolution(
    x, h, "edge"
)

boundary_results = {
    "zero": y_zero,
    "reflect": y_reflect,
    "edge": y_edge
}

if boundary not in boundary_results:
    raise ValueError("Boundary tidak dikenal.")

y = boundary_results[boundary]

# ==========================================
# 9. RESIDUAL SIGNAL
# ==========================================

residual = x - y

# ==========================================
# 10. FREQUENCY RESPONSE
# ==========================================

# Respons kernel FIR kausal:
# h[0], h[1], ..., h[M-1]

f, H = signal.freqz(
    h,
    worN=2048,
    fs=fs
)

magnitude = np.abs(H)

magnitude_db = 20 * np.log10(
    np.maximum(magnitude, 1e-12)
)

# Fase tidak terdefinisi pada spectral null.

response_valid = magnitude > 1e-8

phase_causal = np.angle(H)

# Respons ideal kernel terpusat:
# H_centered = H_causal * exp(j*w*half)

omega = 2 * np.pi * f / fs

H_centered = H * np.exp(
    1j * omega * half
)

phase_centered = np.angle(
    H_centered
)

phase_causal[~response_valid] = np.nan

phase_centered[~response_valid] = np.nan

# ==========================================
# 11. GROUP DELAY
# ==========================================

f_gd, gd_causal = signal.group_delay(
    (h, [1.0]),
    w=f,
    fs=fs
)

gd_causal = gd_causal.astype(float)

gd_causal[~response_valid] = np.nan

gd_centered = gd_causal - half

theoretical_delay_samples = half

theoretical_delay_seconds = half * Ts

print("\nFREQUENCY RESPONSE")
print("-" * 40)

print("DC gain:", np.sum(h))

print(
    "Causal kernel delay (samples):",
    theoretical_delay_samples
)

print(
    "Causal kernel delay (seconds):",
    theoretical_delay_seconds
)

print(
    "Centered output nominal delay: 0 samples"
)

print(
    "WARNING: frequency response represents "
    "the ideal kernel, not finite boundary effects."
)

# ==========================================
# 12. SIGNAL METRICS
# ==========================================

def rms(values):

    return float(
        np.sqrt(np.mean(values ** 2))
    )


roughness_input = float(
    np.mean(np.diff(x) ** 2)
)

roughness_output = float(
    np.mean(np.diff(y) ** 2)
)

if roughness_input > 1e-15:

    roughness_ratio = (
        roughness_output / roughness_input
    )

else:

    roughness_ratio = None

auc_input = float(
    trapezoid(x, t)
)

auc_output = float(
    trapezoid(y, t)
)

if abs(auc_input) > 1e-15:

    auc_change_pct = (
        (auc_output - auc_input)
        / abs(auc_input)
        * 100
    )

else:

    auc_change_pct = None

peak_input = float(np.max(x))

peak_output = float(np.max(y))

if abs(peak_input) > 1e-15:

    peak_change_pct = (
        (peak_output - peak_input)
        / abs(peak_input)
        * 100
    )

else:

    peak_change_pct = None

metrics = {

    "rms_cleaned": rms(x),

    "rms_convolved": rms(y),

    "residual_rmse": rms(residual),

    "roughness_ratio": roughness_ratio,

    "peak_input": peak_input,

    "peak_output": peak_output,

    "peak_amplitude_change_pct":
        peak_change_pct,

    "peak_shift_samples":
        int(np.argmax(y) - np.argmax(x)),

    "auc_input": auc_input,

    "auc_output": auc_output,

    "auc_change_pct": auc_change_pct,

    "manual_execution_ms": manual_ms,

    "numpy_execution_ms": numpy_ms,

    "scipy_execution_ms": scipy_ms
}

print("\nSIGNAL METRICS")
print("-" * 40)

for name, value in metrics.items():

    if value is None:

        print(f"{name}: N/A")

    else:

        print(f"{name}: {value:.8f}")

# ==========================================
# 13. VALIDASI MATEMATIS
# ==========================================

# Memastikan kernel identity tidak
# mengubah sinyal pada mode terpusat.

identity = make_kernel(
    "identity",
    M
)

identity_output = padded_convolution(
    x,
    identity,
    boundary
)

# Menguji kemampuan mempertahankan
# sinyal konstan pada Reflect dan Edge.

constant_input = np.ones(20) * 10

constant_kernel = make_kernel(
    "moving_average",
    5
)

constant_reflect = padded_convolution(
    constant_input,
    constant_kernel,
    "reflect"
)

constant_edge = padded_convolution(
    constant_input,
    constant_kernel,
    "edge"
)

checks = {

    "kernel_sum_one":
        bool(np.isclose(np.sum(h), 1)),

    "manual_vs_numpy":
        bool(np.allclose(
            y_manual,
            y_numpy
        )),

    "manual_vs_scipy":
        bool(np.allclose(
            y_manual,
            y_scipy
        )),

    "full_length":
        bool(len(y_full) == N + M - 1),

    "same_length":
        bool(len(y_same) == N),

    "valid_length":
        bool(len(y_valid) == N - M + 1),

    "zero_padding_vs_same":
        bool(np.allclose(
            y_zero,
            y_same
        )),

    "boundary_output_length":
        bool(
            len(y_zero)
            == len(y_reflect)
            == len(y_edge)
            == N
        ),

    "identity_reconstruction":
        bool(np.allclose(
            x,
            identity_output
        )),

    "constant_reflect_preserved":
        bool(np.allclose(
            constant_reflect,
            constant_input
        )),

    "constant_edge_preserved":
        bool(np.allclose(
            constant_edge,
            constant_input
        )),

    "residual_reconstruction":
        bool(np.allclose(
            y + residual,
            x
        )),

    "dc_gain_one":
        bool(np.isclose(
            magnitude[0],
            1
        )),

    "linear_phase_group_delay":
        bool(np.allclose(
            gd_causal[response_valid],
            half,
            atol=1e-6
        ))
}

print("\nMATHEMATICAL VALIDATION")
print("-" * 40)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==========================================
# 14. VISUALISASI 10 GRAFIK
# ==========================================

fig, axes = plt.subplots(
    5,
    2,
    figsize=(16, 15)
)

axes = axes.ravel()

# 1. Raw vs cleaned

axes[0].plot(
    t, raw,
    color="#91A4B9",
    alpha=0.7,
    label="Raw"
)

axes[0].plot(
    t, x,
    color="#199DE2",
    label="Cleaned"
)

axes[0].set_title(
    "1. Raw vs Cleaned Signal"
)

axes[0].legend(fontsize=8)

# 2. Impulse response

axes[1].stem(
    np.arange(M) - half,
    h
)

axes[1].set_title(
    f"2. Kernel - {kernel_type}"
)

axes[1].set_xlabel(
    "Centered kernel index"
)

axes[1].set_ylabel("Coefficient")

# 3. Full, Same, Valid

axes[2].plot(
    t_full, y_full,
    color="#7951BE",
    alpha=0.6,
    label="Full"
)

axes[2].plot(
    t_same, y_same,
    color="#0964EB",
    label="Same"
)

axes[2].plot(
    t_valid, y_valid,
    color="#008A7D",
    linestyle="--",
    label="Valid"
)

axes[2].set_title(
    "3. Full vs Same vs Valid"
)

axes[2].legend(fontsize=8)

# 4. Boundary comparison

axes[3].plot(
    t, y_zero,
    label="Zero"
)

axes[3].plot(
    t, y_reflect,
    label="Reflect"
)

axes[3].plot(
    t, y_edge,
    linestyle="--",
    label="Edge"
)

zoom_samples = min(
    N,
    max(20, M * 3)
)

axes[3].set_xlim(
    t[0],
    t[zoom_samples - 1]
)

axes[3].set_title(
    "4. Boundary Comparison - Start"
)

axes[3].legend(fontsize=8)

# 5. Cleaned vs convolved

axes[4].plot(
    t, x,
    color="#91A4B9",
    label="Cleaned"
)

axes[4].plot(
    t, y,
    color="#008A7D",
    linewidth=1.5,
    label="Convolved"
)

axes[4].set_title(
    f"5. Convolved Signal - {boundary}"
)

axes[4].legend(fontsize=8)

# 6. Residual

axes[5].plot(
    t, residual,
    color="#E48B35"
)

axes[5].axhline(
    0,
    color="gray",
    linestyle="--"
)

axes[5].set_title(
    "6. Residual Signal"
)

# 7. Frequency response

axes[6].plot(
    f,
    magnitude_db,
    color="#7951BE"
)

axes[6].set_title(
    "7. Frequency Response"
)

axes[6].set_xlabel("Frequency (Hz)")
axes[6].set_ylabel("Magnitude (dB)")

axes[6].set_ylim(-100, 5)

# 8. Phase response

axes[7].plot(
    f,
    phase_causal,
    color="#0964EB",
    label="Causal"
)

axes[7].plot(
    f,
    phase_centered,
    color="#008A7D",
    linestyle="--",
    label="Centered"
)

axes[7].set_title(
    "8. Phase Response"
)

axes[7].set_xlabel("Frequency (Hz)")
axes[7].set_ylabel("Phase (rad)")

axes[7].legend(fontsize=8)

# 9. Group delay

axes[8].plot(
    f_gd,
    gd_causal,
    color="#0964EB",
    label="Causal"
)

axes[8].plot(
    f_gd,
    gd_centered,
    color="#008A7D",
    label="Centered"
)

axes[8].set_title(
    "9. Group Delay"
)

axes[8].set_xlabel("Frequency (Hz)")
axes[8].set_ylabel("Delay (samples)")

axes[8].legend(fontsize=8)

# 10. Execution time

axes[9].bar(
    ["Manual", "NumPy", "SciPy"],
    [manual_ms, numpy_ms, scipy_ms],
    color=[
        "#E48B35",
        "#0964EB",
        "#008A7D"
    ]
)

axes[9].set_title(
    "10. Execution Time"
)

axes[9].set_ylabel("Time (ms)")
axes[9].set_yscale("log")

# Pengaturan semua grafik

for i, ax in enumerate(axes):

    ax.grid(
        True,
        alpha=0.25
    )

    if i in [0, 2, 3, 4, 5]:

        ax.set_xlabel(
            "Time (seconds)"
        )

        ax.set_ylabel(
            "Sensor Response"
        )

fig.suptitle(
    "CONVOLUTION LABORATORY\n"
    f"{sensor} | "
    f"{kernel_type} | "
    f"Kernel size: {M}",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)

# ==========================================
# 15. EXPORT PNG DAN SVG
# ==========================================

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    EXPORT_DIR / "05_beef_convolution.png",
    dpi=300,
    facecolor="white"
)

fig.savefig(
    EXPORT_DIR / "05_beef_convolution.svg"
)

# ==========================================
# 16. EXPORT SIGNAL CSV
# ==========================================

result_df = pd.DataFrame({

    "time_seconds": t,

    "raw": raw,

    "cleaned": x,

    "convolved_zero": y_zero,

    "convolved_reflect": y_reflect,

    "convolved_edge": y_edge,

    "selected_output": y,

    "residual": residual
})

result_df.to_csv(
    EXPORT_DIR / "05_beef_convolution.csv",
    index=False
)

# Setiap mode memiliki panjang berbeda.

for mode, axis, values in [

    ("full", t_full, y_full),

    ("same", t_same, y_same),

    ("valid", t_valid, y_valid)
]:

    pd.DataFrame({

        "time_seconds": axis,

        "output": values

    }).to_csv(

        EXPORT_DIR / (
            f"05_beef_conv_{mode}.csv"
        ),

        index=False
    )

# ==========================================
# 17. EXPORT FREQUENCY RESPONSE
# ==========================================

response_df = pd.DataFrame({

    "frequency_hz": f,

    "magnitude": magnitude,

    "magnitude_db": magnitude_db,

    "phase_causal_rad": phase_causal,

    "phase_centered_rad": phase_centered,

    "group_delay_causal_samples":
        gd_causal,

    "group_delay_centered_samples":
        gd_centered
})

response_df.to_csv(

    EXPORT_DIR / (
        "05_beef_frequency_response.csv"
    ),

    index=False
)

# ==========================================
# 18. EXPORT KERNEL
# ==========================================

pd.DataFrame({

    "kernel_index": np.arange(M) - half,

    "coefficient": h

}).to_csv(

    EXPORT_DIR / "05_beef_kernel.csv",

    index=False
)

# ==========================================
# 19. EXPORT AUDIT JSON
# ==========================================

report = {

    "dataset": provenance["dataset"],

    "recording": provenance["recording"],

    "sensor": sensor,

    "input_file": INPUT_FILE.name,

    "input_stage": "cleaned",

    "baseline_mode": "none",

    "kernel_type": kernel_type,

    "kernel_size": M,

    "kernel_coefficients": h.tolist(),

    "gaussian_sigma": gaussian_sigma,

    "boundary": boundary,

    "sampling_period_seconds": Ts,

    "sampling_frequency_hz": fs,

    "nyquist_hz": nyquist,

    "input_samples": N,

    "full_samples": len(y_full),

    "same_samples": len(y_same),

    "valid_samples": len(y_valid),

    "causal_delay_samples": half,

    "causal_delay_seconds":
        theoretical_delay_seconds,

    "centered_nominal_delay_samples": 0,

    "metrics": metrics,

    "validation": checks
}

with open(

    EXPORT_DIR / "05_beef_convolution_audit.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )

print("\nEXPORT BERHASIL")

print("Lokasi:", EXPORT_DIR)

print(
    "Validasi berhasil:",
    sum(checks.values()),
    "/",
    len(checks)
)

if all(checks.values()):

    print("SEMUA VALIDASI MATEMATIS PASS")

else:

    print("WARNING: ADA VALIDASI GAGAL")

plt.show()
