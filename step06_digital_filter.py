
from pathlib import Path
from scipy import signal
from scipy import stats
from scipy.integrate import trapezoid
from numpy.lib.stride_tricks import sliding_window_view
from time import perf_counter
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_ROOT = ROOT / "exports" / "learning"

INPUT_FILE = EXPORT_ROOT / "02_beef_cleaning.csv"
AUDIT_FILE = EXPORT_ROOT / "02_beef_audit.json"

# Filter parameters
WINDOW = 11
GAUSSIAN_SIGMA = 2.0
SAVGOL_ORDER = 3
HAMPEL_SIGMA = 3.0
TRIM_PROPORTION = 0.2

FIR_TAPS = 31
BUTTER_ORDER = 3

LOWPASS_CUTOFF = 0.002
HIGHPASS_CUTOFF = 0.0005

BANDPASS_LOW = 0.0005
BANDPASS_HIGH = 0.003

# causal or zero_phase
IIR_MODE = "zero_phase"

BASELINE_SAMPLES = 30

# auto or specific filter name
SELECTED_METHOD = "auto"

# ==================================================
# 2. LOAD CLEANED SIGNAL
# ==================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Jalankan Step 02 terlebih dahulu."
    )

data = pd.read_csv(INPUT_FILE)

with open(AUDIT_FILE, encoding="utf-8") as file:
    provenance = json.load(file)

t = data["time_seconds"].to_numpy(dtype=float)
raw = data["raw"].to_numpy(dtype=float)
x = data["cleaned"].to_numpy(dtype=float)

sensor = provenance["sensor"]

if provenance["dataset"] != "beef":
    raise ValueError("Script ini khusus dataset Beef.")

if provenance["audit"]["excluded"]:
    raise ValueError("Sinyal belum lolos cleaning.")

if not np.all(np.isfinite(x)):
    raise ValueError("Cleaned signal tidak finite.")

if not np.all(np.isfinite(t)):
    raise ValueError("Sumbu waktu tidak valid.")

N = len(x)

if N != len(t) or N < 3:
    raise ValueError("Dimensi sinyal tidak valid.")

dt = np.diff(t)

if np.any(dt <= 0):
    raise ValueError("Timestamp tidak monoton.")

Ts = float(np.median(dt))

if not np.allclose(dt, Ts):
    raise ValueError(
        "Filter berbasis Hz memerlukan sampling regular."
    )

fs = 1 / Ts
nyquist = fs / 2

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 06 - DIGITAL FILTER LAB")
print("=" * 65)

print("Dataset:", provenance["dataset"])
print("Recording:", provenance["recording"])
print("Sensor:", sensor)
print("Samples:", N)
print("Sampling period:", Ts)
print("Sampling frequency:", fs)
print("Nyquist:", nyquist)
print("IIR mode:", IIR_MODE)

# ==================================================
# 3. PARAMETER VALIDATION
# ==================================================

if WINDOW < 3 or WINDOW % 2 == 0:
    raise ValueError("Window harus ganjil dan >= 3.")

if WINDOW > N:
    raise ValueError("Window melebihi panjang sinyal.")

if not 0 <= SAVGOL_ORDER < WINDOW:
    raise ValueError("Polynomial order tidak valid.")

if GAUSSIAN_SIGMA <= 0 or HAMPEL_SIGMA <= 0:
    raise ValueError("Sigma harus positif.")

if not 0 <= TRIM_PROPORTION < 0.5:
    raise ValueError("Trim proportion tidak valid.")

if FIR_TAPS < 3 or FIR_TAPS % 2 == 0:
    raise ValueError("FIR taps harus ganjil.")

if FIR_TAPS > N:
    raise ValueError("FIR taps melebihi panjang sinyal.")

if BUTTER_ORDER < 1:
    raise ValueError("Butterworth order tidak valid.")

if not 0 < LOWPASS_CUTOFF < nyquist:
    raise ValueError("Lowpass cutoff tidak valid.")

if not 0 < HIGHPASS_CUTOFF < nyquist:
    raise ValueError("Highpass cutoff tidak valid.")

if not 0 < BANDPASS_LOW < BANDPASS_HIGH < nyquist:
    raise ValueError("Bandpass cutoff tidak valid.")

if IIR_MODE not in ("causal", "zero_phase"):
    raise ValueError("IIR mode tidak dikenal.")

if not 2 <= BASELINE_SAMPLES <= N:
    raise ValueError("Baseline samples tidak valid.")

print("\nPARAMETER VALIDATION: PASS")

# ==================================================
# 4. GENERAL FILTER FUNCTIONS
# ==================================================

def centered_fir(values, kernel):

    half = len(kernel) // 2

    padded = np.pad(
        values,
        half,
        mode="reflect"
    )

    return signal.convolve(
        padded,
        kernel,
        mode="valid",
        method="direct"
    )


def local_windows(values, size):

    half = size // 2

    padded = np.pad(
        values,
        half,
        mode="reflect"
    )

    return sliding_window_view(
        padded,
        size
    )


def median_filter(values):

    windows = local_windows(
        values,
        WINDOW
    )

    return np.median(
        windows,
        axis=1
    )


def hampel_filter(values):

    windows = local_windows(
        values,
        WINDOW
    )

    medians = np.median(
        windows,
        axis=1
    )

    mad = np.median(
        np.abs(
            windows - medians[:, None]
        ),
        axis=1
    )

    robust_std = 1.4826 * mad

    # MAD nol tidak langsung digunakan
    # untuk menandai seluruh perubahan.

    mask = (
        (robust_std > 1e-12)
        &
        (
            np.abs(values - medians)
            > HAMPEL_SIGMA * robust_std
        )
    )

    result = values.copy()
    result[mask] = medians[mask]

    return result


def trimmed_mean_filter(values):

    windows = local_windows(
        values,
        WINDOW
    )

    return stats.trim_mean(
        windows,
        proportiontocut=TRIM_PROPORTION,
        axis=1
    )


def execute_iir(values, sos):

    if IIR_MODE == "causal":

        # Inisialisasi filter berdasarkan
        # nilai sampel awal.

        zi = signal.sosfilt_zi(sos)

        y, _ = signal.sosfilt(
            sos,
            values,
            zi=zi * values[0]
        )

        return y

    return signal.sosfiltfilt(
        sos,
        values
    )

# ==================================================
# 5. FREQUENCY RESPONSE FUNCTIONS
# ==================================================

def make_response(f, H, phase=None):

    magnitude = np.abs(H)

    if phase is None:
        phase = np.unwrap(np.angle(H))
    else:
        phase = np.asarray(phase, dtype=float)

    omega = 2 * np.pi * f / fs

    group_delay = -np.gradient(
        phase,
        omega
    )

    valid = magnitude > 1e-8

    # Masking titik dekat perubahan fase tajam
    # dan spectral null.

    phase_jump = np.zeros(
        len(phase),
        dtype=bool
    )

    jumps = np.abs(np.diff(phase)) > 0.5

    phase_jump[:-1] |= jumps
    phase_jump[1:] |= jumps

    group_delay[
        (~valid) | phase_jump
    ] = np.nan

    phase = phase.copy()
    phase[~valid] = np.nan

    return {

        "frequency_hz": f,

        "magnitude": magnitude,

        "magnitude_db":
            20 * np.log10(
                np.maximum(
                    magnitude,
                    1e-12
                )
            ),

        "phase_rad": phase,

        "group_delay_samples":
            group_delay,

        "group_delay_seconds":
            group_delay / fs
    }


def fir_response(kernel):

    f, H = signal.freqz(
        kernel,
        worN=2048,
        fs=fs
    )

    # Koreksi delay nominal karena
    # implementasi FIR menggunakan
    # centered convolution.

    half = len(kernel) // 2

    omega = 2 * np.pi * f / fs

    H = H * np.exp(
        1j * omega * half
    )

    return make_response(f, H)


def iir_response(sos):

    f, H = signal.sosfreqz(
        sos,
        worN=2048,
        fs=fs
    )

    if IIR_MODE == "zero_phase":

        # Forward-backward filtering
        # memiliki magnitudo |H|^2
        # dan fase nominal nol.

        H_effective = np.abs(H) ** 2

        return make_response(
            f,
            H_effective,
            phase=np.zeros(len(f))
        )

    return make_response(f, H)

# ==================================================
# 6. REGISTER FILTER RESULTS
# ==================================================

results = {}
responses = {}
metadata = {}


def register(
    name,
    category,
    function,
    response=None,
    smoothing_candidate=False
):

    start = perf_counter()

    y = np.asarray(
        function(),
        dtype=float
    )

    elapsed_ms = (
        perf_counter() - start
    ) * 1000

    if len(y) != N:
        raise ValueError(
            f"Output length invalid: {name}"
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            f"Output tidak finite: {name}"
        )

    results[name] = y

    metadata[name] = {

        "category": category,

        "execution_time_ms": elapsed_ms,

        "smoothing_candidate":
            smoothing_candidate
    }

    if response is not None:
        responses[name] = response

    print(
        f"{name:20s} "
        f"SUCCESS | {elapsed_ms:.3f} ms"
    )

# ==================================================
# 7. LINEAR SMOOTHING FILTERS
# ==================================================

print("\nEXECUTING DIGITAL FILTERS")
print("-" * 65)

# 01 - Moving Average

h_ma = np.ones(WINDOW) / WINDOW

register(
    "moving_average",
    "linear_smoothing",
    lambda: centered_fir(x, h_ma),
    fir_response(h_ma),
    True
)

# 02 - Gaussian

h_gaussian = signal.windows.gaussian(
    WINDOW,
    std=GAUSSIAN_SIGMA
)

h_gaussian /= np.sum(h_gaussian)

register(
    "gaussian",
    "linear_smoothing",
    lambda: centered_fir(x, h_gaussian),
    fir_response(h_gaussian),
    True
)

# 03 - Savitzky-Golay

h_savgol = signal.savgol_coeffs(
    WINDOW,
    SAVGOL_ORDER,
    use="conv"
)

register(
    "savgol",
    "linear_smoothing",
    lambda: centered_fir(x, h_savgol),
    fir_response(h_savgol),
    True
)

# ==================================================
# 8. NON-LINEAR FILTERS
# ==================================================

# 04 - Median

register(
    "median",
    "non_linear",
    lambda: median_filter(x),
    smoothing_candidate=True
)

# 05 - Hampel

register(
    "hampel",
    "non_linear",
    lambda: hampel_filter(x),
    smoothing_candidate=True
)

# 06 - Trimmed Mean

register(
    "trimmed_mean",
    "non_linear",
    lambda: trimmed_mean_filter(x),
    smoothing_candidate=True
)

# 07 - Linear Detrend

register(
    "detrend",
    "preprocessing",
    lambda: signal.detrend(
        x,
        type="linear"
    )
)

# ==================================================
# 9. FIR FREQUENCY-SELECTIVE FILTERS
# ==================================================

# 08 - FIR Lowpass

h_fir_lp = signal.firwin(
    FIR_TAPS,
    LOWPASS_CUTOFF,
    fs=fs,
    pass_zero="lowpass",
    window="hamming"
)

register(
    "fir_lowpass",
    "fir",
    lambda: centered_fir(x, h_fir_lp),
    fir_response(h_fir_lp),
    True
)

# 09 - FIR Highpass

h_fir_hp = signal.firwin(
    FIR_TAPS,
    HIGHPASS_CUTOFF,
    fs=fs,
    pass_zero="highpass",
    window="hamming"
)

register(
    "fir_highpass",
    "fir",
    lambda: centered_fir(x, h_fir_hp),
    fir_response(h_fir_hp)
)

# 10 - FIR Bandpass

h_fir_bp = signal.firwin(
    FIR_TAPS,
    [BANDPASS_LOW, BANDPASS_HIGH],
    fs=fs,
    pass_zero="bandpass",
    window="hamming"
)

register(
    "fir_bandpass",
    "fir",
    lambda: centered_fir(x, h_fir_bp),
    fir_response(h_fir_bp)
)

# ==================================================
# 10. BUTTERWORTH IIR FILTERS
# ==================================================

# 11 - Butterworth Lowpass

sos_lp = signal.butter(
    BUTTER_ORDER,
    LOWPASS_CUTOFF,
    btype="lowpass",
    fs=fs,
    output="sos"
)

register(
    "butterworth_lp",
    "iir",
    lambda: execute_iir(x, sos_lp),
    iir_response(sos_lp),
    True
)

# 12 - Butterworth Highpass

sos_hp = signal.butter(
    BUTTER_ORDER,
    HIGHPASS_CUTOFF,
    btype="highpass",
    fs=fs,
    output="sos"
)

register(
    "butterworth_hp",
    "iir",
    lambda: execute_iir(x, sos_hp),
    iir_response(sos_hp)
)

# 13 - Butterworth Bandpass

sos_bp = signal.butter(
    BUTTER_ORDER,
    [BANDPASS_LOW, BANDPASS_HIGH],
    btype="bandpass",
    fs=fs,
    output="sos"
)

register(
    "butterworth_bp",
    "iir",
    lambda: execute_iir(x, sos_bp),
    iir_response(sos_bp)
)

# ==================================================
# 11. QUANTITATIVE SIGNAL METRICS
# ==================================================

def rms(values):

    return float(
        np.sqrt(
            np.mean(values ** 2)
        )
    )


def roughness(values):

    return float(
        np.mean(
            np.diff(values) ** 2
        )
    )


def percent_change(before, after):

    if abs(before) < 1e-12:
        return None

    return float(
        100 * (after - before)
        / abs(before)
    )


raw_finite = raw[np.isfinite(raw)]

rms_raw = (
    rms(raw_finite)
    if len(raw_finite) > 0
    else None
)

roughness_input = roughness(x)

auc_input = float(
    trapezoid(x, t)
)

peak_input = float(np.max(x))

peak_index = int(np.argmax(x))

summary = []

for name, y in results.items():

    residual = x - y

    roughness_output = roughness(y)

    ratio = (

        roughness_output
        / roughness_input

        if roughness_input > 1e-12

        else None
    )

    auc_output = float(
        trapezoid(y, t)
    )

    peak_output = float(np.max(y))

    peak_shift = int(
        np.argmax(y) - peak_index
    )

    row = {

        "method": name,

        "category":
            metadata[name]["category"],

        "rms_raw": rms_raw,

        "rms_cleaned": rms(x),

        "rms_filtered": rms(y),

        "baseline_std_input":
            float(np.std(
                x[:BASELINE_SAMPLES]
            )),

        "baseline_std":
            float(np.std(
                y[:BASELINE_SAMPLES]
            )),

        "roughness_ratio": ratio,

        "residual_rmse": rms(residual),

        "peak_shift_samples": peak_shift,

        "peak_shift_seconds":
            peak_shift * Ts,

        "peak_amplitude_change_pct":
            percent_change(
                peak_input,
                peak_output
            ),

        "auc_change_pct":
            percent_change(
                auc_input,
                auc_output
            ),

        "execution_time_ms":
            metadata[name]["execution_time_ms"],

        "smoothing_candidate":
            metadata[name]["smoothing_candidate"],

        "score": None
    }

    summary.append(row)

# ==================================================
# 12. ADAPTIVE FILTER RECOMMENDATION
# ==================================================

# Hanya filter yang bertujuan smoothing
# yang dapat dibandingkan dalam ranking.

# Bobot:
# Roughness reduction = 40%
# Peak preservation   = 25%
# AUC preservation    = 25%
# Peak location       = 10%

for row in summary:

    if not row["smoothing_candidate"]:
        continue

    ratio = row["roughness_ratio"]

    peak_change = row[
        "peak_amplitude_change_pct"
    ]

    auc_change = row["auc_change_pct"]

    shift = abs(
        row["peak_shift_samples"]
    )

    if any(
        value is None
        for value in (
            ratio,
            peak_change,
            auc_change
        )
    ):
        continue

    rough_score = np.clip(
        1 - ratio,
        0,
        1
    )

    peak_score = np.clip(
        1 - abs(peak_change) / 10,
        0,
        1
    )

    auc_score = np.clip(
        1 - abs(auc_change) / 10,
        0,
        1
    )

    delay_score = np.clip(
        1 - shift / WINDOW,
        0,
        1
    )

    score = 100 * (

        0.40 * rough_score

        + 0.25 * peak_score

        + 0.25 * auc_score

        + 0.10 * delay_score
    )

    row["score"] = float(score)


ranked = sorted(

    [
        row
        for row in summary
        if row["score"] is not None
    ],

    key=lambda row: row["score"],

    reverse=True
)

if not ranked:
    raise ValueError(
        "Tidak ada kandidat smoothing "
        "yang dapat diberi skor."
    )

recommended = ranked[0]["method"]

if SELECTED_METHOD == "auto":
    selected = recommended
else:
    selected = SELECTED_METHOD

if selected not in results:
    raise ValueError("Selected method tidak dikenal.")

y = results[selected]
residual = x - y

summary_df = pd.DataFrame(summary)
ranking_df = pd.DataFrame(ranked)

print("\nFILTER COMPARISON")
print("-" * 65)

columns = [

    "method",
    "roughness_ratio",
    "residual_rmse",
    "peak_amplitude_change_pct",
    "auc_change_pct",
    "score"
]

print(
    summary_df[columns]
    .round(6)
    .to_string(index=False)
)

print("\nADAPTIVE RECOMMENDATION")
print("-" * 65)

print(
    ranking_df[
        ["method", "score"]
    ].round(4).to_string(index=False)
)

print("\nRecommended:", recommended)
print("Selected:", selected)

# ==================================================
# 13. CAUSAL VS ZERO-PHASE COMPARISON
# ==================================================

zi = signal.sosfilt_zi(sos_lp)

y_causal, _ = signal.sosfilt(
    sos_lp,
    x,
    zi=zi * x[0]
)

y_zero_phase = signal.sosfiltfilt(
    sos_lp,
    x
)

# ==================================================
# 14. MATHEMATICAL VALIDATION
# ==================================================

# Manual Moving Average
windows = local_windows(x, WINDOW)

manual_ma = np.array([

    sum(row) / WINDOW

    for row in windows
])

# Independent Savitzky-Golay reference
savgol_reference = signal.savgol_filter(
    x,
    WINDOW,
    SAVGOL_ORDER,
    mode="mirror"
)

# Constant signal test
constant = np.ones(100) * 10

# Butterworth poles
_, poles, _ = signal.sos2zpk(sos_lp)

checks = {

    "all_13_methods_executed":
        bool(len(results) == 13),

    "all_outputs_same_length":
        bool(all(
            len(v) == N
            for v in results.values()
        )),

    "all_outputs_finite":
        bool(all(
            np.all(np.isfinite(v))
            for v in results.values()
        )),

    "moving_average_manual":
        bool(np.allclose(
            manual_ma,
            results["moving_average"]
        )),

    "gaussian_kernel_normalized":
        bool(np.isclose(
            np.sum(h_gaussian),
            1.0
        )),

    "savgol_reference":
        bool(np.allclose(
            savgol_reference,
            results["savgol"]
        )),

    "median_constant_preserved":
        bool(np.allclose(
            median_filter(constant),
            constant
        )),

    "moving_average_constant_preserved":
        bool(np.allclose(
            centered_fir(constant, h_ma),
            constant
        )),

    "butterworth_lp_stability":
        bool(np.all(
            np.abs(poles) < 1
        )),

    "nonlinear_has_no_lti_response":
        bool(all(
            name not in responses
            for name in (
                "median",
                "hampel",
                "trimmed_mean"
            )
        )),

    "detrend_mean_zero":
        bool(np.isclose(
            np.mean(results["detrend"]),
            0
        )),

    "residual_reconstruction":
        bool(np.allclose(
            y + residual,
            x
        )),

    "ranking_valid":
        bool(all(
            0 <= row["score"] <= 100
            and row["smoothing_candidate"]
            for row in ranked
        )),

    "ranking_order":
        bool(all(
            ranked[i]["score"]
            >= ranked[i + 1]["score"]
            for i in range(len(ranked) - 1)
        ))
}

print("\nMATHEMATICAL VALIDATION")
print("-" * 65)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==================================================
# 15. CREATE UNIQUE EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (
    EXPORT_ROOT
    / f"06_digital_filter_{run_id}"
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

# ==================================================
# 16. FIGURE 1 - ALL FILTER COMPARISONS
# ==================================================

fig1, axes = plt.subplots(
    5,
    3,
    figsize=(17, 15)
)

axes = axes.ravel()

axes[0].plot(
    t,
    raw,
    color="#647D96",
    linewidth=0.9
)

axes[0].set_title("Raw Signal")

axes[1].plot(
    t,
    x,
    color="#199DE2",
    linewidth=0.9
)

axes[1].set_title("Cleaned Signal")

for ax, (name, output) in zip(
    axes[2:],
    results.items()
):

    ax.plot(
        t,
        output,
        color="#008A7D",
        linewidth=0.9
    )

    ax.set_title(
        name.replace("_", " ").title()
    )

for ax in axes:

    ax.grid(
        True,
        alpha=0.25
    )

    ax.set_xlabel(
        "Time (s)",
        fontsize=8
    )

    ax.set_ylabel(
        "Response",
        fontsize=8
    )

fig1.suptitle(
    f"Digital Filter Comparison - {sensor}",
    fontsize=17,
    fontweight="bold"
)

fig1.tight_layout(
    rect=[0, 0, 1, 0.96]
)

# ==================================================
# 17. FIGURE 2 - SELECTED FILTER DIAGNOSTICS
# ==================================================

fig2, axes = plt.subplots(
    3,
    2,
    figsize=(15, 10)
)

axes = axes.ravel()

# Raw, Cleaned, Filtered

axes[0].plot(
    t, raw,
    color="#91A4B9",
    alpha=0.6,
    label="Raw"
)

axes[0].plot(
    t, x,
    color="#199DE2",
    alpha=0.7,
    label="Cleaned"
)

axes[0].plot(
    t, y,
    color="#008A7D",
    linewidth=1.5,
    label="Filtered"
)

axes[0].set_title(
    "1. Raw / Cleaned / Filtered"
)

axes[0].legend(fontsize=8)
axes[0].set_xlabel("Time (s)")

# Residual

axes[1].plot(
    t,
    residual,
    color="#E48B35"
)

axes[1].axhline(
    0,
    color="gray",
    linestyle="--"
)

axes[1].set_title("2. Residual Signal")
axes[1].set_xlabel("Time (s)")

# LTI or Non-LTI diagnostics

if selected in responses:

    response = responses[selected]

    f = response["frequency_hz"]

    axes[2].plot(
        f,
        response["magnitude_db"],
        color="#7951BE"
    )

    axes[2].set_title(
        "3. Ideal Frequency Response"
    )

    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Magnitude (dB)")
    axes[2].set_ylim(-120, 10)

    axes[3].plot(
        f,
        response["phase_rad"],
        color="#0964EB"
    )

    axes[3].set_title(
        "4. Phase Response"
    )

    axes[3].set_xlabel("Frequency (Hz)")
    axes[3].set_ylabel("Phase (rad)")

    axes[4].plot(
        f,
        response["group_delay_samples"],
        color="#008A7D"
    )

    axes[4].set_title(
        "5. Group Delay"
    )

    axes[4].set_xlabel("Frequency (Hz)")
    axes[4].set_ylabel("Delay (samples)")

else:

    axes[2].plot(
        t,
        np.abs(residual),
        color="#D64545"
    )

    axes[2].set_title(
        "3. Local Absolute Deviation"
    )

    axes[2].set_xlabel("Time (s)")

    axes[3].axis("off")
    axes[4].axis("off")

    axes[3].text(
        0.5, 0.5,
        "No global LTI frequency response",
        ha="center",
        va="center",
        wrap=True,
        transform=axes[3].transAxes
    )

    axes[4].text(
        0.5, 0.5,
        "Phase and group delay: N/A",
        ha="center",
        va="center",
        transform=axes[4].transAxes
    )

# Causal vs zero-phase

axes[5].plot(
    t, x,
    color="#91A4B9",
    label="Cleaned"
)

axes[5].plot(
    t, y_causal,
    color="#0964EB",
    label="Causal"
)

axes[5].plot(
    t, y_zero_phase,
    color="#008A7D",
    label="Zero-phase"
)

axes[5].set_title(
    "6. Butterworth LP: Causal vs Offline"
)

axes[5].set_xlabel("Time (s)")
axes[5].legend(fontsize=8)

for ax in axes:
    ax.grid(True, alpha=0.25)

fig2.suptitle(

    f"Selected Filter: {selected}\n"

    f"Sensor: {sensor}",

    fontsize=16,
    fontweight="bold"
)

fig2.tight_layout(
    rect=[0, 0, 1, 0.94]
)

# ==================================================
# 18. FIGURE 3 - ADAPTIVE RECOMMENDATION
# ==================================================

fig3, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6)
)

ranking_plot = ranking_df.sort_values(
    "score",
    ascending=True
)

axes[0].barh(

    ranking_plot["method"],

    ranking_plot["score"],

    color="#199DE2"
)

axes[0].set_xlim(0, 100)

axes[0].set_title(
    "Smoothing Recommendation Score"
)

axes[0].set_xlabel("Heuristic Score")

rough_plot = summary_df.dropna(
    subset=["roughness_ratio"]
)

axes[1].barh(

    rough_plot["method"],

    rough_plot["roughness_ratio"],

    color="#008A7D"
)

axes[1].axvline(

    1,

    color="#D64545",

    linestyle="--",

    label="Input roughness"
)

axes[1].set_title(
    "Roughness Ratio - All Methods"
)

axes[1].set_xlabel("Ratio")
axes[1].legend(fontsize=8)

for ax in axes:
    ax.grid(
        True,
        axis="x",
        alpha=0.25
    )

fig3.tight_layout()

# ==================================================
# 19. EXPORT MAIN FIGURES
# ==================================================

figures = {

    "filter_comparison": fig1,

    "selected_filter_diagnostics": fig2,

    "adaptive_recommendation": fig3
}

for name, fig in figures.items():

    fig.savefig(

        EXPORT_DIR / f"{name}.png",

        dpi=300,

        facecolor="white"
    )

    fig.savefig(

        EXPORT_DIR / f"{name}.svg"
    )

# ==================================================
# 20. EXPORT CSV RESULTS
# ==================================================

output_table = pd.DataFrame({

    "time_seconds": t,

    "raw": raw,

    "cleaned": x
})

for name, values in results.items():

    output_table[name] = values

    output_table[
        f"residual_{name}"
    ] = x - values

output_table.to_csv(

    EXPORT_DIR / "all_filtered_signals.csv",

    index=False
)

summary_df.to_csv(

    EXPORT_DIR / "filter_metrics.csv",

    index=False
)

ranking_df.to_csv(

    EXPORT_DIR / "filter_ranking.csv",

    index=False
)

pd.DataFrame({

    "time_seconds": t,

    "cleaned": x,

    "causal": y_causal,

    "zero_phase": y_zero_phase

}).to_csv(

    EXPORT_DIR / "causal_vs_zero_phase.csv",

    index=False
)

# ==================================================
# 21. EXPORT EACH FILTER DIAGNOSTIC
# ==================================================

DETAIL_DIR = EXPORT_DIR / "individual_filters"

DETAIL_DIR.mkdir()

for name, values in results.items():

    # Individual waveform
    # and residual diagnostics

    individual, ax = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    ax = ax.ravel()

    ax[0].plot(
        t, raw,
        color="#91A4B9",
        alpha=0.5,
        label="Raw"
    )

    ax[0].plot(
        t, x,
        color="#199DE2",
        label="Cleaned"
    )

    ax[0].plot(
        t, values,
        color="#008A7D",
        label="Filtered"
    )

    ax[0].set_title("Signal Comparison")
    ax[0].set_xlabel("Time (s)")
    ax[0].legend(fontsize=8)

    local_residual = x - values

    ax[1].plot(
        t,
        local_residual,
        color="#E48B35"
    )

    ax[1].set_title("Residual")
    ax[1].set_xlabel("Time (s)")

    if name in responses:

        response = responses[name]

        pd.DataFrame(response).to_csv(

            DETAIL_DIR
            / f"{name}_response.csv",

            index=False
        )

        ax[2].plot(

            response["frequency_hz"],

            response["magnitude_db"],

            color="#7951BE"
        )

        ax[2].set_title("Frequency Response")
        ax[2].set_xlabel("Frequency (Hz)")
        ax[2].set_ylabel("Magnitude (dB)")
        ax[2].set_ylim(-120, 10)

        ax[3].plot(

            response["frequency_hz"],

            response["group_delay_samples"],

            color="#0964EB"
        )

        ax[3].set_title("Group Delay")
        ax[3].set_xlabel("Frequency (Hz)")
        ax[3].set_ylabel("Samples")

        # Separate phase figure

        phase_fig, phase_ax = plt.subplots(
            figsize=(8, 4)
        )

        phase_ax.plot(

            response["frequency_hz"],

            response["phase_rad"],

            color="#7951BE"
        )

        phase_ax.set_title(
            f"Phase Response - {name}"
        )

        phase_ax.set_xlabel(
            "Frequency (Hz)"
        )

        phase_ax.set_ylabel(
            "Phase (rad)"
        )

        phase_ax.grid(True, alpha=0.25)

        phase_fig.tight_layout()

        for ext in ("png", "svg"):

            phase_fig.savefig(

                DETAIL_DIR
                / f"{name}_phase.{ext}",

                dpi=300,

                facecolor="white"
            )

        plt.close(phase_fig)

    else:

        ax[2].plot(
            t,
            np.abs(local_residual),
            color="#D64545"
        )

        ax[2].set_title(
            "Local Absolute Deviation"
        )

        ax[2].set_xlabel("Time (s)")

        ax[3].axis("off")

        ax[3].text(
            0.5, 0.5,
            "Not a global LTI system.\n"
            "Frequency response: N/A",
            ha="center",
            va="center",
            transform=ax[3].transAxes
        )

    for axis in ax:

        axis.grid(
            True,
            alpha=0.25
        )

    individual.suptitle(
        name.replace("_", " ").title(),
        fontsize=15
    )

    individual.tight_layout()

    for ext in ("png", "svg"):

        individual.savefig(

            DETAIL_DIR
            / f"{name}.{ext}",

            dpi=300,

            facecolor="white"
        )

    plt.close(individual)

# ==================================================
# 22. EXPORT AUDIT JSON
# ==================================================

report = {

    "dataset": provenance["dataset"],

    "recording": provenance["recording"],

    "sensor": sensor,

    "input_file": INPUT_FILE.name,

    "input_stage": "cleaned",

    "baseline_mode": "none",

    "sampling_period_seconds": Ts,

    "sampling_frequency_hz": fs,

    "nyquist_hz": nyquist,

    "n_samples": N,

    "parameters": {

        "window": WINDOW,

        "gaussian_sigma": GAUSSIAN_SIGMA,

        "savgol_order": SAVGOL_ORDER,

        "hampel_sigma": HAMPEL_SIGMA,

        "trim_proportion": TRIM_PROPORTION,

        "fir_taps": FIR_TAPS,

        "butterworth_order": BUTTER_ORDER,

        "lowpass_cutoff_hz": LOWPASS_CUTOFF,

        "highpass_cutoff_hz": HIGHPASS_CUTOFF,

        "bandpass_low_hz": BANDPASS_LOW,

        "bandpass_high_hz": BANDPASS_HIGH,

        "iir_mode": IIR_MODE
    },

    "recommendation_weights": {

        "roughness_reduction": 0.40,

        "peak_preservation": 0.25,

        "auc_preservation": 0.25,

        "peak_location": 0.10
    },

    "recommendation_is_heuristic": True,

    "recommended_filter": recommended,

    "selected_filter": selected,

    "validation": checks,

    "metrics": summary,

    "scientific_notes": [

        "Ranking is restricted to smoothing candidates.",

        "Residual is not necessarily pure noise.",

        "Initial 30 samples are exploratory baseline.",

        "Frequency responses describe ideal kernels.",

        "Finite recording boundary effects remain.",

        "Zero-phase filtering is offline processing."
    ]
}

with open(

    EXPORT_DIR / "filter_audit.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        report,

        file,

        indent=4,

        allow_nan=False
    )

# ==================================================
# 23. FINAL STATUS
# ==================================================

print("\n" + "=" * 65)
print("DIGITAL FILTER LAB COMPLETED")
print("=" * 65)

print("Methods executed:", len(results))

print("Recommended:", recommended)

print("Selected:", selected)

print(
    "Validation:",
    sum(checks.values()),
    "/",
    len(checks)
)

print("Export directory:", EXPORT_DIR)

if all(checks.values()):

    print("SEMUA VALIDASI MATEMATIS PASS")

else:

    print("WARNING: ADA VALIDASI GAGAL")

plt.show()
