
from pathlib import Path
from datetime import datetime
from time import perf_counter
from scipy import signal
from scipy.integrate import trapezoid

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = ROOT / "exports" / "learning"

CLEANING_FILE = (
    EXPORT_ROOT / "02_beef_cleaning.csv"
)

CLEANING_AUDIT = (
    EXPORT_ROOT / "02_beef_audit.json"
)

# FFT parameters
WINDOW_TYPE = "hann"
ZERO_PADDING_FACTOR = 4
MANUAL_DFT_SAMPLES = 128

# Welch parameters
WELCH_NPERSEG = 256
WELCH_OVERLAP = 0.5

# STFT parameters
STFT_NPERSEG = 256
STFT_OVERLAP = 0.75

# Remove DC component before spectral analysis
REMOVE_MEAN = True

# Exploratory frequency bands in Hz
BANDS = {
    "low": (0.0, 0.0005),
    "middle": (0.0005, 0.002),
    "high": (0.002, None)
}

# ==================================================
# 2. FIND LATEST FILTER RESULT
# ==================================================

filter_runs = sorted([
    folder
    for folder in EXPORT_ROOT.glob(
        "06_digital_filter_*"
    )
    if folder.is_dir()
    and (folder / "filter_audit.json").exists()
    and (
        folder / "all_filtered_signals.csv"
    ).exists()
])

if not filter_runs:
    raise FileNotFoundError(
        "Jalankan Step 06 terlebih dahulu."
    )

FILTER_DIR = filter_runs[-1]

with open(
    FILTER_DIR / "filter_audit.json",
    encoding="utf-8"
) as file:

    filter_audit = json.load(file)

with open(
    CLEANING_AUDIT,
    encoding="utf-8"
) as file:

    cleaning_audit = json.load(file)

if not all(
    filter_audit["validation"].values()
):
    raise ValueError(
        "Validasi Step 06 belum seluruhnya PASS."
    )

selected_filter = filter_audit[
    "selected_filter"
]

# ==================================================
# 3. LOAD SIGNALS
# ==================================================

cleaning_data = pd.read_csv(
    CLEANING_FILE
)

filter_data = pd.read_csv(
    FILTER_DIR / "all_filtered_signals.csv"
)

t = cleaning_data[
    "time_seconds"
].to_numpy(dtype=float)

raw = cleaning_data[
    "raw"
].to_numpy(dtype=float)

x_clean = cleaning_data[
    "cleaned"
].to_numpy(dtype=float)

x_filtered = filter_data[
    selected_filter
].to_numpy(dtype=float)

t_filter = filter_data[
    "time_seconds"
].to_numpy(dtype=float)

x_filter_reference = filter_data[
    "cleaned"
].to_numpy(dtype=float)

sensor = cleaning_audit["sensor"]
dataset = cleaning_audit["dataset"]

# ==================================================
# 4. SCIENTIFIC CAPABILITY GUARD
# ==================================================

# This learning script is specific to Beef.

if dataset != "beef":
    raise ValueError(
        "Script ini hanya untuk dataset Beef."
    )

if cleaning_audit["audit"]["excluded"]:
    raise ValueError(
        "Signal cleaning belum valid."
    )

for key in ("dataset", "recording", "sensor"):

    if cleaning_audit[key] != filter_audit[key]:

        raise ValueError(
            f"Provenance tidak cocok: {key}"
        )

N = len(x_clean)

if N < 8:
    raise ValueError(
        "Jumlah sampel tidak mencukupi."
    )

if not (
    len(t)
    == len(raw)
    == len(x_filtered)
    == len(t_filter)
    == len(x_filter_reference)
    == N
):
    raise ValueError(
        "Dimensi sinyal tidak sesuai."
    )

if not np.allclose(t, t_filter):
    raise ValueError(
        "Sumbu waktu Step 02 dan Step 06 berbeda."
    )

if not np.allclose(
    x_clean,
    x_filter_reference
):
    raise ValueError(
        "Cleaned signal tidak konsisten."
    )

for values in (
    t,
    x_clean,
    x_filtered
):

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Sinyal atau sumbu tidak finite."
        )

dt = np.diff(t)

if np.any(dt <= 0):
    raise ValueError(
        "Timestamp tidak monoton."
    )

Ts = float(np.median(dt))

if not np.allclose(
    dt,
    Ts,
    rtol=1e-6,
    atol=1e-9
):
    raise ValueError(
        "FFT dan STFT membutuhkan "
        "sampling waktu regular."
    )

fs = 1.0 / Ts
nyquist = fs / 2

if not np.isclose(Ts, 60):
    raise ValueError(
        "Sampling period Beef bukan 60 detik."
    )

if not np.isclose(
    fs,
    filter_audit["sampling_frequency_hz"]
):
    raise ValueError(
        "Sampling frequency tidak konsisten."
    )

if ZERO_PADDING_FACTOR < 1:
    raise ValueError(
        "Zero-padding factor tidak valid."
    )

# ==================================================
# 5. SAMPLING AND FFT INFORMATION
# ==================================================

NFFT = N * ZERO_PADDING_FACTOR

df_data = fs / N
df_grid = fs / NFFT

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 07 - FREQUENCY ANALYSIS")
print("=" * 65)

print("Dataset:", dataset)
print("Sensor:", sensor)
print("Selected filter:", selected_filter)
print("Samples:", N)
print("Sampling period:", Ts)
print("Sampling frequency:", fs)
print("Nyquist:", nyquist)
print("FFT length:", NFFT)
print("Data resolution:", df_data)
print("FFT grid spacing:", df_grid)

print("\nFILTER SOURCE")
print(FILTER_DIR)

# ==================================================
# 6. PREPARE SPECTRAL INPUT
# ==================================================

# Mean removal is independent of cleaning
# and does not overwrite the original signal.

if REMOVE_MEAN:

    xc = x_clean - np.mean(x_clean)

    xf = (
        x_filtered - np.mean(x_filtered)
    )

else:

    xc = x_clean.copy()
    xf = x_filtered.copy()

print("\nSPECTRAL PREPROCESSING")
print("Remove mean:", REMOVE_MEAN)

print(
    "Cleaned mean before removal:",
    np.mean(x_clean)
)

print(
    "Filtered mean before removal:",
    np.mean(x_filtered)
)

# ==================================================
# 7. MANUAL DFT
# ==================================================

def manual_dft(x):

    length = len(x)

    output = np.zeros(
        length,
        dtype=complex
    )

    for k in range(length):

        value = 0j

        for n in range(length):

            value += (
                x[n]
                * np.exp(
                    -2j * np.pi
                    * k * n / length
                )
            )

        output[k] = value

    return output


N_MANUAL = min(
    MANUAL_DFT_SAMPLES,
    N
)

manual_input = xc[:N_MANUAL]

start = perf_counter()

X_manual = manual_dft(
    manual_input
)

dft_ms = (
    perf_counter() - start
) * 1000

start = perf_counter()

X_numpy = np.fft.fft(
    manual_input
)

fft_ms = (
    perf_counter() - start
) * 1000

dft_error = float(
    np.max(
        np.abs(X_manual - X_numpy)
    )
)

print("\nDFT VERIFICATION")
print("-" * 50)

print("Samples:", N_MANUAL)
print("Manual DFT time (ms):", dft_ms)
print("NumPy FFT time (ms):", fft_ms)
print("Maximum absolute error:", dft_error)

# ==================================================
# 8. WINDOW GENERATOR
# ==================================================

def make_window(name, length):

    if name == "rectangular":

        return np.ones(
            length,
            dtype=float
        )

    if name in (
        "hann",
        "hamming",
        "blackman"
    ):

        return signal.get_window(
            name,
            length,
            fftbins=True
        )

    raise ValueError(
        f"Unknown window: {name}"
    )

# ==================================================
# 9. SINGLE-SIDED FFT
# ==================================================

def fft_spectrum(x, window_name, nfft):

    window = make_window(
        window_name,
        len(x)
    )

    x_windowed = x * window

    X = np.fft.rfft(
        x_windowed,
        n=nfft
    )

    f = np.fft.rfftfreq(
        nfft,
        d=Ts
    )

    # Coherent-gain amplitude normalization
    amplitude = (
        np.abs(X)
        / np.sum(window)
    )

    # Double positive frequencies except DC
    # and Nyquist (when NFFT is even).

    if nfft % 2 == 0:

        amplitude[1:-1] *= 2

    else:

        amplitude[1:] *= 2

    phase = np.angle(X)

    return {
        "frequency": f,
        "amplitude": amplitude,
        "phase": phase,
        "complex": X,
        "window": window
    }


fft_clean = fft_spectrum(
    xc,
    WINDOW_TYPE,
    NFFT
)

fft_filtered = fft_spectrum(
    xf,
    WINDOW_TYPE,
    NFFT
)

# ==================================================
# 10. WINDOW COMPARISON
# ==================================================

window_results = {}

for name in (
    "rectangular",
    "hann",
    "hamming",
    "blackman"
):

    window_results[name] = fft_spectrum(
        xc,
        name,
        NFFT
    )

# FFT without zero-padding

fft_original_grid = fft_spectrum(
    xc,
    WINDOW_TYPE,
    N
)

# ==================================================
# 11. PARSEVAL ENERGY VALIDATION
# ==================================================

def parseval_test(x, nfft):

    X = np.fft.fft(
        x,
        n=nfft
    )

    energy_time = float(
        np.sum(np.abs(x) ** 2)
    )

    energy_frequency = float(
        np.sum(np.abs(X) ** 2)
        / nfft
    )

    error = abs(
        energy_time
        - energy_frequency
    )

    return {
        "energy_time": energy_time,
        "energy_frequency":
            energy_frequency,
        "absolute_error": float(error),
        "passed": bool(
            np.isclose(
                energy_time,
                energy_frequency,
                rtol=1e-10,
                atol=1e-10
            )
        )
    }


parseval_clean = parseval_test(
    xc,
    N
)

parseval_filtered = parseval_test(
    xf,
    N
)

parseval_padded = parseval_test(
    xc,
    NFFT
)

parseval_windowed = parseval_test(
    xc * fft_clean["window"],
    NFFT
)

print("\nPARSEVAL VALIDATION")

for name, result in [

    ("Cleaned", parseval_clean),

    ("Filtered", parseval_filtered),

    ("Zero-padded", parseval_padded),

    ("Windowed", parseval_windowed)

]:

    print(
        name,
        "| Time energy:",
        result["energy_time"],
        "| Frequency energy:",
        result["energy_frequency"],
        "| PASS:",
        result["passed"]
    )

# ==================================================
# 12. WELCH POWER SPECTRAL DENSITY
# ==================================================

welch_nperseg = min(
    WELCH_NPERSEG,
    N
)

welch_noverlap = int(
    welch_nperseg
    * WELCH_OVERLAP
)

f_psd, psd_clean = signal.welch(

    xc,

    fs=fs,

    window="hann",

    nperseg=welch_nperseg,

    noverlap=welch_noverlap,

    detrend=False,

    scaling="density",

    return_onesided=True
)

_, psd_filtered = signal.welch(

    xf,

    fs=fs,

    window="hann",

    nperseg=welch_nperseg,

    noverlap=welch_noverlap,

    detrend=False,

    scaling="density",

    return_onesided=True
)

welch_df = fs / welch_nperseg

# ==================================================
# 13. SPECTRAL FEATURES
# ==================================================

def band_power(f, psd, low, high):

    # Interpolate only the spectral band boundaries.
    # This is not raw timeline interpolation.

    low = max(
        low,
        float(f[0])
    )

    high = min(
        high,
        float(f[-1])
    )

    if high <= low:

        return 0.0

    inside = (
        (f > low)
        & (f < high)
    )

    frequencies = np.concatenate([
        [low],
        f[inside],
        [high]
    ])

    densities = np.interp(
        frequencies,
        f,
        psd
    )

    return float(
        trapezoid(
            densities,
            frequencies
        )
    )


def spectral_features(
    name,
    fft_result,
    f,
    psd
):

    amplitude = fft_result[
        "amplitude"
    ]

    frequency = fft_result[
        "frequency"
    ]

    # Exclude DC from dominant frequency.

    if np.max(amplitude[1:]) > 1e-12:

        peak_index = (
            np.argmax(amplitude[1:]) + 1
        )

        dominant = float(
            frequency[peak_index]
        )

        dominant_amplitude = float(
            amplitude[peak_index]
        )

    else:

        dominant = None
        dominant_amplitude = None

    total_power = float(
        trapezoid(psd, f)
    )

    if total_power > 1e-15:

        centroid = float(
            trapezoid(f * psd, f)
            / total_power
        )

    else:

        centroid = None

    features = {
        "signal": name,
        "dominant_frequency_hz":
            dominant,
        "dominant_amplitude":
            dominant_amplitude,
        "spectral_centroid_hz":
            centroid,
        "total_psd_power":
            total_power
    }

    for band, limits in BANDS.items():

        low, high = limits

        if high is None:
            high = nyquist

        power = band_power(
            f,
            psd,
            low,
            high
        )

        features[
            f"{band}_band_power"
        ] = power

        features[
            f"{band}_band_percentage"
        ] = (

            100 * power / total_power

            if total_power > 1e-15

            else None
        )

    return features


features_clean = spectral_features(
    "cleaned",
    fft_clean,
    f_psd,
    psd_clean
)

features_filtered = spectral_features(
    "filtered",
    fft_filtered,
    f_psd,
    psd_filtered
)

features_df = pd.DataFrame([
    features_clean,
    features_filtered
])

print("\nSPECTRAL FEATURES")
print("-" * 65)

print(
    features_df.T.to_string()
)

# ==================================================
# 14. SHORT-TIME FOURIER TRANSFORM
# ==================================================

stft_nperseg = min(
    STFT_NPERSEG,
    N
)

stft_noverlap = int(
    stft_nperseg
    * STFT_OVERLAP
)

stft_hop = (
    stft_nperseg
    - stft_noverlap
)

f_stft, t_stft, Z_clean = signal.stft(

    xc,

    fs=fs,

    window="hann",

    nperseg=stft_nperseg,

    noverlap=stft_noverlap,

    detrend=False,

    boundary=None,

    padded=False,

    scaling="spectrum"
)

_, t_filtered_stft, Z_filtered = signal.stft(

    xf,

    fs=fs,

    window="hann",

    nperseg=stft_nperseg,

    noverlap=stft_noverlap,

    detrend=False,

    boundary=None,

    padded=False,

    scaling="spectrum"
)

# Restore absolute recording origin.

t_stft = t_stft + t[0]

t_filtered_stft = (
    t_filtered_stft + t[0]
)

# Shared reference for comparison.

stft_reference = max(
    float(np.max(np.abs(Z_clean))),
    1e-15
)

stft_clean_db = 20 * np.log10(

    np.maximum(
        np.abs(Z_clean)
        / stft_reference,
        1e-12
    )
)

stft_filtered_db = 20 * np.log10(

    np.maximum(
        np.abs(Z_filtered)
        / stft_reference,
        1e-12
    )
)

print("\nSTFT INFORMATION")
print("Window samples:", stft_nperseg)
print("Overlap samples:", stft_noverlap)
print("Hop samples:", stft_hop)
print("Time spacing (s):", stft_hop * Ts)
print("Frequency spacing (Hz):",
      fs / stft_nperseg)

# ==================================================
# 15. MATHEMATICAL VALIDATION
# ==================================================

# Verify manual DFT using known sequence.

reference_signal = np.array([
    1.0,
    2.0,
    3.0,
    4.0
])

reference_dft = np.array([
    10,
    -2 + 2j,
    -2,
    -2 - 2j
])

# Inverse FFT reconstruction

reconstructed = np.fft.ifft(
    np.fft.fft(xc)
)

# Synthetic sinusoid amplitude check.

n_test = 256
test_index = np.arange(n_test)

test_frequency_bin = 8
test_amplitude = 3.0

test_signal = (
    test_amplitude
    * np.sin(
        2 * np.pi
        * test_frequency_bin
        * test_index
        / n_test
    )
)

test_fft = fft_spectrum(
    test_signal,
    "rectangular",
    n_test
)

# Welch power check on synthetic sinusoid.

_, test_psd = signal.welch(

    test_signal,

    fs=fs,

    window="boxcar",

    nperseg=n_test,

    noverlap=0,

    detrend=False,

    scaling="density"
)

# For a one-sided periodogram, summing
# density bins times df estimates power.

test_power = float(
    np.sum(test_psd)
    * fs / n_test
)

expected_power = (
    test_amplitude ** 2 / 2
)

checks = {

    "manual_known_sequence":
        bool(np.allclose(
            manual_dft(reference_signal),
            reference_dft,
            atol=1e-10
        )),

    "manual_dft_vs_numpy":
        bool(np.allclose(
            X_manual,
            X_numpy,
            rtol=1e-9,
            atol=1e-9
        )),

    "inverse_fft_reconstruction":
        bool(np.allclose(
            reconstructed,
            xc
        )),

    "parseval_cleaned":
        parseval_clean["passed"],

    "parseval_filtered":
        parseval_filtered["passed"],

    "parseval_zero_padding":
        parseval_padded["passed"],

    "parseval_windowed":
        parseval_windowed["passed"],

    "nyquist_valid":
        bool(np.isclose(
            nyquist,
            fs / 2
        )),

    "fft_grid_spacing":
        bool(np.allclose(
            np.diff(
                fft_clean["frequency"]
            ),
            df_grid
        )),

    "zero_padding_grid_relation":
        bool(np.isclose(
            df_grid
            * ZERO_PADDING_FACTOR,
            df_data
        )),

    "one_sided_amplitude":
        bool(np.isclose(
            test_fft["amplitude"][
                test_frequency_bin
            ],
            test_amplitude,
            atol=1e-10
        )),

    "welch_power_synthetic":
        bool(np.isclose(
            test_power,
            expected_power,
            atol=1e-10
        )),

    "psd_nonnegative":
        bool(
            np.all(psd_clean >= 0)
            and np.all(psd_filtered >= 0)
        ),

    "stft_axes_consistent":
        bool(
            Z_clean.shape
            == Z_filtered.shape
            and np.allclose(
                t_stft,
                t_filtered_stft
            )
            and Z_clean.shape
            == (
                len(f_stft),
                len(t_stft)
            )
        ),

    "stft_finite":
        bool(
            np.all(np.isfinite(Z_clean))
            and np.all(
                np.isfinite(Z_filtered)
            )
        ),

    "mean_removal_valid":
        bool(
            not REMOVE_MEAN
            or (
                np.isclose(np.mean(xc), 0)
                and np.isclose(np.mean(xf), 0)
            )
        )
}

print("\nMATHEMATICAL VALIDATION")
print("-" * 65)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==================================================
# 16. CREATE UNIQUE EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (
    EXPORT_ROOT
    / f"07_frequency_analysis_{run_id}"
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

# ==================================================
# 17. FIGURE 1 - FFT ANALYSIS
# ==================================================

fig1, axes = plt.subplots(
    3,
    2,
    figsize=(15, 11)
)

axes = axes.ravel()

# Plot 1: original waveforms

axes[0].plot(
    t,
    x_clean,
    color="#199DE2",
    alpha=0.7,
    label="Cleaned"
)

axes[0].plot(
    t,
    x_filtered,
    color="#008A7D",
    label="Filtered"
)

axes[0].set_title(
    "1. Time Domain Comparison"
)

axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Sensor response")
axes[0].legend(fontsize=8)

# Plot 2: spectral input

axes[1].plot(
    t,
    xc,
    color="#199DE2",
    label="Cleaned"
)

axes[1].plot(
    t,
    xf,
    color="#008A7D",
    label="Filtered"
)

axes[1].set_title(
    "2. Spectral Input"
)

axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Response")
axes[1].legend(fontsize=8)

# Plot 3: FFT amplitude

axes[2].plot(
    fft_clean["frequency"],
    fft_clean["amplitude"],
    color="#0964EB",
    label="Cleaned"
)

axes[2].plot(
    fft_filtered["frequency"],
    fft_filtered["amplitude"],
    color="#008A7D",
    label="Filtered"
)

axes[2].set_title(
    f"3. FFT Amplitude - {WINDOW_TYPE}"
)

axes[2].set_xlabel("Frequency (Hz)")
axes[2].set_ylabel("Amplitude")
axes[2].legend(fontsize=8)

# Plot 4: FFT amplitude in dB
# Reference = 1 sensor-response unit

axes[3].plot(

    fft_clean["frequency"],

    20 * np.log10(
        np.maximum(
            fft_clean["amplitude"],
            1e-12
        )
    ),

    color="#0964EB",

    label="Cleaned"
)

axes[3].plot(

    fft_filtered["frequency"],

    20 * np.log10(
        np.maximum(
            fft_filtered["amplitude"],
            1e-12
        )
    ),

    color="#008A7D",

    label="Filtered"
)

axes[3].set_title(
    "4. FFT Amplitude in dB"
)

axes[3].set_xlabel("Frequency (Hz)")
axes[3].set_ylabel("dB re 1 response unit")
axes[3].legend(fontsize=8)

# Plot 5: DFT versus FFT

axes[4].plot(
    np.abs(X_manual),
    marker="o",
    markersize=2,
    label="Manual DFT"
)

axes[4].plot(
    np.abs(X_numpy),
    linestyle="--",
    label="NumPy FFT"
)

axes[4].set_title(
    "5. Manual DFT vs NumPy FFT"
)

axes[4].set_xlabel("Frequency bin")
axes[4].set_ylabel("Magnitude")
axes[4].legend(fontsize=8)

# Plot 6: zero-padding comparison

axes[5].plot(

    fft_clean["frequency"],

    fft_clean["amplitude"],

    color="#0964EB",

    label="Zero-padded FFT"
)

axes[5].plot(

    fft_original_grid["frequency"],

    fft_original_grid["amplitude"],

    linestyle="none",

    marker="o",

    markersize=3,

    color="#E48B35",

    label="Original FFT grid"
)

axes[5].set_xlim(
    0,
    min(nyquist, 20 * df_data)
)

axes[5].set_title(
    "6. Zero-padding Grid Comparison"
)

axes[5].set_xlabel("Frequency (Hz)")
axes[5].set_ylabel("Amplitude")
axes[5].legend(fontsize=8)

for ax in axes:

    ax.grid(
        True,
        alpha=0.25
    )

fig1.suptitle(
    f"FFT ANALYSIS - {sensor}\n"
    f"Filter: {selected_filter}",
    fontsize=16,
    fontweight="bold"
)

fig1.tight_layout(
    rect=[0, 0, 1, 0.94]
)

# ==================================================
# 18. FIGURE 2 - WINDOW COMPARISON
# ==================================================

fig2, axes = plt.subplots(
    4,
    2,
    figsize=(14, 12)
)

for i, (name, result) in enumerate(
    window_results.items()
):

    axes[i, 0].plot(
        result["window"],
        color="#0964EB"
    )

    axes[i, 0].set_title(
        f"{name.title()} Window"
    )

    axes[i, 0].set_xlabel("Sample index")
    axes[i, 0].set_ylabel("Weight")

    axes[i, 1].plot(

        result["frequency"],

        20 * np.log10(
            np.maximum(
                result["amplitude"],
                1e-12
            )
        ),

        color="#7951BE"
    )

    axes[i, 1].set_title(
        f"{name.title()} Spectrum"
    )

    axes[i, 1].set_xlabel(
        "Frequency (Hz)"
    )

    axes[i, 1].set_ylabel(
        "dB re 1 response unit"
    )

for ax in axes.ravel():

    ax.grid(
        True,
        alpha=0.25
    )

fig2.suptitle(
    "WINDOW AND SPECTRUM COMPARISON",
    fontsize=16,
    fontweight="bold"
)

fig2.tight_layout(
    rect=[0, 0, 1, 0.96]
)

# ==================================================
# 19. FIGURE 3 - WELCH PSD
# ==================================================

fig3, axes = plt.subplots(
    2,
    2,
    figsize=(14, 9)
)

axes = axes.ravel()

# PSD density

axes[0].semilogy(

    f_psd,

    np.maximum(
        psd_clean,
        1e-30
    ),

    color="#0964EB",

    label="Cleaned"
)

axes[0].semilogy(

    f_psd,

    np.maximum(
        psd_filtered,
        1e-30
    ),

    color="#008A7D",

    label="Filtered"
)

axes[0].set_title(
    "1. Welch PSD"
)

axes[0].set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("Response squared / Hz")
axes[0].legend(fontsize=8)

# PSD ratio in dB

ratio_db = 10 * np.log10(

    np.maximum(
        psd_filtered,
        1e-30
    )

    / np.maximum(
        psd_clean,
        1e-30
    )
)

axes[1].plot(
    f_psd,
    ratio_db,
    color="#E48B35"
)

axes[1].axhline(
    0,
    color="gray",
    linestyle="--"
)

axes[1].set_title(
    "2. Filtered / Cleaned PSD Ratio"
)

axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Power ratio (dB)")

# Band power

band_names = list(BANDS.keys())

positions = np.arange(
    len(band_names)
)

axes[2].bar(

    positions - 0.18,

    [
        features_clean[
            f"{b}_band_power"
        ]

        for b in band_names
    ],

    width=0.36,

    color="#0964EB",

    label="Cleaned"
)

axes[2].bar(

    positions + 0.18,

    [
        features_filtered[
            f"{b}_band_power"
        ]

        for b in band_names
    ],

    width=0.36,

    color="#008A7D",

    label="Filtered"
)

axes[2].set_xticks(
    positions,
    band_names
)

axes[2].set_title(
    "3. Spectral Band Power"
)

axes[2].set_ylabel("Response squared")
axes[2].legend(fontsize=8)

# Spectral centroid

centroids = [

    features_clean[
        "spectral_centroid_hz"
    ],

    features_filtered[
        "spectral_centroid_hz"
    ]
]

if all(v is not None for v in centroids):

    axes[3].bar(

        ["Cleaned", "Filtered"],

        centroids,

        color=[
            "#0964EB",
            "#008A7D"
        ]
    )

else:

    axes[3].text(
        0.5,
        0.5,
        "Centroid undefined",
        ha="center",
        va="center",
        transform=axes[3].transAxes
    )

axes[3].set_title(
    "4. Spectral Centroid"
)

axes[3].set_ylabel("Frequency (Hz)")

for ax in axes:

    ax.grid(
        True,
        alpha=0.25
    )

fig3.suptitle(
    "WELCH PSD AND SPECTRAL FEATURES",
    fontsize=16,
    fontweight="bold"
)

fig3.tight_layout(
    rect=[0, 0, 1, 0.95]
)

# ==================================================
# 20. FIGURE 4 - STFT SPECTROGRAM
# ==================================================

fig4, axes = plt.subplots(
    2,
    1,
    figsize=(13, 9),
    sharex=True,
    constrained_layout=True
)

vmin = -80

vmax = max(
    0.0,
    float(np.max(stft_filtered_db))
)

for ax, matrix, title in [

    (
        axes[0],
        stft_clean_db,
        "Cleaned Signal Spectrogram"
    ),

    (
        axes[1],
        stft_filtered_db,
        "Filtered Signal Spectrogram"
    )

]:

    mesh = ax.pcolormesh(

        t_stft,

        f_stft,

        matrix,

        shading="nearest",

        cmap="viridis",

        vmin=vmin,

        vmax=vmax
    )

    ax.set_title(title)

    ax.set_ylabel(
        "Frequency (Hz)"
    )

    ax.set_ylim(
        0,
        nyquist
    )

axes[1].set_xlabel(
    "Time (seconds)"
)

fig4.colorbar(

    mesh,

    ax=axes,

    label=(
        "Magnitude (dB re "
        "cleaned STFT maximum)"
    )
)

fig4.suptitle(
    "SHORT-TIME FOURIER TRANSFORM",
    fontsize=16,
    fontweight="bold"
)

# ==================================================
# 21. EXPORT FIGURES
# ==================================================

figures = {

    "fft_analysis": fig1,

    "window_comparison": fig2,

    "welch_psd": fig3,

    "stft_spectrogram": fig4
}

for name, fig in figures.items():

    fig.savefig(

        EXPORT_DIR / f"{name}.png",

        dpi=300,

        facecolor="white"
    )

    fig.savefig(

        EXPORT_DIR / f"{name}.svg",

        facecolor="white"
    )

# ==================================================
# 22. EXPORT FFT CSV
# ==================================================

fft_df = pd.DataFrame({

    "frequency_hz":
        fft_clean["frequency"],

    "cleaned_amplitude":
        fft_clean["amplitude"],

    "filtered_amplitude":
        fft_filtered["amplitude"],

    "cleaned_phase_rad":
        fft_clean["phase"],

    "filtered_phase_rad":
        fft_filtered["phase"],

    "cleaned_real":
        fft_clean["complex"].real,

    "cleaned_imag":
        fft_clean["complex"].imag,

    "filtered_real":
        fft_filtered["complex"].real,

    "filtered_imag":
        fft_filtered["complex"].imag
})

fft_df.to_csv(

    EXPORT_DIR / "fft_spectrum.csv",

    index=False
)

# ==================================================
# 23. EXPORT DFT VALIDATION
# ==================================================

pd.DataFrame({

    "bin": np.arange(N_MANUAL),

    "manual_real": X_manual.real,

    "manual_imag": X_manual.imag,

    "numpy_real": X_numpy.real,

    "numpy_imag": X_numpy.imag,

    "absolute_error":
        np.abs(X_manual - X_numpy)

}).to_csv(

    EXPORT_DIR / "manual_dft.csv",

    index=False
)

# ==================================================
# 24. EXPORT WINDOW COMPARISON
# ==================================================

window_df = pd.DataFrame({

    "frequency_hz":
        fft_clean["frequency"]

})

for name, result in window_results.items():

    window_df[name] = result[
        "amplitude"
    ]

window_df.to_csv(

    EXPORT_DIR / "window_spectra.csv",

    index=False
)

# ==================================================
# 25. EXPORT PSD AND FEATURES
# ==================================================

pd.DataFrame({

    "frequency_hz": f_psd,

    "cleaned_psd": psd_clean,

    "filtered_psd": psd_filtered,

    "power_ratio_db": ratio_db

}).to_csv(

    EXPORT_DIR / "welch_psd.csv",

    index=False
)

features_df.to_csv(

    EXPORT_DIR / "spectral_features.csv",

    index=False
)

# ==================================================
# 26. EXPORT STFT CSV AND NUMPY ARRAYS
# ==================================================

for name, matrix in [

    ("cleaned", stft_clean_db),

    ("filtered", stft_filtered_db)

]:

    matrix_df = pd.DataFrame(

        matrix,

        index=f_stft,

        columns=t_stft
    )

    matrix_df.index.name = (
        "frequency_hz / time_seconds"
    )

    matrix_df.to_csv(

        EXPORT_DIR
        / f"stft_{name}_db.csv"
    )

np.savez_compressed(

    EXPORT_DIR / "stft_complex_data.npz",

    frequency_hz=f_stft,

    time_seconds=t_stft,

    cleaned_complex=Z_clean,

    filtered_complex=Z_filtered,

    reference=stft_reference
)

# ==================================================
# 27. EXPORT AUDIT JSON
# ==================================================

report = {

    "dataset": dataset,

    "sensor": sensor,

    "recording":
        cleaning_audit["recording"],

    "filter_source":
        FILTER_DIR.name,

    "selected_filter":
        selected_filter,

    "sampling_period_seconds": Ts,

    "sampling_frequency_hz": fs,

    "nyquist_hz": nyquist,

    "data_samples": N,

    "nfft": NFFT,

    "physical_resolution_nominal_hz":
        df_data,

    "fft_grid_spacing_hz":
        df_grid,

    "zero_padding_factor":
        ZERO_PADDING_FACTOR,

    "remove_mean": REMOVE_MEAN,

    "window_type": WINDOW_TYPE,

    "manual_dft": {

        "samples": N_MANUAL,

        "execution_ms": dft_ms,

        "numpy_execution_ms": fft_ms,

        "maximum_error": dft_error
    },

    "parseval": {

        "cleaned": parseval_clean,

        "filtered": parseval_filtered,

        "zero_padded": parseval_padded,

        "windowed": parseval_windowed
    },

    "welch": {

        "nperseg": welch_nperseg,

        "noverlap": welch_noverlap,

        "frequency_spacing_hz": welch_df
    },

    "stft": {

        "nperseg": stft_nperseg,

        "noverlap": stft_noverlap,

        "hop_samples": stft_hop,

        "time_spacing_seconds":
            stft_hop * Ts,

        "reference_magnitude":
            stft_reference,

        "frequency_spacing_hz":
            fs / stft_nperseg
    },

    "frequency_bands_hz": {

        name: [
            limits[0],
            nyquist
            if limits[1] is None
            else limits[1]
        ]

        for name, limits in BANDS.items()
    },

    "spectral_features": [
        features_clean,
        features_filtered
    ],

    "validation": checks,

    "scientific_notes": [

        "This learning script is specific to Beef.",

        "Zero-padding does not improve physical resolution.",

        "Mean removal is optional spectral preprocessing.",

        "The frequency bands are exploratory.",

        "Dominant frequency excludes the DC component.",

        "PSD ratio is not an independently measured transfer function.",

        "STFT plots share one magnitude reference.",

        "Spectral peaks do not establish chemical identity."
    ]
}

with open(

    EXPORT_DIR / "frequency_audit.json",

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
# 28. FINAL STATUS
# ==================================================

print("\n" + "=" * 65)

print("FREQUENCY ANALYSIS COMPLETED")

print("=" * 65)

print("Dataset:", dataset)

print("Sensor:", sensor)

print("Selected filter:", selected_filter)

print("Data samples:", N)

print("FFT length:", NFFT)

print("Data resolution (Hz):", df_data)

print("FFT grid spacing (Hz):", df_grid)

print(
    "Validation:",
    sum(checks.values()),
    "/",
    len(checks)
)

print(
    "Export directory:",
    EXPORT_DIR
)

if all(checks.values()):

    print("SEMUA VALIDASI MATEMATIS PASS")

else:

    print("WARNING: ADA VALIDASI GAGAL")

plt.show()
