
from pathlib import Path
from datetime import datetime
from scipy import signal, stats
from scipy.integrate import trapezoid
from backend.data import Registry
from backend.dsp import clean

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import re

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Datasets"
EXPORT_ROOT = ROOT / "exports" / "learning"

DATASET = "beef"

MAX_GAP = 3
SPIKE_SIGMA = 8

# none or moving_average
FILTER_MODE = "none"
FILTER_WINDOW = 11

WELCH_NPERSEG = 256
WELCH_OVERLAP = 0.5

FFT_WINDOW = "hann"

BANDS = {
    "low": (0.0, 0.0005),
    "middle": (0.0005, 0.002),
    "high": (0.002, None)
}

EPS = 1e-12

FEATURE_NAMES = [
    "mean",
    "median",
    "std",
    "variance",
    "minimum",
    "maximum",
    "peak_to_peak",
    "rms",
    "energy",
    "auc",
    "delta",
    "slope",
    "max_abs_derivative",
    "skewness",
    "kurtosis",
    "iqr",
    "roughness",
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "total_spectral_power",
    "low_band_power",
    "middle_band_power",
    "high_band_power",
    "spectral_entropy",
    "dft_1",
    "dft_2",
    "dft_3",
    "dft_4",
    "dft_5"
]

# ==================================================
# 2. PARAMETER VALIDATION
# ==================================================

if FILTER_MODE not in (
    "none",
    "moving_average"
):
    raise ValueError("Filter mode tidak valid.")

if (
    FILTER_WINDOW < 3
    or FILTER_WINDOW % 2 == 0
):
    raise ValueError(
        "Filter window harus ganjil dan >= 3."
    )

if WELCH_NPERSEG < 8:
    raise ValueError(
        "Welch nperseg minimal 8."
    )

if not 0 <= WELCH_OVERLAP < 1:
    raise ValueError(
        "Welch overlap tidak valid."
    )

# ==================================================
# 3. CREATE UNIQUE EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (
    EXPORT_ROOT
    / f"08_feature_extraction_{run_id}"
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

# ==================================================
# 4. INITIALIZE DATASET REGISTRY
# ==================================================

registry = Registry(DATA_ROOT)

recordings = registry.entries(DATASET)

if not recordings:
    raise ValueError(
        "Dataset Beef tidak memiliki rekaman."
    )

print("=" * 70)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 08 - FEATURE EXTRACTION")
print("=" * 70)

print("Dataset:", DATASET)
print("Recordings:", len(recordings))
print("Features per channel:", len(FEATURE_NAMES))
print("Filter mode:", FILTER_MODE)

# ==================================================
# 5. VALIDATE TIME AXIS
# ==================================================

def validate_axis(t, x):

    if len(t) != len(x):
        raise ValueError(
            "Panjang sumbu dan sinyal berbeda."
        )

    if len(x) < 12:
        raise ValueError(
            "Jumlah sampel tidak mencukupi."
        )

    if not np.all(np.isfinite(t)):
        raise ValueError(
            "Sumbu waktu tidak finite."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Sinyal belum finite."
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
            "Sampling tidak regular."
        )

    if not np.isclose(Ts, 60.0):
        raise ValueError(
            "Sampling interval Beef bukan 60 s."
        )

    return Ts, 1.0 / Ts

# ==================================================
# 6. OPTIONAL DIGITAL FILTER
# ==================================================

def apply_filter(x):

    if FILTER_MODE == "none":

        return x.copy()

    if FILTER_WINDOW > len(x):

        raise ValueError(
            "Filter window melebihi panjang sinyal."
        )

    h = (
        np.ones(FILTER_WINDOW)
        / FILTER_WINDOW
    )

    half = FILTER_WINDOW // 2

    padded = np.pad(
        x,
        half,
        mode="reflect"
    )

    return signal.convolve(
        padded,
        h,
        mode="valid",
        method="direct"
    )

# ==================================================
# 7. TIME-DOMAIN FEATURE EXTRACTION
# ==================================================

def time_features(x, t):

    dt = np.diff(t)

    dx = np.diff(x)

    slope, _ = np.polyfit(
        t - t[0],
        x,
        1
    )

    std = float(np.std(x))

    # Undefined distribution statistics
    # remain missing for constant signals.

    if std > EPS:

        skew = float(
            stats.skew(x, bias=True)
        )

        kurt = float(
            stats.kurtosis(
                x,
                fisher=True,
                bias=True
            )
        )

    else:

        skew = np.nan
        kurt = np.nan

    features = {

        "mean": float(np.mean(x)),

        "median": float(np.median(x)),

        "std": std,

        "variance": float(np.var(x)),

        "minimum": float(np.min(x)),

        "maximum": float(np.max(x)),

        "peak_to_peak": float(np.ptp(x)),

        "rms": float(
            np.sqrt(np.mean(x ** 2))
        ),

        "energy": float(
            np.sum(x ** 2)
        ),

        "auc": float(
            trapezoid(x, t)
        ),

        "delta": float(
            x[-1] - x[0]
        ),

        "slope": float(slope),

        "max_abs_derivative": float(
            np.max(np.abs(dx / dt))
        ),

        "skewness": skew,

        "kurtosis": kurt,

        "iqr": float(stats.iqr(x)),

        "roughness": float(
            np.mean(dx ** 2)
        )
    }

    return features

# ==================================================
# 8. SPECTRAL BAND POWER
# ==================================================

def band_power(f, psd, low, high):

    low = max(
        float(low),
        float(f[0])
    )

    high = min(
        float(high),
        float(f[-1])
    )

    if high <= low:

        return 0.0

    inside = (
        (f > low)
        & (f < high)
    )

    f_band = np.concatenate([
        [low],
        f[inside],
        [high]
    ])

    p_band = np.interp(
        f_band,
        f,
        psd
    )

    return float(
        trapezoid(
            p_band,
            f_band
        )
    )

# ==================================================
# 9. FREQUENCY-DOMAIN FEATURE EXTRACTION
# ==================================================

def frequency_features(x, fs):

    N = len(x)

    nyquist = fs / 2

    # Remove the mean independently
    # without changing time-domain features.

    xc = x - np.mean(x)

    window = signal.get_window(
        FFT_WINDOW,
        N,
        fftbins=True
    )

    X = np.fft.rfft(
        xc * window
    )

    f_fft = np.fft.rfftfreq(
        N,
        d=1 / fs
    )

    amplitude = (
        np.abs(X)
        / np.sum(window)
    )

    if N % 2 == 0:

        amplitude[1:-1] *= 2

    else:

        amplitude[1:] *= 2

    # Dominant frequency excluding DC.

    if np.max(amplitude[1:]) > EPS:

        peak_index = (
            np.argmax(amplitude[1:]) + 1
        )

        dominant = float(
            f_fft[peak_index]
        )

    else:

        dominant = np.nan

    # Welch PSD.

    nperseg = min(
        WELCH_NPERSEG,
        N
    )

    noverlap = int(
        nperseg * WELCH_OVERLAP
    )

    f, psd = signal.welch(

        xc,

        fs=fs,

        window="hann",

        nperseg=nperseg,

        noverlap=noverlap,

        detrend=False,

        scaling="density"
    )

    total_power = float(
        trapezoid(psd, f)
    )

    if total_power > EPS:

        centroid = float(
            trapezoid(
                f * psd,
                f
            ) / total_power
        )

    else:

        centroid = np.nan

    # Normalized spectral entropy.

    psd_sum = np.sum(psd)

    if psd_sum > EPS:

        probabilities = psd / psd_sum

        valid = probabilities > 0

        entropy = -np.sum(

            probabilities[valid]

            * np.log(probabilities[valid])

        ) / np.log(len(probabilities))

        entropy = float(
            np.clip(entropy, 0, 1)
        )

    else:

        entropy = np.nan

    features = {

        "dominant_frequency_hz":
            dominant,

        "spectral_centroid_hz":
            centroid,

        "total_spectral_power":
            total_power,

        "spectral_entropy":
            entropy
    }

    # Exploratory band powers.

    for name, limits in BANDS.items():

        low, high = limits

        if high is None:

            high = nyquist

        features[
            f"{name}_band_power"
        ] = band_power(

            f,

            psd,

            low,

            high
        )

    # First five non-DC Fourier amplitudes.
    # Each represents k * fs / N.

    for k in range(1, 6):

        features[f"dft_{k}"] = (

            float(amplitude[k])

            if k < len(amplitude)

            else np.nan
        )

    return features

# ==================================================
# 10. COMBINED FEATURE EXTRACTION
# ==================================================

def extract_features(x, t):

    Ts, fs = validate_axis(
        t,
        x
    )

    result = time_features(
        x,
        t
    )

    result.update(
        frequency_features(
            x,
            fs
        )
    )

    if set(result) != set(FEATURE_NAMES):

        raise ValueError(
            "Feature schema tidak konsisten."
        )

    return {

        name: result[name]

        for name in FEATURE_NAMES
    }

# ==================================================
# 11. FEATURE VALIDATION FUNCTION
# ==================================================

def validate_features(features, x, fs):

    variance_valid = np.isclose(

        features["variance"],

        features["std"] ** 2
    )

    energy_valid = np.isclose(

        features["energy"],

        len(x) * features["rms"] ** 2
    )

    p2p_valid = np.isclose(

        features["peak_to_peak"],

        features["maximum"]
        - features["minimum"]
    )

    min_mean_max_valid = (

        features["minimum"]
        <= features["mean"] + EPS

        and features["mean"]
        <= features["maximum"] + EPS
    )

    entropy = features[
        "spectral_entropy"
    ]

    entropy_valid = (

        np.isnan(entropy)

        or 0 <= entropy <= 1
    )

    dominant = features[
        "dominant_frequency_hz"
    ]

    dominant_valid = (

        np.isnan(dominant)

        or 0 < dominant <= fs / 2
    )

    centroid = features[
        "spectral_centroid_hz"
    ]

    centroid_valid = (

        np.isnan(centroid)

        or 0 <= centroid <= fs / 2
    )

    band_total = (

        features["low_band_power"]

        + features["middle_band_power"]

        + features["high_band_power"]
    )

    band_power_valid = np.isclose(

        band_total,

        features["total_spectral_power"],

        rtol=1e-8,

        atol=1e-10
    )

    return {

        "variance_identity":
            bool(variance_valid),

        "energy_rms_identity":
            bool(energy_valid),

        "peak_to_peak_identity":
            bool(p2p_valid),

        "mean_within_range":
            bool(min_mean_max_valid),

        "entropy_valid_or_undefined":
            bool(entropy_valid),

        "dominant_frequency_valid":
            bool(dominant_valid),

        "spectral_centroid_valid":
            bool(centroid_valid),

        "band_power_sum":
            bool(band_power_valid)
    }

# ==================================================
# 12. PROCESS ALL RECORDINGS
# ==================================================

long_rows = []
wide_rows = []
audit_rows = []

channel_validations = []
recording_errors = []

print("\nPROCESSING RECORDINGS")
print("-" * 70)

for index, entry in enumerate(recordings):

    try:

        rec = registry.load(
            DATASET,
            entry
        )

    except Exception as exc:

        recording_errors.append({

            "entry": str(entry),

            "error": str(exc)
        })

        print(
            "RECORDING LOAD ERROR:",
            entry,
            exc
        )

        continue

    recording_id = str(rec.id)

    t = np.asarray(
        rec.axis,
        dtype=float
    )

    wide = {
        "recording_id": recording_id
    }

    print(
        f"\nRecording {index + 1}"
        f"/{len(recordings)}: "
        f"{recording_id}"
    )

    # Select gas sensor MQ channels only.

    mq_indices = [

        i

        for i, name in enumerate(
            rec.channels
        )

        if re.search(
            r"MQ[\s_-]*\d+",
            str(name),
            flags=re.IGNORECASE
        )
    ]

    if not mq_indices:

        recording_errors.append({

            "recording": recording_id,

            "error":
                "No MQ channels recognized"
        })

        print(
            "WARNING: No MQ channels found"
        )

        continue

    # Process channels independently.

    for channel_index in mq_indices:

        sensor = str(
            rec.channels[channel_index]
        )

        sensor_key = re.sub(

            r"[^A-Za-z0-9]+",

            "_",

            sensor

        ).strip("_")

        # Include index to avoid duplicate names.

        prefix = (
            f"ch{channel_index:02d}"
            f"_{sensor_key}"
        )

        raw = np.array(

            rec.raw[:, channel_index],

            dtype=float,

            copy=True
        )

        raw_reference = raw.copy()

        audit_record = {

            "recording_id":
                recording_id,

            "channel_index":
                channel_index,

            "sensor":
                sensor,

            "n_samples":
                len(raw)
        }

        # Missing values remain NaN,
        # not artificially replaced by zero.

        features = {

            name: np.nan

            for name in FEATURE_NAMES
        }

        try:

            if not rec.regular:

                raise ValueError(
                    "Recording axis not regular."
                )

            if not np.isclose(
                float(rec.fs),
                1 / 60
            ):

                raise ValueError(
                    "Sampling frequency mismatch."
                )

            cleaned, audit = clean(

                raw.copy(),

                sentinel=None,

                max_gap=MAX_GAP,

                spike_sigma=SPIKE_SIGMA
            )

            audit_record.update(audit)

            if audit["excluded"]:

                raise ValueError(
                    "Channel excluded after cleaning."
                )

            Ts, fs = validate_axis(

                t,

                cleaned
            )

            x = apply_filter(cleaned)

            features = extract_features(

                x,

                t
            )

            checks = validate_features(

                features,

                x,

                fs
            )

            checks["raw_unchanged"] = bool(

                np.array_equal(

                    raw,

                    raw_reference,

                    equal_nan=True
                )
            )

            checks["processed_length"] = bool(

                len(x) == len(raw)
            )

            channel_validations.append({

                "recording_id":
                    recording_id,

                "sensor":
                    sensor,

                "checks":
                    checks
            })

            if not all(checks.values()):

                raise ValueError(
                    "Mathematical validation failed."
                )

            audit_record["status"] = "PASS"

            audit_record[
                "sampling_frequency_hz"
            ] = fs

            audit_record[
                "dft_bin_spacing_hz"
            ] = fs / len(x)

            audit_record[
                "n_undefined_features"
            ] = int(sum(

                not np.isfinite(value)

                for value in features.values()
            ))

            print(
                f"  {sensor:18s} PASS | "
                f"{len(features)} features"
            )

        except Exception as exc:

            audit_record["status"] = "EXCLUDED"

            audit_record["error"] = str(exc)

            features = {

                name: np.nan

                for name in FEATURE_NAMES
            }

            print(
                f"  {sensor:18s} EXCLUDED | "
                f"{exc}"
            )

        # Save one row per recording and sensor.

        long_rows.append({

            "recording_id":
                recording_id,

            "channel_index":
                channel_index,

            "sensor":
                sensor,

            "status":
                audit_record["status"],

            **features
        })

        # Save features horizontally.

        for name, value in features.items():

            wide[
                f"{prefix}__{name}"
            ] = value

        audit_rows.append(audit_record)

    wide_rows.append(wide)

# ==================================================
# 13. CREATE FEATURE TABLES
# ==================================================

if not wide_rows or not long_rows:

    raise ValueError(
        "Tidak ada feature matrix yang terbentuk."
    )

long_df = pd.DataFrame(long_rows)

wide_df = pd.DataFrame(wide_rows)

if wide_df["recording_id"].duplicated().any():

    raise ValueError(
        "Recording ID tidak unik."
    )

feature_df = wide_df.drop(
    columns=["recording_id"]
)

X = feature_df.to_numpy(
    dtype=float
)

if X.shape[1] == 0:

    raise ValueError(
        "Tidak ada kolom fitur."
    )

print("\nFEATURE MATRIX")
print("-" * 70)

print("Recordings:", X.shape[0])

print("Feature columns:", X.shape[1])

print(
    "Matrix shape:",
    X.shape
)

print(
    "Finite feature values:",
    np.isfinite(X).sum()
)

print(
    "Missing feature values:",
    (~np.isfinite(X)).sum()
)

# ==================================================
# 14. FEATURE QUALITY AUDIT
# ==================================================

quality_rows = []

for column in feature_df.columns:

    values = feature_df[
        column
    ].to_numpy(dtype=float)

    valid = values[
        np.isfinite(values)
    ]

    n_missing = int(

        len(values) - len(valid)
    )

    if len(valid) > 0:

        std = float(np.std(valid))

        feature_scale = max(

            float(np.max(np.abs(valid))),

            EPS
        )

        quasi_constant = bool(

            std <= 1e-10 * feature_scale
        )

    else:

        std = np.nan

        quasi_constant = True

    quality_rows.append({

        "feature": column,

        "n_valid": len(valid),

        "n_missing": n_missing,

        "missing_pct":
            100 * n_missing / len(values),

        "std": std,

        "quasi_constant":
            quasi_constant
    })

quality_df = pd.DataFrame(
    quality_rows
)

n_quasi_constant = int(

    quality_df[
        "quasi_constant"
    ].sum()
)

n_excluded = int(

    (
        long_df["status"]
        == "EXCLUDED"
    ).sum()
)

print("\nFEATURE QUALITY AUDIT")
print("-" * 70)

print(
    "Excluded channels:",
    n_excluded
)

print(
    "Quasi-constant features:",
    n_quasi_constant
)

print(
    "Features containing missing values:",
    (
        quality_df["n_missing"] > 0
    ).sum()
)

# ==================================================
# 15. SYNTHETIC MATHEMATICAL TEST
# ==================================================

test_x = np.array([

    10.0,
    12.0,
    14.0,
    16.0,
    18.0
])

test_t = (
    np.arange(len(test_x))
    * 60
)

test_features = time_features(

    test_x,

    test_t
)

# Test a known sinusoidal frequency.

test_N = 256

test_fs = 1 / 60

test_bin = 8

test_sine = 3 * np.sin(

    2 * np.pi

    * test_bin

    * np.arange(test_N)

    / test_N
)

test_spectral = frequency_features(

    test_sine,

    test_fs
)

expected_frequency = (

    test_bin * test_fs / test_N
)

# ==================================================
# 16. FINAL MATHEMATICAL VALIDATION
# ==================================================

successful_channels = int(

    (
        long_df["status"] == "PASS"
    ).sum()
)

checks = {

    "feature_schema_29":
        bool(len(FEATURE_NAMES) == 29),

    "synthetic_mean":
        bool(np.isclose(
            test_features["mean"],
            14
        )),

    "synthetic_variance":
        bool(np.isclose(
            test_features["variance"],
            8
        )),

    "synthetic_energy":
        bool(np.isclose(
            test_features["energy"],
            1020
        )),

    "synthetic_auc":
        bool(np.isclose(
            test_features["auc"],
            3360
        )),

    "synthetic_delta":
        bool(np.isclose(
            test_features["delta"],
            8
        )),

    "synthetic_dominant_frequency":
        bool(np.isclose(

            test_spectral[
                "dominant_frequency_hz"
            ],

            expected_frequency
        )),

    "all_recordings_loaded":
        bool(

            len(wide_rows)
            == len(recordings)

            and not recording_errors
        ),

    "all_channel_checks":
        bool(

            channel_validations

            and all(

                all(item["checks"].values())

                for item in channel_validations
            )
        ),

    "unique_feature_columns":
        bool(
            feature_df.columns.is_unique
        ),

    "no_infinite_features":
        bool(
            not np.isinf(X).any()
        ),

    "nonempty_valid_features":
        bool(
            successful_channels > 0
        ),

    "excluded_channels_remain_missing":
        bool(

            long_df.loc[

                long_df["status"]
                == "EXCLUDED",

                FEATURE_NAMES

            ].isna().all().all()
        )
}

print("\nMATHEMATICAL VALIDATION")
print("-" * 70)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==================================================
# 17. FIGURE 1 - MULTICHANNEL FEATURES
# ==================================================

valid_long = long_df[

    long_df["status"] == "PASS"

].copy()

if valid_long.empty:

    raise ValueError(
        "Tidak ada kanal valid untuk visualisasi."
    )

first_recording = valid_long.iloc[0][
    "recording_id"
]

example = valid_long[

    valid_long["recording_id"]
    == first_recording
]

labels = example[
    "sensor"
].tolist()

positions = np.arange(
    len(labels)
)

fig1, axes = plt.subplots(

    3,

    2,

    figsize=(15, 11)
)

axes = axes.ravel()

selected_features = [

    ("mean", "Mean"),

    ("std", "Standard Deviation"),

    ("rms", "RMS"),

    ("peak_to_peak", "Peak-to-Peak"),

    (
        "dominant_frequency_hz",
        "Dominant Frequency (Hz)"
    ),

    (
        "spectral_entropy",
        "Spectral Entropy"
    )
]

colors = [

    "#0964EB",

    "#199DE2",

    "#008A7D",

    "#7951BE",

    "#E48B35",

    "#008A7D"
]

for ax, (key, title), color in zip(

    axes,

    selected_features,

    colors
):

    ax.bar(

        positions,

        example[key],

        color=color
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(

        labels,

        rotation=45,

        ha="right",

        fontsize=8
    )

    ax.set_title(title)

    ax.grid(

        True,

        axis="y",

        alpha=0.25
    )

fig1.suptitle(

    "MULTICHANNEL FEATURE EXTRACTION\n"

    f"Recording: {first_recording}",

    fontsize=16,

    fontweight="bold"
)

fig1.tight_layout(

    rect=[0, 0, 1, 0.94]
)

# ==================================================
# 18. FIGURE 2 - FEATURE MATRIX HEATMAP
# ==================================================

# Standardization below is for visualization
# only, not for ML training.

Z = np.full_like(

    X,

    np.nan,

    dtype=float
)

for j in range(X.shape[1]):

    column = X[:, j]

    valid = np.isfinite(column)

    if np.sum(valid) < 2:

        continue

    mean = np.mean(column[valid])

    std = np.std(column[valid])

    if quality_df.iloc[j][
        "quasi_constant"
    ]:

        continue

    Z[valid, j] = (

        column[valid] - mean

    ) / std

fig2, ax = plt.subplots(

    figsize=(16, 7)
)

cmap = plt.get_cmap(
    "viridis"
).copy()

cmap.set_bad(
    "#DCE3EA"
)

image = ax.imshow(

    np.ma.masked_invalid(Z),

    aspect="auto",

    cmap=cmap,

    interpolation="nearest"
)

ax.set_title(

    "STANDARDIZED FEATURE MATRIX\n"

    "Exploratory visualization only"
)

ax.set_xlabel("Feature column index")

ax.set_ylabel("Recording")

ax.set_yticks(

    np.arange(len(wide_df))
)

ax.set_yticklabels(

    wide_df["recording_id"],

    fontsize=8
)

fig2.colorbar(

    image,

    ax=ax,

    label="Feature Z-score"
)

fig2.tight_layout()

# ==================================================
# 19. FIGURE 3 - FEATURE QUALITY
# ==================================================

fig3, axes = plt.subplots(

    1,

    2,

    figsize=(13, 5)
)

axes[0].bar(

    ["Valid", "Excluded"],

    [successful_channels, n_excluded],

    color=[
        "#008A7D",
        "#D64545"
    ]
)

axes[0].set_title(

    "Channel Processing Status"
)

axes[0].set_ylabel(

    "Recording-channel pairs"
)

axes[1].bar(

    ["Variable", "Quasi-constant"],

    [

        len(quality_df)
        - n_quasi_constant,

        n_quasi_constant
    ],

    color=[

        "#0964EB",

        "#E48B35"
    ]
)

axes[1].set_title(

    "Feature Variability Audit"
)

axes[1].set_ylabel(

    "Number of features"
)

for ax in axes:

    ax.grid(

        True,

        axis="y",

        alpha=0.25
    )

fig3.tight_layout()

# ==================================================
# 20. FIGURE 4 - CORRELATION ANALYSIS
# ==================================================

# Compare up to 10 mean features.
# Missing values are not filled.

mean_columns = [

    column

    for column in feature_df.columns

    if column.endswith("__mean")

][:10]

fig4, ax = plt.subplots(

    figsize=(10, 8)
)

if mean_columns:

    corr_df = feature_df[

        mean_columns

    ].corr(min_periods=3)

    mesh = ax.imshow(

        np.ma.masked_invalid(

            corr_df.to_numpy()

        ),

        cmap="coolwarm",

        vmin=-1,

        vmax=1
    )

    names = [

        name.split("__")[0]

        for name in mean_columns
    ]

    ax.set_xticks(

        np.arange(len(names))
    )

    ax.set_yticks(

        np.arange(len(names))
    )

    ax.set_xticklabels(

        names,

        rotation=60,

        ha="right",

        fontsize=8
    )

    ax.set_yticklabels(

        names,

        fontsize=8
    )

    fig4.colorbar(

        mesh,

        ax=ax,

        label="Pearson correlation"
    )

else:

    ax.text(

        0.5,

        0.5,

        "No mean features available",

        ha="center",

        va="center",

        transform=ax.transAxes
    )

ax.set_title(

    "SENSOR MEAN FEATURE CORRELATION"
)

fig4.tight_layout()

# ==================================================
# 21. EXPORT FIGURES
# ==================================================

figures = {

    "multichannel_features": fig1,

    "feature_matrix_heatmap": fig2,

    "feature_quality": fig3,

    "feature_correlation": fig4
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
# 22. EXPORT FEATURE TABLES
# ==================================================

long_df.to_csv(

    EXPORT_DIR / "features_long.csv",

    index=False
)

wide_df.to_csv(

    EXPORT_DIR / "feature_matrix.csv",

    index=False
)

quality_df.to_csv(

    EXPORT_DIR / "feature_quality.csv",

    index=False
)

pd.DataFrame(

    audit_rows

).to_csv(

    EXPORT_DIR / "channel_audit.csv",

    index=False
)

if mean_columns:

    corr_df.to_csv(

        EXPORT_DIR / "mean_correlation.csv"
    )

# ==================================================
# 23. JSON SERIALIZATION HELPER
# ==================================================

def json_safe(value):

    if isinstance(value, dict):

        return {

            str(k): json_safe(v)

            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [

            json_safe(v)

            for v in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

    return value

# ==================================================
# 24. EXPORT AUDIT JSON
# ==================================================

report = {

    "dataset": DATASET,

    "input_stage": "cleaned",

    "baseline_mode": "none",

    "filter_mode": FILTER_MODE,

    "filter_window": FILTER_WINDOW,

    "max_gap": MAX_GAP,

    "spike_sigma": SPIKE_SIGMA,

    "fft_window": FFT_WINDOW,

    "welch_nperseg": WELCH_NPERSEG,

    "welch_overlap": WELCH_OVERLAP,

    "frequency_bands_hz": BANDS,

    "features_per_channel":
        len(FEATURE_NAMES),

    "feature_names":
        FEATURE_NAMES,

    "recordings_discovered":
        len(recordings),

    "recordings_processed":
        len(wide_df),

    "feature_matrix_shape":
        list(X.shape),

    "successful_channels":
        successful_channels,

    "excluded_channels":
        n_excluded,

    "missing_feature_values":
        int((~np.isfinite(X)).sum()),

    "quasi_constant_features":
        n_quasi_constant,

    "recording_errors":
        recording_errors,

    "channel_audits":
        audit_rows,

    "channel_validations":
        channel_validations,

    "validation":
        checks,

    "scientific_notes": [

        "Only Beef MQ channels are processed.",

        "No targets or labels are inferred.",

        "Missing features are preserved as missing.",

        "Feature scaling is exploratory visualization only.",

        "ML scaling must be fitted inside training folds.",

        "Frequency bands are exploratory.",

        "DFT bin frequencies depend on recording length.",

        "Kurtosis uses Fisher excess kurtosis.",

        "Signal energy is a discrete sum, not physical joules.",

        "No feature selection is fitted for ML at this stage."
    ]
}

with open(

    EXPORT_DIR / "feature_audit.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        json_safe(report),

        file,

        indent=4,

        allow_nan=False
    )

# ==================================================
# 25. FINAL STATUS
# ==================================================

print("\n" + "=" * 70)

print("FEATURE EXTRACTION COMPLETED")

print("=" * 70)

print("Dataset:", DATASET)

print(

    "Recordings:",

    len(wide_df),

    "/",

    len(recordings)
)

print(

    "Features per channel:",

    len(FEATURE_NAMES)
)

print(

    "Successful channels:",

    successful_channels
)

print(

    "Excluded channels:",

    n_excluded
)

print(

    "Feature matrix:",

    X.shape
)

print(

    "Missing values:",

    (~np.isfinite(X)).sum()
)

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

    print(

        "SEMUA VALIDASI MATEMATIS PASS"
    )

else:

    print(

        "WARNING: ADA VALIDASI GAGAL"
    )

plt.show()
