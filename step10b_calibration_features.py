
from pathlib import Path
from datetime import datetime
from collections import Counter

from backend.data import Registry
from backend.dsp import clean

from scipy import signal
from scipy.integrate import trapezoid

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hashlib
import json

# ==================================================
# 01. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "Datasets"
EXPORT_ROOT = ROOT / "exports" / "learning"

DATASET = "calibration"

SENTINEL = -5000
MAX_GAP = 3
SPIKE_SIGMA = 8

EXPECTED_FS = 1.0

BASELINE_SAMPLES = 30

WELCH_NPERSEG = 256
WELCH_OVERLAP = 0.5

EPS = 1e-12

SHOW_PLOTS = True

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
    "roughness",
    "baseline_mean",
    "baseline_std",
    "max_baseline_deviation",
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "total_psd_power",
    "spectral_entropy",
    "spectral_peak_amplitude"
]

SPECTRAL_NAMES = FEATURE_NAMES[17:]

# Optional manually verified channel mapping.
# Do not assign channel roles by index alone.

ROLE_FILE = (
    ROOT / "learning"
    / "calibration_channel_roles.csv"
)

# ==================================================
# 02. JSON SERIALIZATION
# ==================================================

def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [
            json_safe(v) for v in value
        ]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        return (
            value
            if np.isfinite(value)
            else None
        )

    if isinstance(value, Path):

        return str(value)

    return value


# ==================================================
# 03. RAW SIGNAL HASH
# ==================================================

def raw_hash(raw):

    values = np.ascontiguousarray(
        raw,
        dtype=np.float64
    )

    return hashlib.sha256(
        values.tobytes()
    ).hexdigest()


# ==================================================
# 04. FIND PREVIOUS AUDIT
# ==================================================

audit_runs = sorted(

    folder

    for folder in EXPORT_ROOT.glob(
        "10a_calibration_audit_*"
    )

    if folder.is_dir()

    and (
        folder / "calibration_audit.json"
    ).exists()

    and (
        folder / "recording_audit.csv"
    ).exists()
)

if not audit_runs:

    raise FileNotFoundError(
        "Jalankan Step 10A terlebih dahulu."
    )

AUDIT_DIR = audit_runs[-1]

with open(
    AUDIT_DIR / "calibration_audit.json",
    encoding="utf-8"
) as file:

    previous_audit = json.load(file)

if previous_audit["dataset"] != DATASET:

    raise ValueError(
        "Previous audit dataset mismatch."
    )

old_recordings = pd.read_csv(
    AUDIT_DIR / "recording_audit.csv",
    dtype={
        "recording_id": str,
        "entry": str,
        "raw_sha256": str
    }
)

# Counter also accounts for repeated entries.

expected_provenance = Counter(

    zip(
        old_recordings["recording_id"],
        old_recordings["entry"],
        old_recordings["raw_sha256"]
    )
)

failed_previous_checks = [

    name

    for name, passed

    in previous_audit["validation"].items()

    if not passed
]

# ==================================================
# 05. EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (

    EXPORT_ROOT

    / f"10b_calibration_features_{run_id}"
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

# ==================================================
# 06. CHANNEL ROLE MAPPING
# ==================================================

channel_roles = {}

if ROLE_FILE.exists():

    role_df = pd.read_csv(
        ROLE_FILE,
        dtype=str
    ).fillna("")

    required = {
        "channel_name",
        "role",
        "evidence"
    }

    if not required.issubset(
        role_df.columns
    ):

        raise ValueError(
            "Channel role CSV schema invalid."
        )

    if role_df["channel_name"].duplicated().any():

        raise ValueError(
            "Duplicate channel role names."
        )

    for _, row in role_df.iterrows():

        name = row["channel_name"]

        role = row["role"].strip().lower()

        evidence = row["evidence"].strip()

        if role not in (
            "gas",
            "environment",
            "unverified"
        ):

            raise ValueError(
                f"Unknown channel role: {role}"
            )

        if role != "unverified" and not evidence:

            raise ValueError(
                f"Missing role evidence: {name}"
            )

        channel_roles[name] = role

else:

    print(
        "WARNING: channel roles not verified."
    )

    print(
        "All channels will be kept exploratory."
    )


def get_channel_role(name):

    return channel_roles.get(
        name,
        "unverified"
    )


# ==================================================
# 07. INITIALIZE DATASET
# ==================================================

registry = Registry(DATA_ROOT)

entries = registry.entries(DATASET)

if not entries:

    raise ValueError(
        "Calibration dataset not found."
    )

print("=" * 75)

print("MULTI SIGNAL LAB DATA V1")

print("STEP 10B - CALIBRATION FEATURES")

print("=" * 75)

print("Dataset:", DATASET)

print("Discovered recordings:", len(entries))

print("Features per channel:", len(FEATURE_NAMES))

print("Sentinel:", SENTINEL)

print("Maximum gap:", MAX_GAP)

print("Previous audit issues:")

for name in failed_previous_checks:

    print(" -", name)

# ==================================================
# 08. INVALID GAP DETECTION
# ==================================================

def longest_gap(mask):

    maximum = 0
    current = 0

    for invalid in mask:

        if invalid:

            current += 1
            maximum = max(maximum, current)

        else:

            current = 0

    return maximum


def invalid_mask(x):

    return (

        ~np.isfinite(x)

        | (x == SENTINEL)
    )


# ==================================================
# 09. AXIS VALIDATION
# ==================================================

def validate_axis(t, rec):

    t = np.asarray(t, dtype=float)

    if t.ndim != 1 or len(t) < 12:
        raise ValueError("Invalid axis length or shape.")

    finite = bool(np.isfinite(t).all())

    dt = np.diff(t)

    monotonic = bool(
        finite and np.all(dt > 0)
    )

    if not monotonic:
        return None, False

    Ts = float(np.median(dt))

    regular = bool(
        np.allclose(
            dt, Ts,
            rtol=1e-6,
            atol=1e-9
        )
    )

    declared_fs = getattr(rec, "fs", None)

    try:
        declared_fs = float(declared_fs)
    except (TypeError, ValueError):
        declared_fs = None

    spectral_allowed = bool(
        regular
        and bool(getattr(rec, "regular", False))
        and declared_fs is not None
        and np.isclose(declared_fs, EXPECTED_FS)
        and np.isclose(1.0 / Ts, EXPECTED_FS)
    )

    return Ts, spectral_allowed



# ==================================================
# 10. SIGNAL CLEANING
# ==================================================

def clean_channel(raw):

    mask = invalid_mask(raw)

    n_invalid = int(mask.sum())

    gap = longest_gap(mask)

    if mask.all():

        raise ValueError(
            "ALL_INVALID"
        )

    if gap > MAX_GAP:

        raise ValueError(
            f"LONG_INVALID_GAP_{gap}"
        )

    # No extrapolation at recording boundaries.

    if mask[0] or mask[-1]:

        raise ValueError(
            "INVALID_RECORDING_BOUNDARY"
        )

    cleaned, audit = clean(

        raw.copy(),

        sentinel=SENTINEL,

        max_gap=MAX_GAP,

        spike_sigma=SPIKE_SIGMA
    )

    cleaned = np.asarray(
        cleaned,
        dtype=float
    )

    if audit.get("excluded", False):

        raise ValueError(
            "BACKEND_CLEANING_EXCLUDED"
        )

    if len(cleaned) != len(raw):

        raise ValueError(
            "SIGNAL_LENGTH_CHANGED"
        )

    if not np.all(np.isfinite(cleaned)):

        raise ValueError(
            "CLEANED_SIGNAL_NOT_FINITE"
        )

    if np.any(cleaned == SENTINEL):

        raise ValueError(
            "SENTINEL_REMAINS"
        )

    return cleaned, audit


# ==================================================
# 11. TIME DOMAIN FEATURES
# ==================================================

def time_features(x, t):

    dx = np.diff(x)
    dt = np.diff(t)

    slope, _ = np.polyfit(
        t - t[0],
        x,
        1
    )

    n_baseline = min(
        BASELINE_SAMPLES,
        len(x)
    )

    baseline = x[:n_baseline]

    baseline_mean = float(
        np.mean(baseline)
    )

    return {

        "mean":
            float(np.mean(x)),

        "median":
            float(np.median(x)),

        "std":
            float(np.std(x)),

        "variance":
            float(np.var(x)),

        "minimum":
            float(np.min(x)),

        "maximum":
            float(np.max(x)),

        "peak_to_peak":
            float(np.ptp(x)),

        "rms":
            float(
                np.sqrt(np.mean(x ** 2))
            ),

        "energy":
            float(np.sum(x ** 2)),

        "auc":
            float(trapezoid(x, t)),

        "delta":
            float(x[-1] - x[0]),

        "slope":
            float(slope),

        "max_abs_derivative":
            float(
                np.max(np.abs(dx / dt))
            ),

        "roughness":
            float(np.mean(dx ** 2)),

        "baseline_mean":
            baseline_mean,

        "baseline_std":
            float(np.std(baseline)),

        "max_baseline_deviation":
            float(
                np.max(
                    np.abs(x - baseline_mean)
                )
            )
    }


# ==================================================
# 12. SPECTRAL FEATURES
# ==================================================

def spectral_features(x, fs):

    N = len(x)

    xc = x - np.mean(x)

    window = signal.get_window(
        "hann",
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
        np.abs(X) / np.sum(window)
    )

    if N % 2 == 0:

        amplitude[1:-1] *= 2

    else:

        amplitude[1:] *= 2

    if np.max(amplitude[1:]) > EPS:

        peak = int(
            np.argmax(amplitude[1:]) + 1
        )

        dominant = float(f_fft[peak])

        peak_amplitude = float(
            amplitude[peak]
        )

    else:

        dominant = np.nan
        peak_amplitude = 0.0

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

    # One-sided density bin integration.

    df = fs / nperseg

    total_power = float(
        np.sum(psd) * df
    )

    if total_power > EPS:

        centroid = float(

            np.sum(f * psd)

            / np.sum(psd)
        )

        probabilities = psd / np.sum(psd)

        p = probabilities[
            probabilities > 0
        ]

        entropy = float(

            -np.sum(p * np.log(p))

            / np.log(len(probabilities))
        )

        entropy = float(
            np.clip(entropy, 0, 1)
        )

    else:

        centroid = np.nan
        entropy = np.nan

    return {

        "dominant_frequency_hz":
            dominant,

        "spectral_centroid_hz":
            centroid,

        "total_psd_power":
            total_power,

        "spectral_entropy":
            entropy,

        "spectral_peak_amplitude":
            peak_amplitude
    }


# ==================================================
# 13. COMBINED FEATURE EXTRACTION
# ==================================================

def limited_statistical_features(raw):

    raw = np.asarray(raw, dtype=float)

    valid_mask = (
        np.isfinite(raw)
        & (raw != SENTINEL)
    )

    observed = raw[valid_mask]

    if len(observed) < 12:
        raise ValueError(
            "Insufficient valid observations."
        )

    # No interpolation or time-domain processing
    # across an unverified sampling axis.

    features = {
        name: np.nan
        for name in FEATURE_NAMES
    }

    features.update({
        "mean": float(np.mean(observed)),
        "median": float(np.median(observed)),
        "std": float(np.std(observed)),
        "variance": float(np.var(observed)),
        "minimum": float(np.min(observed)),
        "maximum": float(np.max(observed)),
        "peak_to_peak": float(np.ptp(observed)),
        "rms": float(
            np.sqrt(np.mean(observed ** 2))
        ),
        "energy": float(
            np.sum(observed ** 2)
        )
    })

    audit = {
        "processing_mode": "OBSERVED_ONLY",
        "n_invalid": int((~valid_mask).sum()),
        "n_observed_used": len(observed),
        "n_corrected": 0,
        "interpolation_performed": False,
        "spectral_allowed": False
    }

    return observed, features, audit

def extract_features(x, t, spectral_allowed):

    result = time_features(x, t)

    if spectral_allowed:

        result.update(
            spectral_features(
                x,
                EXPECTED_FS
            )
        )

    else:

        # Never assign Hz without verified
        # regular sampling.

        result.update({

            name: np.nan

            for name in SPECTRAL_NAMES
        })

    if set(result) != set(FEATURE_NAMES):

        raise ValueError(
            "Feature schema mismatch."
        )

    return result


# ==================================================
# 14. MATHEMATICAL VALIDATION
# ==================================================

def feature_checks(features, x):

    return {

        "variance_identity":

            bool(np.isclose(

                features["variance"],

                features["std"] ** 2
            )),

        "energy_rms_identity":

            bool(np.isclose(

                features["energy"],

                len(x) * features["rms"] ** 2
            )),

        "peak_to_peak_identity":

            bool(np.isclose(

                features["peak_to_peak"],

                features["maximum"]
                - features["minimum"]
            )),

        "mean_within_range":

            bool(

                features["minimum"] - EPS

                <= features["mean"]

                <= features["maximum"] + EPS
            ),

        "no_infinite_features":

            bool(

                not np.isinf(
                    list(features.values())
                ).any()
            )
    }


# ==================================================
# 15. PROCESSING CONTAINERS
# ==================================================

recording_rows = []
channel_rows = []

long_rows = []
wide_rows = []

errors = []

all_channel_checks = []

observed_provenance = Counter()

channel_inventory = set()

example = None

# ==================================================
# 16. PROCESS ALL RECORDINGS
# ==================================================

for index, entry in enumerate(entries):

    try:

        rec = registry.load(
            DATASET,
            entry
        )

        recording_id = str(rec.id)

        entry_string = str(entry)

        raw = np.array(
            rec.raw,
            dtype=float,
            copy=True
        )

        axis = np.asarray(
            rec.axis,
            dtype=float
        )

        names = [

            str(name)

            for name in rec.channels
        ]

        if raw.ndim != 2:

            raise ValueError(
                "Invalid recording dimension."
            )

        if raw.shape != (
            len(axis),
            len(names)
        ):

            raise ValueError(
                "Recording shape mismatch."
            )

        if len(names) != len(set(names)):

            raise ValueError(
                "Duplicate channel names."
            )

        if len(axis) == 0:

            raise ValueError(
                "Empty recording axis."
            )

        digest = raw_hash(raw)

        provenance_key = (

            recording_id,

            entry_string,

            digest
        )

        observed_provenance[
            provenance_key
        ] += 1

        audit_match = bool(

            observed_provenance[
                provenance_key
            ]

            <= expected_provenance[
                provenance_key
            ]
        )

        if not audit_match:

            raise ValueError(
                "Raw recording differs from Step 10A."
            )

        # Unique row identifier even when recording
        # names are duplicated in source folders.

        uid = f"CAL_{index + 1:04d}"

        group = f"SHA256_{digest}"

        channel_inventory.update(names)

        # Keep native recording identity
        # and exact duplicate groups.

        identity = {

            "recording_uid": uid,

            "recording_id": recording_id,

            "source_entry": entry_string,

            "raw_sha256": digest,

            "duplicate_group_id": group
        }

        wide = {
            "recording_uid": uid
        }

        Ts, spectral_allowed = validate_axis(
            axis,
            rec
        )

        # Do not calculate time-dependent
        # features in seconds on unknown axes.

        if not spectral_allowed:

            feature_axis = np.arange(
                len(axis),
                dtype=float
            )

            axis_unit = "sample_index"

        else:

            feature_axis = axis

            axis_unit = "seconds"

        n_success = 0
        n_excluded = 0

        for j, name in enumerate(names):

            role = get_channel_role(name)

            original = raw[:, j].copy()

            mask = invalid_mask(original)

            features = {

                feature: np.nan

                for feature in FEATURE_NAMES
            }

            channel_audit = {

                **identity,

                "channel_name": name,

                "channel_index": j,

                "role": role,

                "axis_unit": axis_unit,

                "n_samples": len(original),

                "n_sentinel":

                    int(
                        np.sum(
                            original == SENTINEL
                        )
                    ),

                "n_invalid": int(mask.sum()),

                "longest_invalid_gap":

                    longest_gap(mask),

                "spectral_allowed":

                    spectral_allowed
            }

            try:

                if spectral_allowed:
                    cleaned, audit = clean_channel(original)
                    features = extract_features(
                        cleaned, feature_axis, True
                    )
                else:
                    cleaned, features, audit = (
                        limited_statistical_features(original)
                    )

                channel_audit["processing_mode"] = (
                    "FULL_DSP"
                    if spectral_allowed
                    else "OBSERVED_ONLY"
                )

                checks = feature_checks(
                    features,
                    cleaned
                )

                checks[
                    "spectral_guard"
                ] = bool(

                    spectral_allowed

                    or all(

                        np.isnan(features[k])

                        for k in SPECTRAL_NAMES
                    )
                )

                all_channel_checks.append(

                    all(checks.values())
                )

                if not all(checks.values()):

                    raise ValueError(
                        "Feature validation failed."
                    )

                channel_audit["status"] = "PASS"

                channel_audit["backend_audit"] = (
                    json_safe(audit)
                )

                if spectral_allowed:
                    channel_audit["n_corrected"] = int(
                        np.sum(mask | (original != cleaned))
                    )
                else:
                    channel_audit["n_corrected"] = 0

                scale = max(

                    float(
                        np.max(np.abs(cleaned))
                    ),

                    EPS
                )

                channel_audit[
                    "quasi_constant"
                ] = bool(

                    np.std(cleaned)

                    <= 1e-10 * scale
                )

                n_success += 1

                # Save an example containing
                # reconstructed samples if available.

                if spectral_allowed and (example is None or (mask.any() and not example["mask"].any())):

                    example = {

                        "raw": original.copy(),

                        "cleaned": cleaned.copy(),

                        "axis": feature_axis.copy(),

                        "axis_unit": axis_unit,

                        "mask": mask.copy(),

                        "name": name,

                        "recording": uid
                    }

            except Exception as exc:

                channel_audit["status"] = (
                    "EXCLUDED"
                )

                channel_audit["error"] = str(exc)

                n_excluded += 1

                features = {

                    feature: np.nan

                    for feature in FEATURE_NAMES
                }

            long_rows.append({

                **identity,

                "channel_name": name,

                "role": role,

                "axis_unit": axis_unit,

                "status": channel_audit["status"],

                **features
            })

            # Axis unit is part of the feature
            # identifier to avoid mixing units.

            for feature, value in features.items():

                if feature in (

                    "auc",

                    "slope",

                    "max_abs_derivative"
                ):

                    feature_key = (

                        f"{feature}_{axis_unit}"
                    )

                else:

                    feature_key = feature

                if not spectral_allowed:
                    feature_key = f"{feature_key}_observed_only"

                key = f"{name}__{feature_key}"

                wide[key] = value

            channel_rows.append(
                channel_audit
            )

        recording_rows.append({

            **identity,

            "axis_unit": axis_unit,

            "spectral_allowed": spectral_allowed,

            "n_channels": len(names),

            "successful_channels": n_success,

            "excluded_channels": n_excluded,

            "raw_unchanged":
                raw_hash(raw) == digest
        })

        wide_rows.append(wide)

        print(

            f"[{index + 1:03d}/{len(entries):03d}] "

            f"{uid} | "

            f"valid={n_success} | "

            f"excluded={n_excluded} | "

            f"FFT={spectral_allowed}"
        )

    except Exception as exc:

        errors.append({

            "entry": str(entry),

            "error": str(exc)
        })

        print(
            "RECORDING ERROR:",
            str(entry),
            str(exc)
        )

# ==================================================
# 17. CREATE DATAFRAMES
# ==================================================

if not long_rows or not wide_rows:

    raise ValueError(
        "No feature matrix generated."
    )

long_df = pd.DataFrame(long_rows)

wide_df = pd.DataFrame(wide_rows)

channel_df = pd.DataFrame(channel_rows)

recording_df = pd.DataFrame(recording_rows)

features_df = wide_df.drop(
    columns=["recording_uid"]
)

X = features_df.to_numpy(
    dtype=float
)

n_valid = int(

    (channel_df["status"] == "PASS").sum()
)

n_excluded = int(

    (
        channel_df["status"] == "EXCLUDED"
    ).sum()
)

# ==================================================
# 18. FEATURE QUALITY AUDIT
# ==================================================

quality_rows = []

for name in features_df.columns:

    values = features_df[name].to_numpy(
        dtype=float
    )

    observed = values[
        np.isfinite(values)
    ]

    missing = len(values) - len(observed)

    if len(observed) > 0:

        std = float(np.std(observed))

        scale = max(

            float(
                np.max(np.abs(observed))
            ),

            EPS
        )

        constant = bool(

            std <= 1e-10 * scale
        )

    else:

        std = np.nan
        constant = True

    quality_rows.append({

        "feature": name,

        "valid_count": len(observed),

        "missing_count": missing,

        "missing_pct":

            100 * missing / len(values),

        "std": std,

        "quasi_constant": constant
    })

quality_df = pd.DataFrame(
    quality_rows
)

# ==================================================
# 19. CHANNEL ROLE TEMPLATE
# ==================================================

role_template = pd.DataFrame({

    "channel_name":

        sorted(channel_inventory),

    "role":

        [

            get_channel_role(name)

            for name in sorted(
                channel_inventory
            )
        ],

    "evidence": ""
})

role_counts = (
    role_template["role"].value_counts()
)

n_gas = int(
    role_counts.get("gas", 0)
)

n_env = int(
    role_counts.get("environment", 0)
)

n_unverified = int(
    role_counts.get("unverified", 0)
)

role_schema_verified = bool(

    n_gas == 39

    and n_env == 7

    and n_unverified == 0
)

# ==================================================
# 20. SEPARATE GAS AND ENVIRONMENT FEATURES
# ==================================================

gas_names = {

    name

    for name in channel_inventory

    if get_channel_role(name) == "gas"
}

env_names = {

    name

    for name in channel_inventory

    if get_channel_role(name) == "environment"
}


def columns_for_role(names):

    return [

        column

        for column in features_df.columns

        if column.rsplit("__", 1)[0] in names
    ]


gas_columns = columns_for_role(gas_names)

env_columns = columns_for_role(env_names)

gas_df = wide_df[

    ["recording_uid"] + gas_columns
]

env_df = wide_df[

    ["recording_uid"] + env_columns
]

# ==================================================
# 21. DUPLICATE GROUP AUDIT
# ==================================================

recording_df["duplicate_group_size"] = (

    recording_df.groupby(

        "raw_sha256"

    )["raw_sha256"].transform("size")
)

duplicate_rows = recording_df[

    recording_df["duplicate_group_size"] > 1
]

# All records are retained for audit.
# Duplicate hashes are not independent samples.

# ==================================================
# 22. SYNTHETIC VALIDATION
# ==================================================

test_x = np.array([
    10., 12., 14., 16., 18.
])

test_t = np.arange(5, dtype=float)

test_features = time_features(
    test_x,
    test_t
)

test_n = 256

test_bin = 16

test_signal = 3 * np.sin(

    2 * np.pi

    * test_bin

    * np.arange(test_n)

    / test_n
)

test_spectrum = spectral_features(
    test_signal,
    1.0
)

test_guard = extract_features(

    test_signal,

    np.arange(test_n, dtype=float),

    False
)

# ==================================================
# 23. FINAL VALIDATION
# ==================================================

excluded_mask = (

    long_df["status"] == "EXCLUDED"
)

checks = {

    "feature_schema_22":

        bool(len(FEATURE_NAMES) == 22),

    "synthetic_mean":

        bool(np.isclose(

            test_features["mean"],

            14.0
        )),

    "synthetic_variance":

        bool(np.isclose(

            test_features["variance"],

            8.0
        )),

    "synthetic_energy":

        bool(np.isclose(

            test_features["energy"],

            1020.0
        )),

    "synthetic_auc":

        bool(np.isclose(

            test_features["auc"],

            56.0
        )),

    "synthetic_dominant_frequency":

        bool(np.isclose(

            test_spectrum[
                "dominant_frequency_hz"
            ],

            test_bin / test_n
        )),

    "synthetic_fft_amplitude":

        bool(np.isclose(

            test_spectrum[
                "spectral_peak_amplitude"
            ],

            3.0
        )),

    "spectral_guard_test":

        bool(all(

            np.isnan(test_guard[name])

            for name in SPECTRAL_NAMES
        )),

    "raw_unchanged":

        bool(
            recording_df["raw_unchanged"].all()
        ),

    "unique_recording_uid":

        bool(
            recording_df["recording_uid"].is_unique
        ),

    "provenance_matches_audit":

        bool(

            observed_provenance

            == expected_provenance
        ),

    "all_recordings_processed":

        bool(

            len(recording_df) == len(entries)

            and not errors
        ),

    "channel_feature_validation":

        bool(

            all_channel_checks

            and all(all_channel_checks)
        ),

    "no_infinite_features":

        bool(
            not np.isinf(X).any()
        ),

    "excluded_features_remain_missing":

        bool(

            long_df.loc[

                excluded_mask,

                FEATURE_NAMES

            ].isna().all().all()
        ),

    "nonempty_valid_channels":

        bool(n_valid > 0)
}

# ==================================================
# 24. FIGURE 1 - CLEANING COMPARISON
# ==================================================

fig1, axes = plt.subplots(

    3,

    1,

    figsize=(13, 9),

    sharex=True
)

if example is not None:

    t = example["axis"]

    raw_example = example["raw"]

    clean_example = example["cleaned"]

    mask = example["mask"]

    masked = raw_example.copy()

    masked[mask] = np.nan

    axes[0].plot(

        t,

        raw_example,

        color="#647D96",

        label="Raw"
    )

    axes[0].set_title(
        "Raw Signal Including Sentinel"
    )

    axes[1].plot(

        t,

        masked,

        color="#199DE2",

        label="Masked raw"
    )

    axes[1].plot(

        t,

        clean_example,

        color="#008A7D",

        alpha=0.8,

        label="Cleaned"
    )

    axes[1].scatter(

        t[mask],

        clean_example[mask],

        color="#E48B35",

        s=18,

        label="Reconstructed invalid samples"
    )

    axes[1].set_title(
        "Cleaned Signal"
    )

    residual = np.full_like(
        raw_example,
        np.nan
    )

    residual[~mask] = (

        raw_example[~mask]

        - clean_example[~mask]
    )

    axes[2].plot(

        t,

        residual,

        color="#E48B35",

        label="Observed residual"
    )

    axes[2].set_title(
        "Raw - Cleaned at Observed Samples"
    )

    axes[2].set_xlabel(
        example["axis_unit"]
    )

    fig1.suptitle(

        example["recording"]

        + " | "

        + example["name"]
    )

    for ax in axes:

        ax.legend(fontsize=8)

        ax.grid(
            True,
            alpha=0.25
        )

        ax.set_ylabel(
            "Sensor response"
        )

else:

    axes[0].text(
        0.5,
        0.5,
        "No valid example",
        ha="center"
    )

fig1.tight_layout()

# ==================================================
# 25. FIGURE 2 - QUALITY AUDIT
# ==================================================

fig2, axes = plt.subplots(

    2,

    2,

    figsize=(14, 10)
)

axes = axes.ravel()

axes[0].bar(

    ["Valid", "Excluded"],

    [n_valid, n_excluded],

    color=[
        "#008A7D",
        "#D64545"
    ]
)

axes[0].set_title(
    "Channel Processing Status"
)

axes[1].bar(

    np.arange(len(recording_df)),

    recording_df["excluded_channels"],

    color="#E48B35"
)

axes[1].set_title(
    "Excluded Channels per Recording"
)

axes[1].set_xlabel(
    "Recording index"
)

axes[2].bar(

    ["Gas", "Environment", "Unverified"],

    [n_gas, n_env, n_unverified],

    color=[
        "#0964EB",
        "#008A7D",
        "#E48B35"
    ]
)

axes[2].set_title(
    "Channel Role Verification"
)

axes[3].bar(

    ["Finite", "Missing"],

    [

        int(np.isfinite(X).sum()),

        int((~np.isfinite(X)).sum())
    ],

    color=[
        "#0964EB",
        "#E48B35"
    ]
)

axes[3].set_title(
    "Feature Matrix Completeness"
)

for ax in axes:

    ax.grid(
        True,
        axis="y",
        alpha=0.25
    )

fig2.tight_layout()

# ==================================================
# 26. FIGURE 3 - FEATURE HEATMAP
# ==================================================

# Standardization for visualization only.
# Not an ML-ready transformed matrix.

Z = np.full_like(
    X,
    np.nan
)

for j in range(X.shape[1]):

    col = X[:, j]

    valid = np.isfinite(col)

    if valid.sum() < 2:

        continue

    std = np.std(col[valid])

    if quality_df.iloc[j][
        "quasi_constant"
    ]:

        continue

    Z[valid, j] = (

        col[valid] - np.mean(col[valid])

    ) / std

fig3, ax = plt.subplots(

    figsize=(16, 8)
)

cmap = plt.get_cmap(
    "viridis"
).copy()

cmap.set_bad(
    "#DCE3EA"
)

mesh = ax.imshow(

    np.ma.masked_invalid(Z),

    aspect="auto",

    interpolation="nearest",

    cmap=cmap
)

ax.set_title(

    "CALIBRATION FEATURE MATRIX\n"

    "Exploratory standardization only"
)

ax.set_xlabel("Feature index")

ax.set_ylabel("Recording index")

fig3.colorbar(

    mesh,

    ax=ax,

    label="Feature Z-score"
)

fig3.tight_layout()

# ==================================================
# 27. FIGURE 4 - MISSING VALUE MAP
# ==================================================

fig4, ax = plt.subplots(

    figsize=(15, 8)
)

mesh = ax.imshow(

    ~np.isfinite(X),

    aspect="auto",

    interpolation="nearest",

    cmap="Oranges",

    vmin=0,

    vmax=1
)

ax.set_title(
    "CALIBRATION MISSING FEATURE MAP"
)

ax.set_xlabel("Feature index")

ax.set_ylabel("Recording index")

fig4.colorbar(

    mesh,

    ax=ax,

    ticks=[0, 1],

    label="0: observed / 1: missing"
)

fig4.tight_layout()

# ==================================================
# 28. EXPORT TABLES
# ==================================================

tables = {

    "recording_index.csv":
        recording_df,

    "features_long.csv":
        long_df,

    "feature_matrix_all.csv":
        wide_df,

    "channel_cleaning_audit.csv":
        channel_df,

    "feature_quality.csv":
        quality_df,

    "duplicate_recordings.csv":
        duplicate_rows,

    "channel_roles_template.csv":
        role_template
}

if gas_columns:

    tables[
        "feature_matrix_gas.csv"
    ] = gas_df

if env_columns:

    tables[
        "feature_matrix_environment.csv"
    ] = env_df

for filename, table in tables.items():

    table.to_csv(

        EXPORT_DIR / filename,

        index=False
    )

# ==================================================
# 29. EXPORT FIGURES
# ==================================================

figures = {

    "cleaning_comparison": fig1,

    "calibration_quality": fig2,

    "feature_heatmap": fig3,

    "missing_feature_map": fig4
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
# 30. AUDIT REPORT
# ==================================================

report = {

    "dataset": DATASET,

    "stage":
        "exploratory_calibration_features",

    "previous_audit":
        AUDIT_DIR.name,

    "previous_failed_checks":
        failed_previous_checks,

    "sentinel": SENTINEL,

    "maximum_gap": MAX_GAP,

    "spike_sigma": SPIKE_SIGMA,

    "initial_reference_samples":
        BASELINE_SAMPLES,

    "features_per_channel":
        len(FEATURE_NAMES),

    "feature_names":
        FEATURE_NAMES,

    "recordings_discovered":
        len(entries),

    "recordings_processed":
        len(recording_df),

    "unique_raw_hashes":

        int(
            recording_df["raw_sha256"].nunique()
        ),

    "duplicate_recording_rows":
        len(duplicate_rows),

    "successful_channels": n_valid,

    "excluded_channels": n_excluded,

    "gas_channels_verified": n_gas,

    "environment_channels_verified": n_env,

    "unverified_channels": n_unverified,

    "role_schema_verified":
        role_schema_verified,

    "feature_matrix_shape":
        list(X.shape),

    "missing_values":

        int((~np.isfinite(X)).sum()),

    "quasi_constant_features":

        int(
            quality_df["quasi_constant"].sum()
        ),

    "spectral_allowed_recordings":

        int(
            recording_df["spectral_allowed"].sum()
        ),

    "recording_errors": errors,

    "validation": checks,

    "batch_metadata_verified": False,

    "experiment_groups_verified": False,

    "ready_for_drift_fitting": False,

    "scientific_notes": [

        "No chemical labels were guessed.",

        "No batch IDs were assigned by order.",

        "Exact duplicates remain grouped.",

        "Initial reference interval is provisional.",

        "Long gaps are excluded.",

        "No global imputation was performed.",

        "No filtering beyond cleaning was applied.",

        "Unknown sampling disables Hz features.",

        "Axis-dependent features use separate names.",

        "Heatmap standardization is exploratory only.",

        "Duplicate hashes do not replace experiment IDs.",

        "Drift fitting is blocked until metadata verification."
    ]
}

with open(

    EXPORT_DIR / "calibration_feature_audit.json",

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
# 31. FINAL TERMINAL OUTPUT
# ==================================================

print("\n" + "=" * 75)

print("CALIBRATION FEATURE EXTRACTION COMPLETED")

print("=" * 75)

print(

    "Recordings:",

    len(recording_df),

    "/",

    len(entries)
)

print(
    "Successful channels:",
    n_valid
)

print(
    "Excluded channels:",
    n_excluded
)

print(
    "Duplicate recording rows:",
    len(duplicate_rows)
)

print(
    "Gas channels verified:",
    n_gas
)

print(
    "Environment channels verified:",
    n_env
)

print(
    "Unverified channels:",
    n_unverified
)

print(
    "Feature matrix:",
    X.shape
)

print(

    "Missing values:",

    int((~np.isfinite(X)).sum())
)

print(

    "Spectral allowed recordings:",

    recording_df["spectral_allowed"].sum()
)

print("\nMATHEMATICAL VALIDATION")

for name, passed in checks.items():

    print(

        name,

        "PASS" if passed else "FAIL"
    )

print(

    "\nValidation:",

    sum(checks.values()),

    "/",

    len(checks)
)

print("\nPrevious audit issues:")

for name in failed_previous_checks:

    print(" -", name)

print(
    "Channel role schema verified:",
    role_schema_verified
)

print("Batch metadata verified: NO")

print("Ready for drift fitting: NO")

print("Export directory:", EXPORT_DIR)

if all(checks.values()):

    print("SEMUA VALIDASI MATEMATIS PASS")

else:

    print("WARNING: ADA VALIDASI GAGAL")

if SHOW_PLOTS:

    plt.show()

else:

    plt.close("all")
