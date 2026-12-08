
from pathlib import Path
from datetime import datetime
from collections import Counter
from dataclasses import is_dataclass, fields
from backend.data import Registry

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import hashlib
import re

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "Datasets"

EXPORT_ROOT = ROOT / "exports" / "learning"

DATASET = "calibration"

SENTINEL = -5000

EXPECTED_RECORDINGS = 419

EXPECTED_CHANNELS = 46

EXPECTED_GAS_CHANNELS = 39

EXPECTED_ENV_CHANNELS = 7

EXPECTED_FS = 1.0

EPS = 1e-12

SHOW_PLOTS = True

# ==================================================
# 2. CREATE EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (
    EXPORT_ROOT
    / f"10a_calibration_audit_{run_id}"
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

# ==================================================
# 3. JSON SERIALIZATION
# ==================================================

def json_safe(value):

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

        return value

    if isinstance(value, np.ndarray):

        if value.size <= 100:

            return json_safe(value.tolist())

        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype)
        }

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

    if value is None or isinstance(
        value,
        (str, int, bool)
    ):

        return value

    return str(value)


# ==================================================
# 4. RECORDING METADATA INSPECTION
# ==================================================

def inspect_fields(obj):

    result = {}

    if isinstance(obj, dict):

        return json_safe(obj)

    if is_dataclass(obj):

        names = [
            item.name
            for item in fields(obj)
        ]

    else:

        try:

            names = list(vars(obj).keys())

        except TypeError:

            names = []

    # Explicitly inspect likely metadata fields.

    names += [

        "id",
        "dataset",
        "batch",
        "label",
        "labels",
        "target",
        "targets",
        "chemical",
        "concentration",
        "group",
        "group_id",
        "sample_id",
        "experiment_id",
        "metadata",
        "meta",
        "source",
        "path",
        "axis_type",
        "axis_unit",
        "fs",
        "regular"
    ]

    for name in sorted(set(names)):

        if name.startswith("_"):

            continue

        if name in ("raw", "axis"):

            continue

        try:

            value = getattr(obj, name)

        except (AttributeError, TypeError):

            continue

        if callable(value):

            continue

        result[name] = json_safe(value)

    return result


# ==================================================
# 5. RAW SIGNAL HASH
# ==================================================

def signal_hash(raw):

    values = np.ascontiguousarray(
        raw,
        dtype=np.float64
    )

    return hashlib.sha256(
        values.tobytes()
    ).hexdigest()


# ==================================================
# 6. IDENTIFY LONGEST INVALID GAP
# ==================================================

def longest_invalid_gap(mask):

    mask = np.asarray(
        mask,
        dtype=bool
    )

    longest = 0

    current = 0

    for invalid in mask:

        if invalid:

            current += 1

            longest = max(
                longest,
                current
            )

        else:

            current = 0

    return int(longest)


# ==================================================
# 7. DATASET REGISTRY
# ==================================================

registry = Registry(DATA_ROOT)

recordings = registry.entries(DATASET)

if not recordings:

    raise ValueError(
        "Dataset Calibration tidak ditemukan."
    )

print("=" * 70)

print("MULTI SIGNAL LAB DATA V1")

print("STEP 10A - CALIBRATION DATASET AUDIT")

print("=" * 70)

print("Dataset:", DATASET)

print("Discovered recordings:", len(recordings))

print("Expected recordings:", EXPECTED_RECORDINGS)

# ==================================================
# 8. AUDIT CONTAINERS
# ==================================================

recording_rows = []

channel_rows = []

metadata_rows = []

errors = []

schema_counter = Counter()

first_raw = None

first_axis = None

first_channels = None

first_id = None

# ==================================================
# 9. PROCESS ALL RECORDINGS
# ==================================================

for index, entry in enumerate(recordings):

    try:

        rec = registry.load(
            DATASET,
            entry
        )

        recording_id = str(rec.id)

        raw = np.array(

            rec.raw,

            dtype=float,

            copy=True
        )

        axis = np.asarray(

            rec.axis,

            dtype=float
        )

        channels = [

            str(name)

            for name in rec.channels
        ]

        if raw.ndim != 2:

            raise ValueError(
                "Raw data harus 2D."
            )

        if raw.shape[0] != len(axis):

            raise ValueError(
                "Axis length mismatch."
            )

        if raw.shape[1] != len(channels):

            raise ValueError(
                "Channel count mismatch."
            )

        if len(axis) < 2:

            raise ValueError(
                "Recording terlalu pendek."
            )

        hash_before = signal_hash(raw)

        n_samples, n_channels = raw.shape

        schema_counter[
            tuple(channels)
        ] += 1

        # Separate invalid categories.

        nan_mask = np.isnan(raw)

        inf_mask = np.isinf(raw)

        sentinel_mask = (
            raw == SENTINEL
        )

        invalid_mask = (

            nan_mask
            | inf_mask
            | sentinel_mask
        )

        # Time axis audit.

        dt = np.diff(axis)

        finite_axis = bool(

            np.all(np.isfinite(axis))
        )

        monotonic = bool(

            finite_axis
            and np.all(dt > 0)
        )

        regular = bool(

            monotonic

            and np.allclose(

                dt,

                np.median(dt),

                rtol=1e-6,

                atol=1e-9
            )
        )

        Ts = (

            float(np.median(dt))

            if regular

            else None
        )

        fs = (

            1.0 / Ts

            if Ts is not None

            else None
        )

        sampling_match = bool(

            fs is not None

            and np.isclose(

                fs,

                EXPECTED_FS
            )
        )

        # Read original metadata without
        # assigning guessed chemical labels.

        rec_metadata = inspect_fields(rec)

        entry_metadata = inspect_fields(entry)

        metadata_rows.append({

            "recording_id": recording_id,

            "entry_repr": str(entry),

            "entry_fields": entry_metadata,

            "recording_fields": rec_metadata,

            "channel_names": channels
        })

        # Audit every channel independently.

        for j, name in enumerate(channels):

            x = raw[:, j]

            invalid = invalid_mask[:, j]

            valid_values = x[~invalid]

            n_invalid = int(

                np.sum(invalid)
            )

            n_sentinel = int(

                np.sum(
                    sentinel_mask[:, j]
                )
            )

            if len(valid_values) > 0:

                mean = float(

                    np.mean(valid_values)
                )

                std = float(

                    np.std(valid_values)
                )

                reference_scale = max(

                    float(

                        np.max(
                            np.abs(valid_values)
                        )
                    ),

                    EPS
                )

                quasi_constant = bool(

                    std <= (
                        1e-10 * reference_scale
                    )
                )

            else:

                mean = None

                std = None

                quasi_constant = True

            # Consecutive valid sample pairs.

            valid_pairs = (

                (~invalid[:-1])

                & (~invalid[1:])
            )

            repeat_count = int(

                np.sum(

                    (x[1:] == x[:-1])

                    & valid_pairs
                )
            )

            n_valid_pairs = int(

                np.sum(valid_pairs)
            )

            repeat_pct = (

                100 * repeat_count
                / n_valid_pairs

                if n_valid_pairs > 0

                else None
            )

            channel_rows.append({

                "recording_id": recording_id,

                "channel_index": j,

                "channel_name": name,

                "n_samples": n_samples,

                "n_nan": int(
                    nan_mask[:, j].sum()
                ),

                "n_inf": int(
                    inf_mask[:, j].sum()
                ),

                "n_sentinel": n_sentinel,

                "n_invalid": n_invalid,

                "invalid_pct":

                    100 * n_invalid
                    / n_samples,

                "longest_invalid_gap":

                    longest_invalid_gap(
                        invalid
                    ),

                "mean_valid": mean,

                "std_valid": std,

                "quasi_constant":
                    quasi_constant,

                "sample_repeat_pct":
                    repeat_pct
            })

        hash_after = signal_hash(raw)

        recording_rows.append({

            "recording_id": recording_id,

            "entry": str(entry),

            "n_samples": n_samples,

            "n_channels": n_channels,

            "n_nan": int(nan_mask.sum()),

            "n_inf": int(inf_mask.sum()),

            "n_sentinel": int(
                sentinel_mask.sum()
            ),

            "n_invalid": int(
                invalid_mask.sum()
            ),

            "axis_finite": finite_axis,

            "axis_monotonic": monotonic,

            "axis_regular": regular,

            "sampling_period": Ts,

            "sampling_frequency": fs,

            "sampling_matches_expected":
                sampling_match,

            "raw_unchanged":

                hash_before == hash_after,

            "raw_sha256": hash_before
        })

        if first_raw is None:

            first_raw = raw.copy()

            first_axis = axis.copy()

            first_channels = channels.copy()

            first_id = recording_id

        print(

            f"[{index + 1:03d}/"
            f"{len(recordings):03d}] "

            f"{recording_id} | "

            f"shape={raw.shape} | "

            f"-5000={sentinel_mask.sum()}"
        )

    except Exception as exc:

        errors.append({

            "entry": str(entry),

            "error": str(exc)
        })

        print(

            "ERROR:", entry, exc
        )

# ==================================================
# 10. CREATE AUDIT TABLES
# ==================================================

if not recording_rows:

    raise ValueError(
        "Tidak ada recording yang berhasil dimuat."
    )

recording_df = pd.DataFrame(

    recording_rows
)

channel_df = pd.DataFrame(

    channel_rows
)

# ==================================================
# 11. CHANNEL SCHEMA
# ==================================================

schema_rows = []

for schema_id, (schema, count) in enumerate(

    schema_counter.items(),

    start=1
):

    for index, name in enumerate(schema):

        schema_rows.append({

            "schema_id": schema_id,

            "recording_count": count,

            "channel_index": index,

            "channel_name": name
        })

schema_df = pd.DataFrame(

    schema_rows
)

print("\nCHANNEL SCHEMA")

print("-" * 70)

print(

    schema_df.to_string(
        index=False
    )
)

# ==================================================
# 12. PRINT FIRST RECORDING METADATA
# ==================================================

print("\nFIRST RECORDING METADATA")

print("-" * 70)

print(

    json.dumps(

        json_safe(metadata_rows[0]),

        indent=2,

        ensure_ascii=False
    )
)

# ==================================================
# 13. INVENTORY RAW SOURCE FILES
# ==================================================

source_rows = []

for path in DATA_ROOT.rglob("*"):

    if not path.is_file():

        continue

    if "__MACOSX" in path.parts:

        continue

    if path.name.startswith("._"):

        continue

    if path.name == ".DS_Store":

        continue

    relative = path.relative_to(DATA_ROOT)

    # Inventory only paths whose folder names
    # indicate Calibration.

    if "calibration" not in str(relative).lower():

        continue

    source_rows.append({

        "relative_path": str(relative),

        "extension": path.suffix.lower(),

        "size_bytes": path.stat().st_size
    })

source_df = pd.DataFrame(

    source_rows,

    columns=[

        "relative_path",

        "extension",

        "size_bytes"
    ]
)

# ==================================================
# 14. DUPLICATE AUDIT
# ==================================================

duplicate_rows = recording_df[

    recording_df["raw_sha256"]

    .duplicated(keep=False)

].copy()

# ==================================================
# 15. CHANNEL AGGREGATION
# ==================================================

channel_summary = (

    channel_df.groupby(

        ["channel_index", "channel_name"],

        as_index=False

    ).agg(

        recordings=("recording_id", "size"),

        samples=("n_samples", "sum"),

        sentinel_count=("n_sentinel", "sum"),

        invalid_count=("n_invalid", "sum"),

        max_invalid_gap=(
            "longest_invalid_gap",
            "max"
        ),

        quasi_constant_recordings=(
            "quasi_constant",
            "sum"
        )
    )
)

channel_summary["invalid_pct"] = (

    100

    * channel_summary["invalid_count"]

    / channel_summary["samples"]
)

# ==================================================
# 16. VALIDATION CHECKS
# ==================================================

checks = {

    "all_discovered_recordings_loaded":

        bool(

            len(recording_df)
            == len(recordings)

            and not errors
        ),

    "expected_recording_count":

        bool(

            len(recording_df)
            == EXPECTED_RECORDINGS
        ),

    "recording_ids_unique":

        bool(

            recording_df[
                "recording_id"
            ].is_unique
        ),

    "expected_channel_count":

        bool(

            (
                recording_df["n_channels"]
                == EXPECTED_CHANNELS
            ).all()
        ),

    "channel_schema_consistent":

        bool(

            len(schema_counter) == 1
        ),

    "finite_axes":

        bool(

            recording_df[
                "axis_finite"
            ].all()
        ),

    "monotonic_axes":

        bool(

            recording_df[
                "axis_monotonic"
            ].all()
        ),

    "regular_axes":

        bool(

            recording_df[
                "axis_regular"
            ].all()
        ),

    "sampling_frequency_1hz":

        bool(

            recording_df[
                "sampling_matches_expected"
            ].all()
        ),

    "raw_signal_unchanged":

        bool(

            recording_df[
                "raw_unchanged"
            ].all()
        ),

    "sentinel_counts_consistent":

        bool(

            recording_df["n_sentinel"].sum()

            == channel_df["n_sentinel"].sum()
        ),

    "invalid_counts_consistent":

        bool(

            recording_df["n_invalid"].sum()

            == channel_df["n_invalid"].sum()
        )
}

print("\nAUDIT VALIDATION")

print("-" * 70)

for name, passed in checks.items():

    status = (

        "PASS"

        if passed

        else "REVIEW"
    )

    print(f"{name}: {status}")

# ==================================================
# 17. FIGURE 1 - SENTINEL AUDIT
# ==================================================

fig1, axes = plt.subplots(

    2,

    1,

    figsize=(14, 9)
)

axes[0].bar(

    np.arange(len(recording_df)),

    recording_df["n_sentinel"],

    color="#D64545"
)

axes[0].set_title(

    "Sentinel -5000 Count by Recording"
)

axes[0].set_xlabel("Recording index")

axes[0].set_ylabel("Sentinel samples")

axes[1].bar(

    np.arange(len(channel_summary)),

    channel_summary["invalid_pct"],

    color="#E48B35"
)

axes[1].set_title(

    "Invalid Sample Percentage by Channel"
)

axes[1].set_xlabel("Channel index")

axes[1].set_ylabel("Invalid (%)")

for ax in axes:

    ax.grid(

        True,

        axis="y",

        alpha=0.25
    )

fig1.tight_layout()

# ==================================================
# 18. FIGURE 2 - FIRST RECORDING QUALITY
# ==================================================

invalid_first = (

    ~np.isfinite(first_raw)

    | (first_raw == SENTINEL)
)

fig2, ax = plt.subplots(

    figsize=(15, 8)
)

mesh = ax.imshow(

    invalid_first.T,

    aspect="auto",

    interpolation="nearest",

    cmap="Oranges",

    vmin=0,

    vmax=1
)

ax.set_title(

    f"Invalid Data Map - {first_id}"
)

ax.set_xlabel("Sample index")

ax.set_ylabel("Channel")

ax.set_yticks(

    np.arange(len(first_channels))
)

ax.set_yticklabels(

    first_channels,

    fontsize=7
)

fig2.colorbar(

    mesh,

    ax=ax,

    ticks=[0, 1],

    label="0: valid / 1: invalid"
)

fig2.tight_layout()

# ==================================================
# 19. FIGURE 3 - RECORDING LENGTH
# ==================================================

fig3, ax = plt.subplots(

    figsize=(12, 5)
)

ax.bar(

    np.arange(len(recording_df)),

    recording_df["n_samples"],

    color="#0964EB"
)

ax.set_title(

    "Recording Length Audit"
)

ax.set_xlabel("Recording index")

ax.set_ylabel("Number of samples")

ax.grid(

    True,

    axis="y",

    alpha=0.25
)

fig3.tight_layout()

# ==================================================
# 20. FIGURE 4 - SENTINEL MASKING EXAMPLE
# ==================================================

# Select the channel with most invalid samples
# in the first recording.

j = int(

    np.argmax(

        invalid_first.sum(axis=0)
    )
)

example_raw = first_raw[:, j].copy()

mask = invalid_first[:, j]

# Masking only. No cleaning or interpolation yet.

masked = example_raw.copy()

masked[mask] = np.nan

fig4, axes = plt.subplots(

    2,

    1,

    figsize=(13, 7),

    sharex=True
)

axes[0].plot(

    first_axis,

    example_raw,

    color="#647D96"
)

axes[0].set_title(

    "Raw Signal - Including Sentinel"
)

axes[0].set_ylabel("Sensor response")

axes[1].plot(

    first_axis,

    masked,

    color="#199DE2"
)

axes[1].set_title(

    "Invalid Values Masked - Not Reconstructed"
)

axes[1].set_ylabel("Sensor response")

axes[1].set_xlabel(

    "Original recording axis"
)

for ax in axes:

    ax.grid(True, alpha=0.25)

fig4.suptitle(

    f"Channel: {first_channels[j]}"
)

fig4.tight_layout()

# ==================================================
# 21. EXPORT CSV FILES
# ==================================================

recording_df.to_csv(

    EXPORT_DIR / "recording_audit.csv",

    index=False
)

channel_df.to_csv(

    EXPORT_DIR / "channel_audit.csv",

    index=False
)

channel_summary.to_csv(

    EXPORT_DIR / "channel_summary.csv",

    index=False
)

schema_df.to_csv(

    EXPORT_DIR / "channel_schema.csv",

    index=False
)

duplicate_rows.to_csv(

    EXPORT_DIR / "duplicate_recordings.csv",

    index=False
)

source_df.to_csv(

    EXPORT_DIR / "source_inventory.csv",

    index=False
)

# ==================================================
# 22. EXPORT METADATA
# ==================================================

with open(

    EXPORT_DIR / "recording_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        json_safe(metadata_rows),

        file,

        indent=2,

        ensure_ascii=False,

        allow_nan=False
    )

# ==================================================
# 23. EXPORT FIGURES
# ==================================================

figures = {

    "sentinel_audit": fig1,

    "invalid_data_map": fig2,

    "recording_length": fig3,

    "sentinel_masking": fig4
}

for name, figure in figures.items():

    figure.savefig(

        EXPORT_DIR / f"{name}.png",

        dpi=300,

        facecolor="white"
    )

    figure.savefig(

        EXPORT_DIR / f"{name}.svg",

        facecolor="white"
    )

# ==================================================
# 24. EXPORT SUMMARY JSON
# ==================================================

report = {

    "dataset": DATASET,

    "stage": "metadata_and_raw_audit",

    "expected_recordings":
        EXPECTED_RECORDINGS,

    "expected_channels":
        EXPECTED_CHANNELS,

    "expected_gas_channels":
        EXPECTED_GAS_CHANNELS,

    "expected_environment_channels":
        EXPECTED_ENV_CHANNELS,

    "discovered_recordings":
        len(recordings),

    "loaded_recordings":
        len(recording_df),

    "channel_schema_count":
        len(schema_counter),

    "total_sentinel_values":

        int(
            recording_df["n_sentinel"].sum()
        ),

    "total_invalid_values":

        int(
            recording_df["n_invalid"].sum()
        ),

    "duplicate_recordings":

        len(duplicate_rows),

    "quasi_constant_channel_pairs":

        int(
            channel_df["quasi_constant"].sum()
        ),

    "sentinel": SENTINEL,

    "validation": checks,

    "errors": errors,

    "metadata_verified": False,

    "scientific_notes": [

        "No chemical labels were inferred.",

        "No batch assignments were guessed.",

        "Gas and environment channel roles "
        "require metadata verification.",

        "Invalid samples were audited, "
        "not reconstructed.",

        "Exact duplicate hashes do not "
        "replace experiment group metadata.",

        "No drift parameters have been fitted."
    ]
}

with open(

    EXPORT_DIR / "calibration_audit.json",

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

print("CALIBRATION DATASET AUDIT COMPLETED")

print("=" * 70)

print(

    "Recordings discovered:",

    len(recordings)
)

print(

    "Recordings loaded:",

    len(recording_df)
)

print(

    "Channel counts:",

    sorted(

        recording_df["n_channels"]
        .unique()
        .tolist()
    )
)

print(

    "Unique channel schemas:",

    len(schema_counter)
)

print(

    "Total sentinel values:",

    recording_df["n_sentinel"].sum()
)

print(

    "Total invalid values:",

    recording_df["n_invalid"].sum()
)

print(

    "Duplicate recording rows:",

    len(duplicate_rows)
)

print(

    "Quasi-constant channel pairs:",

    channel_df["quasi_constant"].sum()
)

print(

    "Validation:",

    sum(checks.values()),

    "/",

    len(checks)
)

print(

    "Metadata verification:",

    "REQUIRED BEFORE DRIFT FITTING"
)

print(

    "Export directory:",

    EXPORT_DIR
)

if all(checks.values()):

    print("SEMUA VALIDASI AUDIT PASS")

else:

    print("BEBERAPA HASIL MEMERLUKAN REVIEW")

if SHOW_PLOTS:

    plt.show()

else:

    plt.close("all")
