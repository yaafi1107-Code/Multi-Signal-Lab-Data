
from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd


# ==================================================
# 01. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_ROOT = ROOT / "exports" / "learning"


# ==================================================
# 02. LOCATE PREVIOUS EXPORTS
# ==================================================

def latest_report(pattern):

    files = sorted(
        EXPORT_ROOT.glob(pattern)
    )

    if not files:
        raise FileNotFoundError(
            f"Report not found: {pattern}"
        )

    return files[-1]


audit_path = latest_report(
    "10a_calibration_audit_*/calibration_audit.json"
)

feature_path = latest_report(
    "10b_calibration_features_*/calibration_feature_audit.json"
)

with open(audit_path, encoding="utf-8") as file:

    audit = json.load(file)

with open(feature_path, encoding="utf-8") as file:

    features = json.load(file)

# Use the audit linked by the feature report,
# rather than assuming the newest audit is correct.

linked_audit = features.get("previous_audit")

if linked_audit:

    audit_path = (
        EXPORT_ROOT
        / linked_audit
        / "calibration_audit.json"
    )

    with open(audit_path, encoding="utf-8") as file:

        audit = json.load(file)


AUDIT_DIR = audit_path.parent

FEATURE_DIR = feature_path.parent


# ==================================================
# 03. LOAD RECORDING TABLES
# ==================================================

raw_recordings = pd.read_csv(
    AUDIT_DIR / "recording_audit.csv",
    dtype={"recording_id": str}
)

processed_recordings = pd.read_csv(
    FEATURE_DIR / "recording_index.csv",
    dtype={"recording_id": str}
)

channel_audit = pd.read_csv(
    AUDIT_DIR / "channel_audit.csv"
)


# ==================================================
# 04. HEADER
# ==================================================

print("=" * 70)

print("MULTI SIGNAL LAB DATA V1")

print("STEP 10B - CALIBRATION REVIEW")

print("=" * 70)

print("Raw audit:", AUDIT_DIR.name)

print("Feature export:", FEATURE_DIR.name)


# ==================================================
# 05. RECORDING INVENTORY
# ==================================================

discovered = features["recordings_discovered"]

processed = features["recordings_processed"]

print("\nRECORDING INVENTORY")

print("-" * 70)

print("Discovered:", discovered)

print("Processed:", processed)

print("Unprocessed:", discovered - processed)

print(
    "Processed percentage:",
    round(100 * processed / max(discovered, 1), 2)
)


# ==================================================
# 06. RECORDING ERROR DIAGNOSTIC
# ==================================================

errors = features.get(
    "recording_errors",
    []
)

error_counts = Counter(
    str(item.get("error", "Unknown"))
    for item in errors
)

print("\nRECORDING ERROR DISTRIBUTION")

print("-" * 70)

if not errors:

    print("No recording errors.")

else:

    for name, count in error_counts.items():

        print(f"{count:5d} | {name}")


print("\nFIRST FIVE RECORDING ERRORS")

print("-" * 70)

for item in errors[:5]:

    print("Entry:", item.get("entry"))

    print("Error:", item.get("error"))

    print()


# ==================================================
# 07. AXIS DIAGNOSTIC
# ==================================================

def as_bool(series):

    return (
        series.astype(str)
        .str.lower()
        .eq("true")
    )


axis_columns = [
    "axis_finite",
    "axis_monotonic",
    "axis_regular",
    "sampling_matches_expected"
]

print("\nAXIS QUALITY")

print("-" * 70)

axis_summary = {}

for column in axis_columns:

    if column not in raw_recordings:

        continue

    values = as_bool(
        raw_recordings[column]
    )

    passed = int(values.sum())

    failed = int((~values).sum())

    axis_summary[column] = {
        "passed": passed,
        "failed": failed
    }

    print(
        f"{column:30s} "
        f"PASS={passed:4d} "
        f"FAIL={failed:4d}"
    )


# ==================================================
# 08. DUPLICATE RECORDING REVIEW
# ==================================================

hash_counts = raw_recordings[
    "raw_sha256"
].value_counts()

duplicate_groups = hash_counts[
    hash_counts > 1
]

print("\nDUPLICATE REVIEW")

print("-" * 70)

print(
    "Raw recording rows:",
    len(raw_recordings)
)

print(
    "Unique signal hashes:",
    len(hash_counts)
)

print(
    "Duplicate groups:",
    len(duplicate_groups)
)

print(
    "Duplicate recording rows:",
    int(duplicate_groups.sum())
)

print(
    "Redundant copies:",
    int((duplicate_groups - 1).sum())
)


# ==================================================
# 09. IDENTIFY UNPROCESSED RECORDINGS
# ==================================================

# Use both source identity and signal hash.
# Recording IDs alone may be duplicated.

raw_keys = list(zip(
    raw_recordings["recording_id"],
    raw_recordings["entry"],
    raw_recordings["raw_sha256"]
))

processed_keys = list(zip(
    processed_recordings["recording_id"],
    processed_recordings["source_entry"],
    processed_recordings["raw_sha256"]
))

raw_counter = Counter(raw_keys)

processed_counter = Counter(processed_keys)

missing_counter = (
    raw_counter - processed_counter
)

missing_rows = []

for key, count in missing_counter.items():

    recording_id, entry, digest = key

    missing_rows.append({

        "recording_id": recording_id,

        "source_entry": entry,

        "raw_sha256": digest,

        "unprocessed_count": count

    })


missing_df = pd.DataFrame(
    missing_rows,
    columns=[
        "recording_id",
        "source_entry",
        "raw_sha256",
        "unprocessed_count"
    ]
)

print("\nUNPROCESSED RECORDINGS")

print("-" * 70)

print(
    "Total unprocessed rows:",
    sum(missing_counter.values())
)

if not missing_df.empty:

    print(
        missing_df[
            ["recording_id", "unprocessed_count"]
        ].head(15).to_string(index=False)
    )


# ==================================================
# 10. CHANNEL QUALITY REVIEW
# ==================================================

all_invalid = (
    channel_audit["n_invalid"]
    == channel_audit["n_samples"]
)

quasi_constant = as_bool(
    channel_audit["quasi_constant"]
)

long_dropout = (
    channel_audit["longest_invalid_gap"] > 3
)

print("\nCHANNEL QUALITY")

print("-" * 70)

print(
    "Total channel-recording pairs:",
    len(channel_audit)
)

print(
    "All-invalid channel pairs:",
    int(all_invalid.sum())
)

print(
    "Valid quasi-constant pairs:",
    int(
        (quasi_constant & ~all_invalid).sum()
    )
)

print(
    "Long dropout pairs:",
    int(long_dropout.sum())
)

print(
    "Sentinel values:",
    int(channel_audit["n_sentinel"].sum())
)


# ==================================================
# 11. FEATURE QUALITY REVIEW
# ==================================================

print("\nFEATURE QUALITY")

print("-" * 70)

print(
    "Successful channels:",
    features.get("successful_channels")
)

print(
    "Excluded channels:",
    features.get("excluded_channels")
)

print(
    "Feature matrix:",
    features.get("feature_matrix_shape")
)

print(
    "Missing values:",
    features.get("missing_values")
)

print(
    "Spectral allowed recordings:",
    features.get("spectral_allowed_recordings")
)


# ==================================================
# 12. VALIDATION REVIEW
# ==================================================

print("\nSTEP 10A VALIDATION")

print("-" * 70)

for name, passed in audit["validation"].items():

    print(
        f"{name:40s}",
        "PASS" if passed else "FAIL"
    )


print("\nSTEP 10B VALIDATION")

print("-" * 70)

for name, passed in features["validation"].items():

    print(
        f"{name:40s}",
        "PASS" if passed else "FAIL"
    )


# ==================================================
# 13. EXPORT REVIEW REPORT
# ==================================================

REVIEW_DIR = (
    FEATURE_DIR / "review"
)

REVIEW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

missing_df.to_csv(
    REVIEW_DIR / "unprocessed_recordings.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["entry", "error"]
).to_csv(
    REVIEW_DIR / "recording_errors.csv",
    index=False
)

report = {

    "recordings_discovered": discovered,

    "recordings_processed": processed,

    "recordings_unprocessed":
        discovered - processed,

    "error_distribution":
        dict(error_counts),

    "axis_summary":
        axis_summary,

    "duplicate_groups":
        len(duplicate_groups),

    "duplicate_rows":
        int(duplicate_groups.sum()),

    "unique_signal_hashes":
        len(hash_counts),

    "all_invalid_channel_pairs":
        int(all_invalid.sum()),

    "long_dropout_pairs":
        int(long_dropout.sum()),

    "failed_audit_checks": [
        name
        for name, passed
        in audit["validation"].items()
        if not passed
    ],

    "failed_feature_checks": [
        name
        for name, passed
        in features["validation"].items()
        if not passed
    ],

    "ready_for_drift_fitting": False

}

with open(
    REVIEW_DIR / "review_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)

print("CALIBRATION REVIEW COMPLETED")

print("=" * 70)

print("Discovered:", discovered)

print("Processed:", processed)

print("Unprocessed:", discovered - processed)

print("\nERROR SUMMARY:")

for name, count in error_counts.items():

    print(f"{name}: {count}")

print("\nFAILED AUDIT CHECKS:")

for name in report["failed_audit_checks"]:

    print("-", name)

print("\nFAILED FEATURE CHECKS:")

for name in report["failed_feature_checks"]:

    print("-", name)

print("\nReady for drift fitting: NO")

print("Review exported to:", REVIEW_DIR)
