
from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import re

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_ROOT = ROOT / "exports" / "learning"

EXPECTED_RECORDINGS = 419
EXPECTED_CHANNELS = 46
EXPECTED_GAS_CHANNELS = 39
EXPECTED_ENV_CHANNELS = 7
EXPECTED_FS = 1.0

SHOW_PLOTS = True

# ==================================================
# 2. FIND LATEST CALIBRATION AUDIT
# ==================================================

audit_runs = sorted([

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
])

if not audit_runs:

    raise FileNotFoundError(
        "Jalankan Step 10A terlebih dahulu."
    )

AUDIT_DIR = audit_runs[-1]

print("=" * 75)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 10A - CALIBRATION DIAGNOSTIC")
print("=" * 75)

print("Audit source:", AUDIT_DIR)

# ==================================================
# 3. LOAD PREVIOUS AUDIT FILES
# ==================================================

with open(

    AUDIT_DIR / "calibration_audit.json",

    encoding="utf-8"

) as file:

    previous_audit = json.load(file)

with open(

    AUDIT_DIR / "recording_metadata.json",

    encoding="utf-8"

) as file:

    metadata = json.load(file)

recordings = pd.read_csv(

    AUDIT_DIR / "recording_audit.csv"
)

channels = pd.read_csv(

    AUDIT_DIR / "channel_audit.csv"
)

schema = pd.read_csv(

    AUDIT_DIR / "channel_schema.csv"
)

source_inventory = pd.read_csv(

    AUDIT_DIR / "source_inventory.csv"
)

# ==================================================
# 4. PREVIOUS VALIDATION REVIEW
# ==================================================

validation_rows = []

failed_checks = []

print("\nPREVIOUS VALIDATION RESULTS")

print("-" * 75)

for name, passed in previous_audit[
    "validation"
].items():

    status = "PASS" if passed else "REVIEW"

    print(f"{name:40s}: {status}")

    validation_rows.append({

        "validation": name,

        "passed": bool(passed),

        "status": status
    })

    if not passed:

        failed_checks.append(name)

print("\nVALIDATIONS REQUIRING REVIEW")

print("-" * 75)

for index, name in enumerate(

    failed_checks,

    start=1
):

    print(f"{index}. {name}")

# ==================================================
# 5. RECORDING COUNT DIAGNOSTIC
# ==================================================

discovered = previous_audit[
    "discovered_recordings"
]

loaded = len(recordings)

unique_ids = recordings[
    "recording_id"
].nunique()

unique_signals = recordings[
    "raw_sha256"
].nunique()

print("\nRECORDING COUNT")

print("-" * 75)

print("Expected recordings:", EXPECTED_RECORDINGS)

print("Discovered recordings:", discovered)

print("Loaded recordings:", loaded)

print("Unique recording IDs:", unique_ids)

print("Unique signal hashes:", unique_signals)

print(

    "Difference from expected:",

    loaded - EXPECTED_RECORDINGS
)

# ==================================================
# 6. RECORDING ID DUPLICATES
# ==================================================

id_duplicates = recordings[

    recordings["recording_id"]
    .duplicated(keep=False)

].copy()

print("\nDUPLICATE RECORDING IDS")

print("-" * 75)

print("Duplicate ID rows:", len(id_duplicates))

if not id_duplicates.empty:

    print(

        id_duplicates[

            ["recording_id", "entry"]

        ].head(20).to_string(index=False)
    )

# ==================================================
# 7. EXACT SIGNAL DUPLICATE GROUPS
# ==================================================

duplicate_mask = recordings[

    "raw_sha256"

].duplicated(keep=False)

duplicates = recordings[

    duplicate_mask

].copy()

hash_counts = recordings.groupby(

    "raw_sha256"

).size()

duplicate_counts = hash_counts[

    hash_counts > 1
]

n_duplicate_groups = len(

    duplicate_counts
)

n_redundant_copies = int(

    (duplicate_counts - 1).sum()
)

# Use signal hash as a provisional exact-duplicate
# group identifier, not a verified experiment group.

recordings["duplicate_group_id"] = (

    recordings["raw_sha256"]

    .map(lambda x: f"SHA256_{x}")
)

duplicate_group_rows = []

for sha, group in duplicates.groupby(

    "raw_sha256"
):

    group_size = len(group)

    duplicate_group_rows.append({

        "raw_sha256": sha,

        "group_size": group_size,

        "redundant_copies":
            group_size - 1,

        "recording_ids":

            " | ".join(

                group["recording_id"]
                .astype(str)
                .tolist()
            ),

        "source_entries":

            " | ".join(

                group["entry"]
                .astype(str)
                .tolist()
            )
    })

duplicate_group_df = pd.DataFrame(

    duplicate_group_rows,

    columns=[

        "raw_sha256",

        "group_size",

        "redundant_copies",

        "recording_ids",

        "source_entries"
    ]
)

print("\nEXACT SIGNAL DUPLICATES")

print("-" * 75)

print("Duplicate rows:", len(duplicates))

print("Duplicate groups:", n_duplicate_groups)

print("Redundant copies:", n_redundant_copies)

print("Unique signal hashes:", unique_signals)

if not duplicate_group_df.empty:

    print(

        duplicate_group_df[

            ["group_size", "recording_ids"]

        ].head(10).to_string(index=False)
    )

# ==================================================
# 8. CHANNEL COUNT AND SCHEMA
# ==================================================

print("\nCHANNEL COUNT DISTRIBUTION")

print("-" * 75)

print(

    recordings["n_channels"]

    .value_counts()

    .sort_index()

    .to_string()
)

unexpected_channels = recordings[

    recordings["n_channels"]

    != EXPECTED_CHANNELS

].copy()

print(

    "Recordings with unexpected channel count:",

    len(unexpected_channels)
)

print("\nCHANNEL SCHEMA")

print("-" * 75)

print(schema.to_string(index=False))

print(

    "Unique channel schemas:",

    schema["schema_id"].nunique()
)

# ==================================================
# 9. AXIS AND SAMPLING DIAGNOSTIC
# ==================================================

print("\nAXIS DIAGNOSTIC")

print("-" * 75)

axis_columns = [

    "axis_finite",

    "axis_monotonic",

    "axis_regular",

    "sampling_matches_expected"
]

axis_problem_mask = np.zeros(

    len(recordings),

    dtype=bool
)

for name in axis_columns:

    values = recordings[name].map(

        lambda value:

        str(value).lower() == "true"
    )

    n_failed = int(

        (~values).sum()
    )

    axis_problem_mask |= (

        ~values.to_numpy()
    )

    print(

        f"{name:35s}: "

        f"{n_failed} problematic recordings"
    )

axis_problems = recordings.loc[

    axis_problem_mask

].copy()

print("\nSAMPLING FREQUENCY DISTRIBUTION")

print("-" * 75)

print(

    recordings["sampling_frequency"]

    .value_counts(dropna=False)

    .to_string()
)

if not axis_problems.empty:

    print("\nFIRST AXIS PROBLEMS")

    print(

        axis_problems[

            [

                "recording_id",

                "sampling_frequency",

                "axis_monotonic",

                "axis_regular"
            ]

        ].head(15).to_string(index=False)
    )

# ==================================================
# 10. SENTINEL AND INVALID VALUE AUDIT
# ==================================================

invalid_summary = {

    "total_samples":

        int(channels["n_samples"].sum()),

    "total_nan":

        int(channels["n_nan"].sum()),

    "total_inf":

        int(channels["n_inf"].sum()),

    "total_sentinel":

        int(channels["n_sentinel"].sum()),

    "total_invalid":

        int(channels["n_invalid"].sum())
}

invalid_summary["invalid_pct"] = (

    100

    * invalid_summary["total_invalid"]

    / max(

        invalid_summary["total_samples"],

        1
    )
)

print("\nINVALID VALUE SUMMARY")

print("-" * 75)

for name, value in invalid_summary.items():

    print(f"{name}: {value}")

# ==================================================
# 11. SEPARATE INVALID AND CONSTANT CHANNELS
# ==================================================

constant_mask = channels[

    "quasi_constant"

].map(

    lambda value:

    str(value).lower() == "true"
)

all_invalid_mask = (

    channels["n_invalid"]

    == channels["n_samples"]
)

constant_valid_mask = (

    constant_mask

    & ~all_invalid_mask
)

channels["quality_category"] = np.select(

    [

        all_invalid_mask,

        constant_valid_mask,

        channels["n_invalid"] > 0
    ],

    [

        "ALL_INVALID",

        "QUASI_CONSTANT",

        "PARTIAL_INVALID"
    ],

    default="VARIABLE_NO_INVALID"
)

quality_counts = channels[

    "quality_category"

].value_counts()

print("\nCHANNEL QUALITY CATEGORIES")

print("-" * 75)

print(quality_counts.to_string())

quasi_constant_rows = channels.loc[

    constant_mask

].copy()

all_invalid_rows = channels.loc[

    all_invalid_mask

].copy()

# ==================================================
# 12. LONG DROPOUT AUDIT
# ==================================================

# Provisional cleaning parameter.
# This is not a verified instrument specification.

MAX_GAP = 3

long_gap_rows = channels[

    channels["longest_invalid_gap"]

    > MAX_GAP

].copy()

print("\nLONG DROPOUT AUDIT")

print("-" * 75)

print("Maximum short gap:", MAX_GAP)

print(

    "Channel pairs with longer gaps:",

    len(long_gap_rows)
)

# ==================================================
# 13. SOURCE FILE INVENTORY
# ==================================================

print("\nSOURCE FILE INVENTORY")

print("-" * 75)

if source_inventory.empty:

    print("No matching source paths found.")

else:

    print(

        source_inventory["extension"]

        .value_counts()

        .to_string()
    )

    print("\nFirst source paths:")

    print(

        source_inventory["relative_path"]

        .head(15)

        .to_string(index=False)
    )

# ==================================================
# 14. EXACT SOURCE FILE HASHING
# ==================================================

DATA_ROOT = ROOT / "Datasets"

file_hash_rows = []

for _, item in source_inventory.iterrows():

    if str(item["extension"]).lower() != ".txt":

        continue

    path = DATA_ROOT / str(

        item["relative_path"]
    )

    if not path.is_file():

        continue

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:

                break

            digest.update(chunk)

    file_hash_rows.append({

        "relative_path":

            str(item["relative_path"]),

        "size_bytes":

            path.stat().st_size,

        "file_sha256":

            digest.hexdigest()
    })

file_hash_df = pd.DataFrame(

    file_hash_rows,

    columns=[

        "relative_path",

        "size_bytes",

        "file_sha256"
    ]
)

file_duplicates = file_hash_df[

    file_hash_df["file_sha256"]

    .duplicated(keep=False)

].copy()

print("\nEXACT FILE DUPLICATES")

print("-" * 75)

print("TXT files hashed:", len(file_hash_df))

print("Duplicate TXT file rows:", len(file_duplicates))

# ==================================================
# 15. METADATA FIELD DISCOVERY
# ==================================================

metadata_fields = Counter()

for item in metadata:

    fields = item.get(

        "recording_fields",

        {}
    )

    if isinstance(fields, dict):

        metadata_fields.update(

            fields.keys()
        )

print("\nAVAILABLE METADATA FIELDS")

print("-" * 75)

for field, count in metadata_fields.most_common():

    print(f"{field:30s}: {count}")

metadata_fields_df = pd.DataFrame(

    [

        {

            "field": field,

            "recording_count": count
        }

        for field, count

        in metadata_fields.items()
    ]
)

# ==================================================
# 16. METADATA CANDIDATES
# ==================================================

# Candidate fields are copied from the existing
# metadata only. No labels are guessed.

candidate_rows = []

def collect_candidates(obj, prefix=""):

    result = {}

    if not isinstance(obj, dict):

        return result

    for key, value in obj.items():

        current_key = (

            f"{prefix}.{key}"

            if prefix else str(key)
        )

        if isinstance(value, dict):

            result.update(

                collect_candidates(

                    value,

                    current_key
                )
            )

        elif re.search(

            r"batch|label|chemical|target|"
            r"group|concentration|sample|"
            r"experiment|source|path",

            str(key),

            flags=re.IGNORECASE
        ):

            result[current_key] = value

    return result

for item in metadata:

    row = {

        "recording_id":

            item.get("recording_id"),

        "entry_repr":

            item.get("entry_repr")
    }

    row.update(

        collect_candidates(

            item.get("recording_fields", {}),

            "recording"
        )
    )

    row.update(

        collect_candidates(

            item.get("entry_fields", {}),

            "entry"
        )
    )

    candidate_rows.append(row)

candidate_df = pd.DataFrame(candidate_rows)

print("\nMETADATA CANDIDATE COLUMNS")

print("-" * 75)

for name in candidate_df.columns:

    print(name)

print("\nFIRST THREE METADATA RECORDINGS")

print("-" * 75)

for item in metadata[:3]:

    print(

        json.dumps(

            item,

            indent=2,

            ensure_ascii=False
        )
    )

# ==================================================
# 17. CREATE EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(

    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (

    EXPORT_ROOT

    / f"10a_diagnostic_{run_id}"
)

EXPORT_DIR.mkdir(

    parents=True,

    exist_ok=False
)

# ==================================================
# 18. FIGURE 1 - RECORDING DIAGNOSTICS
# ==================================================

fig1, axes = plt.subplots(

    2,

    2,

    figsize=(14, 10)
)

axes = axes.ravel()

axes[0].bar(

    ["Expected", "Loaded", "Unique hash"],

    [

        EXPECTED_RECORDINGS,

        loaded,

        unique_signals
    ],

    color=[

        "#647D96",

        "#0964EB",

        "#008A7D"
    ]
)

axes[0].set_title(

    "Recording Inventory"
)

axes[0].set_ylabel("Count")

axes[1].bar(

    [

        "Duplicate rows",

        "Duplicate groups",

        "Redundant copies"
    ],

    [

        len(duplicates),

        n_duplicate_groups,

        n_redundant_copies
    ],

    color=[

        "#E48B35",

        "#7951BE",

        "#D64545"
    ]
)

axes[1].set_title(

    "Duplicate Signal Diagnostics"
)

axes[1].tick_params(

    axis="x",

    labelrotation=15
)

channel_counts = recordings[

    "n_channels"

].value_counts().sort_index()

axes[2].bar(

    channel_counts.index.astype(str),

    channel_counts.values,

    color="#199DE2"
)

axes[2].set_title(

    "Channel Count Distribution"
)

axes[2].set_xlabel("Number of channels")

axes[2].set_ylabel("Recordings")

axes[3].bar(

    ["PASS", "REVIEW"],

    [

        len(validation_rows)

        - len(failed_checks),

        len(failed_checks)
    ],

    color=[

        "#008A7D",

        "#E48B35"
    ]
)

axes[3].set_title(

    "Previous Audit Validation"
)

for ax in axes:

    ax.grid(

        True,

        axis="y",

        alpha=0.25
    )

fig1.tight_layout()

# ==================================================
# 19. FIGURE 2 - CHANNEL QUALITY
# ==================================================

fig2, axes = plt.subplots(

    1,

    2,

    figsize=(15, 6)
)

axes[0].barh(

    quality_counts.index,

    quality_counts.values,

    color="#0964EB"
)

axes[0].set_title(

    "Channel Quality Categories"
)

axes[0].set_xlabel("Recording-channel pairs")

axes[1].bar(

    [

        "NaN",

        "Inf",

        "Sentinel -5000"
    ],

    [

        invalid_summary["total_nan"],

        invalid_summary["total_inf"],

        invalid_summary["total_sentinel"]
    ],

    color=[

        "#E48B35",

        "#7951BE",

        "#D64545"
    ]
)

axes[1].set_title(

    "Invalid Value Distribution"
)

axes[1].set_ylabel("Sample count")

fig2.tight_layout()

# ==================================================
# 20. FIGURE 3 - DUPLICATE GROUP SIZE
# ==================================================

fig3, ax = plt.subplots(

    figsize=(10, 6)
)

if not duplicate_counts.empty:

    size_distribution = (

        duplicate_counts

        .value_counts()

        .sort_index()
    )

    ax.bar(

        size_distribution.index.astype(str),

        size_distribution.values,

        color="#7951BE"
    )

    ax.set_xlabel(

        "Recordings per duplicate group"
    )

    ax.set_ylabel(

        "Number of groups"
    )

else:

    ax.text(

        0.5,

        0.5,

        "No exact duplicate groups",

        ha="center",

        va="center",

        transform=ax.transAxes
    )

ax.set_title(

    "Exact Duplicate Group Distribution"
)

ax.grid(

    True,

    axis="y",

    alpha=0.25
)

fig3.tight_layout()

# ==================================================
# 21. EXPORT DIAGNOSTIC TABLES
# ==================================================

tables = {

    "previous_validation.csv":

        pd.DataFrame(validation_rows),

    "recording_groups.csv":

        recordings,

    "duplicate_groups.csv":

        duplicate_group_df,

    "duplicate_id_rows.csv":

        id_duplicates,

    "duplicate_signal_rows.csv":

        duplicates,

    "unexpected_channel_counts.csv":

        unexpected_channels,

    "axis_problems.csv":

        axis_problems,

    "channel_quality_diagnostic.csv":

        channels,

    "quasi_constant_channels.csv":

        quasi_constant_rows,

    "all_invalid_channels.csv":

        all_invalid_rows,

    "long_dropout_channels.csv":

        long_gap_rows,

    "source_file_hashes.csv":

        file_hash_df,

    "duplicate_source_files.csv":

        file_duplicates,

    "metadata_fields.csv":

        metadata_fields_df,

    "metadata_candidates.csv":

        candidate_df
}

for name, table in tables.items():

    table.to_csv(

        EXPORT_DIR / name,

        index=False
    )

# ==================================================
# 22. EXPORT FIGURES
# ==================================================

figures = {

    "recording_diagnostic": fig1,

    "channel_quality": fig2,

    "duplicate_groups": fig3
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
# 23. DIAGNOSTIC VALIDATION
# ==================================================

checks = {

    "recording_inventory_consistent":

        bool(

            loaded

            == previous_audit["loaded_recordings"]
        ),

    "duplicate_count_consistent":

        bool(

            len(duplicates)

            == duplicate_counts.sum()
        ),

    "unique_signal_count_consistent":

        bool(

            loaded - n_redundant_copies

            == unique_signals
        ),

    "channel_quality_count_consistent":

        bool(

            quality_counts.sum()

            == len(channels)
        ),

    "sentinel_count_consistent":

        bool(

            invalid_summary["total_sentinel"]

            == previous_audit[
                "total_sentinel_values"
            ]
        ),

    "invalid_count_consistent":

        bool(

            invalid_summary["total_invalid"]

            == previous_audit[
                "total_invalid_values"
            ]
        )
}

# ==================================================
# 24. EXPORT DIAGNOSTIC SUMMARY
# ==================================================

report = {

    "dataset": "calibration",

    "source_audit": AUDIT_DIR.name,

    "expected_recordings":
        EXPECTED_RECORDINGS,

    "loaded_recordings":
        loaded,

    "unique_recording_ids":
        int(unique_ids),

    "unique_signal_hashes":
        int(unique_signals),

    "duplicate_rows":
        len(duplicates),

    "duplicate_groups":
        n_duplicate_groups,

    "redundant_copies":
        n_redundant_copies,

    "duplicate_id_rows":
        len(id_duplicates),

    "duplicate_source_file_rows":
        len(file_duplicates),

    "unexpected_channel_count_rows":
        len(unexpected_channels),

    "axis_problem_rows":
        len(axis_problems),

    "all_invalid_channel_pairs":
        len(all_invalid_rows),

    "quasi_constant_channel_pairs":
        int(constant_valid_mask.sum()),

    "long_dropout_channel_pairs":
        len(long_gap_rows),

    "invalid_summary":
        invalid_summary,

    "failed_previous_checks":
        failed_checks,

    "available_metadata_fields":
        dict(metadata_fields),

    "validation": checks,

    "metadata_verified": False,

    "ready_for_drift_fitting": False,

    "scientific_notes": [

        "No recordings were deleted.",

        "No chemical labels were inferred.",

        "No sampling frequencies were modified.",

        "Exact signal hashes are provisional "
        "duplicate group identifiers.",

        "Experiment group metadata must "
        "still be verified.",

        "Previous audit failures remain unresolved "
        "until their causes are investigated.",

        "Passing diagnostic consistency checks "
        "does not establish readiness for modeling."
    ]
}

with open(

    EXPORT_DIR / "diagnostic_summary.json",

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
# 25. FINAL STATUS
# ==================================================

print("\n" + "=" * 75)

print("CALIBRATION DIAGNOSTIC COMPLETED")

print("=" * 75)

print("Expected recordings:", EXPECTED_RECORDINGS)

print("Loaded recordings:", loaded)

print("Unique recording IDs:", unique_ids)

print("Unique signal hashes:", unique_signals)

print("Duplicate rows:", len(duplicates))

print("Duplicate groups:", n_duplicate_groups)

print("Redundant copies:", n_redundant_copies)

print("Duplicate TXT files:", len(file_duplicates))

print("Unexpected channel counts:", len(unexpected_channels))

print("Axis problems:", len(axis_problems))

print("All-invalid channels:", len(all_invalid_rows))

print(

    "Valid quasi-constant channels:",

    constant_valid_mask.sum()
)

print("\nFAILED PREVIOUS CHECKS:")

for name in failed_checks:

    print(" -", name)

print("\nDIAGNOSTIC VALIDATION:")

for name, passed in checks.items():

    print(

        name,

        "PASS" if passed else "FAIL"
    )

print(

    "\nDiagnostic validation:",

    sum(checks.values()),

    "/",

    len(checks)
)

print("Metadata verified: NO")

print("Ready for drift fitting: NO")

print("Export directory:", EXPORT_DIR)

if SHOW_PLOTS:

    plt.show()

else:

    plt.close("all")
