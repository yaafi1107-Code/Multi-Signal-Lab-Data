
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# ==================================================
# 01. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_ROOT = ROOT / "exports" / "learning"

RANDOM_STATE = 42

HELDOUT_RATIO = 0.30

MIN_GROUP_SIZE = 3

N_SPLIT_CANDIDATES = 300


# ==================================================
# 02. LOAD PREVIOUS REPORTS
# ==================================================

def latest_file(pattern):

    files = sorted(EXPORT_ROOT.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"Required report not found: {pattern}"
        )

    return files[-1]


metadata_path = latest_file(
    "10f_metadata_verification_*/"
    "verified_filename_metadata.csv"
)

sampling_path = latest_file(
    "10h_sampling_diagnostic_*/"
    "sampling_diagnostic.csv"
)

sampling_summary_path = (
    sampling_path.parent / "sampling_summary.json"
)

sampling_summary = json.loads(
    sampling_summary_path.read_text(
        encoding="utf-8"
    )
)

if not all(sampling_summary["validation"].values()):

    raise RuntimeError(
        "Step 10H validation incomplete."
    )

metadata = pd.read_csv(
    metadata_path,
    dtype=str,
    keep_default_na=False
)

sampling = pd.read_csv(sampling_path)

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 10I - METADATA FINALIZATION")
print("=" * 65)

print("Metadata rows:", len(metadata))
print("Sampling rows:", len(sampling))


# ==================================================
# 03. NORMALIZE SOURCE IDENTITY
# ==================================================

def normalize_path(value):

    return str(value).replace("\\", "/")


metadata["source_key"] = (
    metadata["source_entry"].map(normalize_path)
)

sampling["source_key"] = (
    sampling["recording"].map(normalize_path)
)

if not metadata["source_key"].is_unique:

    raise ValueError(
        "Duplicate metadata source paths."
    )

if not sampling["source_key"].is_unique:

    raise ValueError(
        "Duplicate sampling source paths."
    )

data = metadata.merge(

    sampling[
        [
            "source_key",
            "regular",
            "monotonic",
            "fs",
            "spectral_allowed",
            "status"
        ]
    ],

    on="source_key",

    how="left",

    validate="one_to_one",

    indicator=True
)

if not data["_merge"].eq("both").all():

    raise ValueError(
        "Metadata and sampling inventory mismatch."
    )

data = data.drop(columns="_merge")


# ==================================================
# 04. BUILD LEAKAGE-SAFE GROUP CANDIDATES
# ==================================================

# Connected components:
# Records sharing an identical signal hash OR
# experiment candidate must remain together.

parent = list(range(len(data)))


def find(i):

    while parent[i] != i:

        parent[i] = parent[parent[i]]

        i = parent[i]

    return i


def union(a, b):

    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra


for column in [

    "raw_sha256",

    "experiment_candidate"

]:

    if data[column].eq("").any():

        raise ValueError(
            f"Missing grouping information: {column}"
        )

    for _, group in data.groupby(column):

        indices = group.index.to_list()

        for index in indices[1:]:

            union(indices[0], index)


data["leakage_group"] = [

    f"GROUP_{find(i):04d}"

    for i in range(len(data))

]

print(
    "Leakage groups:",
    data["leakage_group"].nunique()
)


# ==================================================
# 05. IDENTIFY DSP ELIGIBILITY
# ==================================================

data["full_dsp_eligible"] = (

    data["spectral_allowed"]
    .astype(str)
    .str.lower()
    .eq("true")

)

data["processing_mode"] = np.where(

    data["full_dsp_eligible"],

    "FULL_DSP_CANDIDATE",

    "OBSERVED_ONLY_CANDIDATE"

)

print(
    "Full DSP candidates:",
    int(data["full_dsp_eligible"].sum())
)

print(
    "Observed-only candidates:",
    int((~data["full_dsp_eligible"]).sum())
)


# ==================================================
# 06. DEDUPLICATED SPLIT INVENTORY
# ==================================================

unique = data.drop_duplicates(

    subset="raw_sha256"

).copy()

groups = unique["leakage_group"].to_numpy()

if len(np.unique(groups)) < 2:

    raise RuntimeError(
        "Insufficient independent groups."
    )


# ==================================================
# 07. COUNT MATCHED CONDITIONS
# ==================================================

def matched_conditions(frame):

    eligible = frame.loc[
        frame["full_dsp_eligible"]
    ]

    result = []

    for condition, group in eligible.groupby(
        "condition_candidate"
    ):

        b1 = group.loc[
            group["batch_candidate"] == "1"
        ]

        b2 = group.loc[
            group["batch_candidate"] == "2"
        ]

        if min(len(b1), len(b2)) < MIN_GROUP_SIZE:
            continue

        g1 = b1["leakage_group"].nunique()

        g2 = b2["leakage_group"].nunique()

        result.append({

            "condition": condition,

            "batch1_n": len(b1),

            "batch2_n": len(b2),

            "batch1_groups": g1,

            "batch2_groups": g2,

            "drift_eligible":
                min(g1, g2) >= 2

        })

    return pd.DataFrame(

        result,

        columns=[
            "condition",
            "batch1_n",
            "batch2_n",
            "batch1_groups",
            "batch2_groups",
            "drift_eligible"
        ]
    )


# ==================================================
# 08. GROUP-AWARE PARTITION PLANNING
# ==================================================

splitter = GroupShuffleSplit(

    n_splits=N_SPLIT_CANDIDATES,

    test_size=HELDOUT_RATIO,

    random_state=RANDOM_STATE

)

best_score = None
best_train = None
best_test = None

# Select using group coverage and metadata only.
# Signal features and model performance are not used.

for train_idx, test_idx in splitter.split(

    unique,

    groups=groups

):

    train = unique.iloc[train_idx]

    test = unique.iloc[test_idx]

    if set(train["batch_candidate"]) != {"1", "2"}:

        continue

    if set(test["batch_candidate"]) != {"1", "2"}:

        continue

    train_conditions = matched_conditions(train)

    test_conditions = matched_conditions(test)

    n_train_drift = int(
        train_conditions["drift_eligible"].sum()
    )

    n_test_drift = int(
        test_conditions["drift_eligible"].sum()
    )

    enough_drift_conditions = (

        n_train_drift >= 3

        and n_test_drift >= 1

    )

    enough_silhouette_conditions = (

        len(train_conditions) > 0

        and len(test_conditions) > 0

    )

    actual_ratio = len(test) / len(unique)

    ratio_error = abs(

        actual_ratio - HELDOUT_RATIO

    )

    score = (

        int(enough_drift_conditions),

        int(enough_silhouette_conditions),

        min(n_train_drift, 3)
        + min(n_test_drift, 1),

        -ratio_error

    )

    if best_score is None or score > best_score:

        best_score = score

        best_train = train.copy()

        best_test = test.copy()


if best_train is None:

    raise RuntimeError(
        "No valid group-aware partition found."
    )


# ==================================================
# 09. ASSIGN PARTITIONS TO ALL RECORDINGS
# ==================================================

train_groups = set(
    best_train["leakage_group"]
)

test_groups = set(
    best_test["leakage_group"]
)

data["partition_candidate"] = np.where(

    data["leakage_group"].isin(train_groups),

    "calibration",

    "heldout"

)

train_conditions = matched_conditions(
    best_train
)

test_conditions = matched_conditions(
    best_test
)

train_conditions["partition"] = "calibration"

test_conditions["partition"] = "heldout"

conditions = pd.concat(

    [train_conditions, test_conditions],

    ignore_index=True

)


# ==================================================
# 10. VALIDATION
# ==================================================

checks = {

    "all_419_recordings_retained":
        len(data) == 419,

    "unique_recording_uid":
        bool(data["recording_uid"].is_unique),

    "all_source_paths_matched":
        len(data) == len(metadata),

    "duplicate_hashes_disjoint":
        bool(
            data.groupby("raw_sha256")
            ["partition_candidate"]
            .nunique().le(1).all()
        ),

    "experiment_candidates_disjoint":
        bool(
            data.groupby("experiment_candidate")
            ["partition_candidate"]
            .nunique().le(1).all()
        ),

    "leakage_groups_disjoint":
        not bool(train_groups & test_groups),

    "both_partitions_available":
        data["partition_candidate"].nunique() == 2,

    "all_groups_assigned":
        set(data["leakage_group"])
        == train_groups | test_groups,

    "calibration_conditions_available":
        len(train_conditions) > 0,

    "heldout_conditions_available":
        len(test_conditions) > 0,

    "drift_calibration_conditions_available":
        int(train_conditions["drift_eligible"].sum())
        >= 3,

    "drift_heldout_conditions_available":
        int(test_conditions["drift_eligible"].sum())
        >= 1

}


# ==================================================
# 11. EXPORT CANDIDATE METADATA
# ==================================================

EXPORT_DIR = EXPORT_ROOT / (

    "10i_metadata_finalization_"

    + datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

)

EXPORT_DIR.mkdir(

    parents=True,

    exist_ok=False

)

data.to_csv(

    EXPORT_DIR / "metadata_partition_candidates.csv",

    index=False

)

conditions.to_csv(

    EXPORT_DIR / "matched_conditions.csv",

    index=False

)

partition_summary = data.groupby(

    [
        "partition_candidate",
        "batch_candidate",
        "processing_mode"
    ]

).size().reset_index(

    name="recordings"

)

partition_summary.to_csv(

    EXPORT_DIR / "partition_summary.csv",

    index=False

)

# Prepare review template.
# Do not replace the existing verified metadata file.

review = data[

    [
        "recording_uid",
        "recording_id",
        "source_entry",
        "raw_sha256"
    ]

].copy()

review["batch"] = ""

review["chemical"] = data["chemical"]

review["experiment_group"] = ""

review["condition_id"] = ""

review["partition"] = ""

review["evidence"] = ""

review["candidate_batch"] = (
    data["batch_candidate"]
)

review["candidate_experiment_group"] = (
    data["leakage_group"]
)

review["candidate_condition_id"] = (
    data["condition_candidate"]
)

review["candidate_partition"] = (
    data["partition_candidate"]
)

review.to_csv(

    EXPORT_DIR / "calibration_metadata_review.csv",

    index=False

)


# ==================================================
# 12. EXPORT SUMMARY
# ==================================================

summary = {

    "total_recordings": len(data),

    "unique_recordings": len(unique),

    "leakage_groups":
        int(data["leakage_group"].nunique()),

    "calibration_unique_recordings":
        len(best_train),

    "heldout_unique_recordings":
        len(best_test),

    "calibration_matched_conditions":
        len(train_conditions),

    "heldout_matched_conditions":
        len(test_conditions),

    "full_dsp_candidates":
        int(data["full_dsp_eligible"].sum()),

    "validation": checks,

    "batch_verified": False,

    "experiment_groups_verified": False,

    "condition_verified": False,

    "channel_roles_verified": False,

    "ready_for_silhouette": False,

    "ready_for_drift": False

}

with open(

    EXPORT_DIR / "metadata_finalization.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(summary, file, indent=4)


# ==================================================
# 13. TERMINAL OUTPUT
# ==================================================

print("\nPARTITION DISTRIBUTION")

print(partition_summary.to_string(index=False))

print("\nMATCHED CONDITIONS")

print(conditions.to_string(index=False))

print("\nMATHEMATICAL VALIDATION")

for name, passed in checks.items():

    print(

        name,

        "PASS" if passed else "FAIL"

    )

print("\n" + "=" * 65)

print("STEP 10I COMPLETED")

print("=" * 65)

print("Total recordings:", len(data))

print("Unique recordings:", len(unique))

print("Calibration unique:", len(best_train))

print("Held-out unique:", len(best_test))

print("Calibration matched conditions:", len(train_conditions))

print("Held-out matched conditions:", len(test_conditions))

print("Validation:", sum(checks.values()), "/", len(checks))

print("Metadata status: CANDIDATE")

print("Ready for silhouette: NO")

print("Ready for drift: NO")

print("Export directory:", EXPORT_DIR)
