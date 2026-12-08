
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = ROOT / "exports" / "learning"

MIN_RECORDINGS = 3
MIN_GROUPS = 2

# ==================================================
# 01. LOAD STEP 10I
# ==================================================

files = sorted(
    EXPORT_ROOT.glob(
        "10i_metadata_finalization_*/"
        "metadata_partition_candidates.csv"
    )
)

if not files:
    raise FileNotFoundError("Run Step 10I first.")

data = pd.read_csv(
    files[-1],
    dtype=str,
    keep_default_na=False
)

required = [
    "recording_uid",
    "raw_sha256",
    "batch_candidate",
    "condition_candidate",
    "leakage_group",
    "partition_candidate",
    "full_dsp_eligible"
]

for column in required:
    if column not in data:
        raise ValueError(
            f"Missing column: {column}"
        )

assert data["recording_uid"].is_unique

data["full_dsp_eligible"] = (
    data["full_dsp_eligible"]
    .str.lower()
    .eq("true")
)

# Keep one representative per identical signal.

unique = data.drop_duplicates(
    subset="raw_sha256"
).copy()

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 10J - CROSS-BATCH ELIGIBILITY")
print("=" * 65)

print("Total recordings:", len(data))
print("Unique recordings:", len(unique))

# ==================================================
# 02. BATCH INVENTORY
# ==================================================

inventory = unique.groupby(
    "batch_candidate"
).agg(
    recordings=("recording_uid", "count"),
    full_dsp=("full_dsp_eligible", "sum"),
    independent_groups=("leakage_group", "nunique")
)

inventory["observed_only"] = (
    inventory["recordings"]
    - inventory["full_dsp"]
)

print("\nBATCH INVENTORY")
print(inventory.to_string())

# ==================================================
# 03. CONDITION ELIGIBILITY
# ==================================================

rows = []

for partition in [
    "all",
    "calibration",
    "heldout"
]:

    if partition == "all":
        frame = unique.copy()
    else:
        frame = unique.loc[
            unique["partition_candidate"]
            == partition
        ].copy()

    for condition, group in frame.groupby(
        "condition_candidate"
    ):

        b1 = group.loc[
            group["batch_candidate"] == "1"
        ]

        b2 = group.loc[
            group["batch_candidate"] == "2"
        ]

        d1 = b1.loc[
            b1["full_dsp_eligible"]
        ]

        d2 = b2.loc[
            b2["full_dsp_eligible"]
        ]

        n1 = len(b1)
        n2 = len(b2)

        f1 = len(d1)
        f2 = len(d2)

        g1 = b1["leakage_group"].nunique()
        g2 = b2["leakage_group"].nunique()

        fg1 = d1["leakage_group"].nunique()
        fg2 = d2["leakage_group"].nunique()

        observed_eligible = (
            min(n1, n2) >= MIN_RECORDINGS
        )

        full_dsp_eligible = (
            min(f1, f2) >= MIN_RECORDINGS
        )

        observed_drift_candidate = (
            observed_eligible
            and min(g1, g2) >= MIN_GROUPS
        )

        full_drift_eligible = (
            full_dsp_eligible
            and min(fg1, fg2) >= MIN_GROUPS
        )

        if min(n1, n2) == 0:
            reason = "MISSING_BATCH"

        elif not observed_eligible:
            reason = "INSUFFICIENT_RECORDINGS"

        elif not full_dsp_eligible:
            reason = "SAMPLING_AXIS_RESTRICTION"

        elif not full_drift_eligible:
            reason = "INSUFFICIENT_INDEPENDENT_GROUPS"

        else:
            reason = "ELIGIBLE"

        rows.append({
            "partition": partition,
            "condition": condition,
            "batch1_total": n1,
            "batch2_total": n2,
            "batch1_full_dsp": f1,
            "batch2_full_dsp": f2,
            "batch1_groups": g1,
            "batch2_groups": g2,
            "batch1_full_dsp_groups": fg1,
            "batch2_full_dsp_groups": fg2,
            "observed_eligible": observed_eligible,
            "full_dsp_eligible": full_dsp_eligible,
            "observed_drift_candidate":
                observed_drift_candidate,
            "full_drift_eligible":
                full_drift_eligible,
            "reason": reason
        })

diagnostic = pd.DataFrame(rows)

# ==================================================
# 04. SUMMARIZE BLOCKERS
# ==================================================

summary_rows = []

for partition in [
    "all",
    "calibration",
    "heldout"
]:

    d = diagnostic.loc[
        diagnostic["partition"] == partition
    ]

    summary_rows.append({
        "partition": partition,
        "total_conditions": len(d),
        "observed_candidates":
            int(d["observed_eligible"].sum()),
        "full_dsp_candidates":
            int(d["full_dsp_eligible"].sum()),
        "observed_drift_candidates":
            int(d["observed_drift_candidate"].sum()),
        "full_drift_candidates":
            int(d["full_drift_eligible"].sum())
    })

summary_df = pd.DataFrame(summary_rows)

print("\nCONDITION ELIGIBILITY")
print(summary_df.to_string(index=False))

print("\nBLOCKER DISTRIBUTION")

all_conditions = diagnostic.loc[
    diagnostic["partition"] == "all"
]

print(
    all_conditions["reason"]
    .value_counts()
    .to_string()
)

# ==================================================
# 05. VALIDATE PARTITION LEAKAGE
# ==================================================

checks = {
    "all_recordings_retained":
        len(data) == 419,

    "unique_recordings_expected":
        len(unique) == 350,

    "duplicate_hashes_disjoint":
        bool(
            data.groupby("raw_sha256")
            ["partition_candidate"]
            .nunique().le(1).all()
        ),

    "leakage_groups_disjoint":
        bool(
            data.groupby("leakage_group")
            ["partition_candidate"]
            .nunique().le(1).all()
        ),

    "both_batches_available":
        set(unique["batch_candidate"]) == {"1", "2"},

    "both_partitions_available":
        set(unique["partition_candidate"])
        == {"calibration", "heldout"}
}

# ==================================================
# 06. VISUALIZATION
# ==================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)

x = np.arange(len(summary_df))
width = 0.35

ax.bar(
    x - width / 2,
    summary_df["observed_candidates"],
    width,
    label="Observed statistics candidates",
    color="#0964EB"
)

ax.bar(
    x + width / 2,
    summary_df["full_dsp_candidates"],
    width,
    label="Full DSP candidates",
    color="#00A999"
)

ax.set_xticks(x)
ax.set_xticklabels(summary_df["partition"])
ax.set_ylabel("Matched conditions")
ax.set_title("Cross-Batch Analysis Eligibility")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

# ==================================================
# 07. EXPORT
# ==================================================

EXPORT_DIR = EXPORT_ROOT / (
    "10j_eligibility_diagnostic_"
    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

inventory.to_csv(
    EXPORT_DIR / "batch_inventory.csv"
)

diagnostic.to_csv(
    EXPORT_DIR / "condition_eligibility.csv",
    index=False
)

summary_df.to_csv(
    EXPORT_DIR / "eligibility_summary.csv",
    index=False
)

fig.savefig(
    EXPORT_DIR / "eligibility_comparison.png",
    dpi=300,
    facecolor="white"
)

fig.savefig(
    EXPORT_DIR / "eligibility_comparison.svg"
)

report = {
    "total_recordings": len(data),
    "unique_recordings": len(unique),
    "validation": checks,
    "eligibility": summary_rows,
    "blocker_distribution": {
        str(k): int(v)
        for k, v in all_conditions[
            "reason"
        ].value_counts().items()
    },
    "batch_verified": False,
    "channel_roles_verified": False,
    "ready_for_silhouette": False,
    "ready_for_drift": False
}

with open(
    EXPORT_DIR / "eligibility_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

# ==================================================
# 08. FINAL OUTPUT
# ==================================================

print("\nVALIDATION")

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

print("\nSTEP 10J COMPLETED")
print("Raw dataset: UNCHANGED")
print("Metadata status: CANDIDATE")
print("Export directory:", EXPORT_DIR)

plt.show()
