
from pathlib import Path
from datetime import datetime
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = ROOT / "exports" / "learning"

files = sorted(
    EXPORT_ROOT.glob(
        "10e_metadata_extraction_*/metadata_candidates.csv"
    )
)

if not files:
    raise FileNotFoundError("Run Step 10E first.")

data = pd.read_csv(
    files[-1],
    dtype=str,
    keep_default_na=False
)

pattern = re.compile(
    r"^(\d{8})[-_](.+?)[-_]"
    r"(\d+(?:\.\d+)?)[-_]?ppm[-_]"
    r"(\d+)\.txt$",
    re.IGNORECASE
)

chemical_labels = {
    "bingtong": 1,
    "jiaben": 2,
    "jiaquan": 3,
    "yisuanyizhi": 4,
    "yisuan": 5,
    "yichun": 6,
    "anqi": 7,
    "zhengjiwan": 8,
    "yiquan": 9,
    "zhengdingan": 10,
    "silvyixi": 11,
    "siqingfunan": 12,
    "ben": 13,
    "yibingcun": 14
}

batch_candidates = {
    "jiaozhun": "1",
    "jiaozhdf": "2"
}

rows = []

for _, row in data.iterrows():

    source = row["source_entry"].replace("\\", "/")

    path = Path(source)

    match = pattern.fullmatch(path.name)

    if not match:
        raise ValueError(
            f"Unknown filename: {path.name}"
        )

    date, chemical, ppm, repetition = match.groups()

    date = datetime.strptime(
        date, "%Y%m%d"
    ).strftime("%Y-%m-%d")

    chemical = chemical.lower()
    ppm = float(ppm)
    repetition = int(repetition)

    if chemical not in chemical_labels:
        raise ValueError(
            f"Unknown chemical: {chemical}"
        )

    folder = path.parent.name

    if folder not in batch_candidates:
        raise ValueError(
            f"Unknown directory: {folder}"
        )

    rows.append({
        "recording_uid": row["recording_uid"],
        "recording_id": row["recording_id"],
        "source_entry": row["source_entry"],
        "raw_sha256": row["raw_sha256"],
        "chemical": chemical,
        "chemical_label": chemical_labels[chemical],
        "concentration_ppm": ppm,
        "experiment_date": date,
        "repetition": repetition,
        "source_folder": folder,
        "batch_candidate": batch_candidates[folder],
        "condition_candidate": (
            f"{chemical}_{ppm:g}ppm"
        ),
        "experiment_candidate": (
            f"{folder}_{date}_{chemical}_{ppm:g}ppm"
        ),
        "batch_verified": False,
        "experiment_group_verified": False,
        "condition_verified": False,
        "partition": "",
        "evidence": (
            "Filename and Class_test.py getLabel; "
            "batch candidate based on chronology only"
        )
    })

result = pd.DataFrame(rows)

# Check exact duplicate signal hashes.

hash_counts = result["raw_sha256"].value_counts()

result["duplicate_count"] = (
    result["raw_sha256"].map(hash_counts)
)

result["is_duplicate"] = (
    result["duplicate_count"] > 1
)

conflicts = result.groupby("raw_sha256")[
    [
        "chemical",
        "concentration_ppm",
        "experiment_date",
        "source_folder"
    ]
].nunique()

has_conflicts = bool(
    (conflicts > 1).any().any()
)

checks = {
    "all_recordings_retained":
        len(result) == len(data),

    "all_419_filenames_parsed":
        len(result) == 419,

    "unique_recording_uid":
        bool(result["recording_uid"].is_unique),

    "all_14_chemical_labels":
        result["chemical_label"].nunique() == 14,

    "both_source_folders":
        result["source_folder"].nunique() == 2,

    "duplicate_metadata_consistent":
        not has_conflicts,

    "positive_concentrations":
        bool((result["concentration_ppm"] > 0).all())
}

EXPORT_DIR = EXPORT_ROOT / (
    "10f_metadata_verification_"
    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

EXPORT_DIR.mkdir(parents=True, exist_ok=False)

result.to_csv(
    EXPORT_DIR / "verified_filename_metadata.csv",
    index=False
)

result.loc[result["is_duplicate"]].to_csv(
    EXPORT_DIR / "duplicate_groups.csv",
    index=False
)

result.drop_duplicates(
    "raw_sha256"
).to_csv(
    EXPORT_DIR / "unique_recording_candidates.csv",
    index=False
)

summary = {
    "total_recordings": len(result),
    "parsed_recordings": len(result),
    "unique_signal_hashes": len(hash_counts),
    "redundant_copies": len(result) - len(hash_counts),
    "chemical_classes":
        int(result["chemical"].nunique()),
    "validation": checks,
    "batch_verified": False,
    "channel_roles_verified": False,
    "ready_for_drift": False
}

with open(
    EXPORT_DIR / "metadata_verification.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("=" * 65)
print("STEP 10F - METADATA VERIFICATION")
print("=" * 65)

print("Recordings:", len(result))
print("Parsed:", len(result))
print("Unique hashes:", len(hash_counts))
print("Redundant copies:", len(result) - len(hash_counts))

print("\nSOURCE FOLDERS")
print(result["source_folder"].value_counts())

print("\nVALIDATION")

for name, passed in checks.items():
    print(name, "PASS" if passed else "FAIL")

print("\nValidation:", sum(checks.values()), "/", len(checks))

print("Batch mapping: CANDIDATE")
print("Channel verification: PENDING")
print("Export directory:", EXPORT_DIR)
