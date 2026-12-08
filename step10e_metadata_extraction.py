
from pathlib import Path
from datetime import datetime
from collections import Counter
import json
import re

import pandas as pd


# ==================================================
# 01. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "Datasets"

METADATA_FILE = (
    ROOT / "learning" / "calibration_metadata.csv"
)

EXPORT_ROOT = ROOT / "exports" / "learning"

EXPORT_DIR = EXPORT_ROOT / (
    "10e_metadata_extraction_"
    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)


# ==================================================
# 02. FIND CALIBRATION DATASET
# ==================================================

roots = [

    p for p in DATA_ROOT.iterdir()

    if p.is_dir()

    and "calibration" in p.name.lower()

]

if len(roots) != 1:

    raise RuntimeError(
        f"Expected one Calibration folder, found {len(roots)}"
    )

CALIBRATION_ROOT = roots[0]

print("=" * 65)

print("STEP 10E - METADATA EXTRACTION")

print("=" * 65)

print("Dataset:", CALIBRATION_ROOT)


# ==================================================
# 03. LOAD EXISTING METADATA
# ==================================================

metadata = pd.read_csv(

    METADATA_FILE,

    dtype=str,

    keep_default_na=False

)

print("Total recordings:", len(metadata))

required = [

    "recording_uid",

    "recording_id",

    "source_entry",

    "raw_sha256"

]

for column in required:

    if column not in metadata.columns:

        raise ValueError(
            f"Missing column: {column}"
        )


# ==================================================
# 04. FILENAME PARSER
# ==================================================

pattern = re.compile(

    r"^(?P<date>\d{8})[-_]"
    r"(?P<chemical>.+?)[-_]"
    r"(?P<concentration>\d+(?:\.\d+)?)"
    r"ppm[-_]"
    r"(?P<repeat>\d+)\.txt$",

    re.IGNORECASE

)


def parse_filename(source):

    source = str(source).replace("\\", "/")

    filename = source.split("/")[-1]

    match = pattern.fullmatch(filename)

    result = {

        "filename": filename,

        "source_directory": source.rsplit("/", 1)[0],

        "experiment_date": "",

        "chemical_code": "",

        "concentration_ppm": None,

        "repetition": None,

        "condition_candidate": "",

        "experiment_candidate": "",

        "filename_verified": False,

        "parse_error": ""

    }

    if match is None:

        result["parse_error"] = (
            "Unknown filename format"
        )

        return result

    try:

        date = datetime.strptime(

            match.group("date"),

            "%Y%m%d"

        ).strftime("%Y-%m-%d")

        chemical = (
            match.group("chemical")
            .strip()
            .lower()
        )

        concentration = float(
            match.group("concentration")
        )

        repetition = int(
            match.group("repeat")
        )

        result.update({

            "experiment_date": date,

            "chemical_code": chemical,

            "concentration_ppm": concentration,

            "repetition": repetition,

            "condition_candidate":
                f"{chemical}_{concentration:g}ppm",

            "experiment_candidate":
                f"{date}_{chemical}_{concentration:g}ppm",

            "filename_verified": True

        })

    except ValueError as exc:

        result["parse_error"] = str(exc)

    return result


# ==================================================
# 05. EXTRACT METADATA
# ==================================================

rows = []

for _, row in metadata.iterrows():

    parsed = parse_filename(
        row["source_entry"]
    )

    rows.append(parsed)

parsed_df = pd.DataFrame(rows)

result = pd.concat(

    [

        metadata.reset_index(drop=True),

        parsed_df

    ],

    axis=1

)

# Do not infer batch or experiment groups.

result["batch_candidate"] = ""

result["batch_verified"] = False

result["experiment_group_verified"] = False

result["condition_verified"] = False

result["metadata_status"] = (

    "REQUIRES_DOCUMENTATION"

)


# ==================================================
# 06. DETECT DUPLICATES
# ==================================================

hash_valid = (

    result["raw_sha256"]
    .str.fullmatch(r"[a-fA-F0-9]{64}")
    .fillna(False)

)

hash_counts = (

    result.loc[hash_valid, "raw_sha256"]
    .value_counts()

)

result["duplicate_count"] = (

    result["raw_sha256"]
    .map(hash_counts)
    .fillna(0)
    .astype(int)

)

result["is_duplicate"] = (

    result["duplicate_count"] > 1

)

duplicates = result[

    result["is_duplicate"]

].copy()


# ==================================================
# 07. DIRECTORY INVENTORY
# ==================================================

directory_counts = (

    result["source_directory"]
    .value_counts()
    .rename_axis("directory")
    .reset_index(name="n_recordings")

)

print("\nDIRECTORY INVENTORY")

print(directory_counts.to_string(index=False))


# ==================================================
# 08. CHEMICAL INVENTORY
# ==================================================

valid = result[

    result["filename_verified"]

].copy()

chemical_counts = (

    valid.groupby("chemical_code")

    .agg(

        recordings=(
            "recording_uid",
            "count"
        ),

        concentrations=(
            "concentration_ppm",
            "nunique"
        ),

        dates=(
            "experiment_date",
            "nunique"
        )

    )

    .reset_index()

)

print("\nCHEMICAL INVENTORY")

print(chemical_counts.to_string(index=False))


# ==================================================
# 09. EXPERIMENT DATE INVENTORY
# ==================================================

date_counts = (

    valid["experiment_date"]

    .value_counts()

    .sort_index()

    .rename_axis("date")

    .reset_index(name="recordings")

)

print("\nEXPERIMENT DATES")

print(date_counts.to_string(index=False))


# ==================================================
# 10. CONDITION INVENTORY
# ==================================================

condition_counts = (

    valid.groupby(

        [

            "chemical_code",

            "concentration_ppm"

        ]

    )

    .size()

    .reset_index(name="recordings")

)

print("\nCHEMICAL CONDITIONS")

print(condition_counts.to_string(index=False))


# ==================================================
# 11. INSPECT ORIGINAL RESEARCH CODE
# ==================================================

source_files = sorted(

    CALIBRATION_ROOT.rglob("Class_test.py")

)

keywords = [

    "batch",

    "dataset",

    "jiaozh",

    "sensor",

    "channel",

    "silhouette",

    "5000",

    "39",

    "46",

    "ppm",

    "label",

    "class",

    "range("

]

evidence = []

for path in source_files:

    content = path.read_text(

        encoding="utf-8",

        errors="replace"

    )

    lines = content.splitlines()

    selected = set()

    for i, line in enumerate(lines):

        if any(

            word.lower() in line.lower()

            for word in keywords

        ):

            selected.update(

                range(

                    max(0, i - 2),

                    min(len(lines), i + 3)

                )

            )

    for i in sorted(selected):

        evidence.append({

            "source": str(
                path.relative_to(CALIBRATION_ROOT)
            ),

            "line_number": i + 1,

            "content": lines[i]

        })

evidence_df = pd.DataFrame(

    evidence,

    columns=[

        "source",

        "line_number",

        "content"

    ]

)


# ==================================================
# 12. EXPORT SOURCE EVIDENCE
# ==================================================

evidence_file = (

    EXPORT_DIR / "original_code_evidence.txt"

)

with evidence_file.open(

    "w",

    encoding="utf-8"

) as file:

    for path in source_files:

        file.write("\n" + "=" * 65 + "\n")

        file.write(str(path) + "\n")

        file.write("=" * 65 + "\n")

        content = path.read_text(

            encoding="utf-8",

            errors="replace"

        )

        for number, line in enumerate(

            content.splitlines(),

            start=1

        ):

            file.write(

                f"{number:04d}: {line}\n"

            )


# ==================================================
# 13. INSPECT RAW TXT FORMAT
# ==================================================

txt_files = sorted(

    CALIBRATION_ROOT.rglob("*.txt")

)

examples = [

    path for path in txt_files

    if pattern.fullmatch(path.name)

][:3]

with (

    EXPORT_DIR / "raw_format_examples.txt"

).open("w", encoding="utf-8") as file:

    for path in examples:

        file.write("\n" + "=" * 65 + "\n")

        file.write(str(path) + "\n")

        file.write("=" * 65 + "\n")

        with path.open(

            encoding="utf-8",

            errors="replace"

        ) as raw_file:

            for i, line in enumerate(raw_file):

                if i >= 12:

                    break

                file.write(line)


# ==================================================
# 14. MATHEMATICAL AND METADATA VALIDATION
# ==================================================

example = parse_filename(

    "20220414-bingtong-30ppm-1.txt"

)

checks = {

    "all_recordings_retained":

        len(result) == len(metadata),

    "unique_recording_uid":

        bool(result["recording_uid"].is_unique),

    "raw_hash_format_valid":

        bool(hash_valid.all()),

    "filename_parser":

        example["filename_verified"],

    "date_parser":

        example["experiment_date"] == "2022-04-14",

    "chemical_parser":

        example["chemical_code"] == "bingtong",

    "concentration_parser":

        example["concentration_ppm"] == 30,

    "repetition_parser":

        example["repetition"] == 1,

    "original_metadata_unchanged":

        metadata.equals(result[metadata.columns]),

    "all_filenames_parsed":

        bool(result["filename_verified"].all())

}


# ==================================================
# 15. EXPORT RESULTS
# ==================================================

result.to_csv(

    EXPORT_DIR / "metadata_candidates.csv",

    index=False

)

duplicates.to_csv(

    EXPORT_DIR / "duplicate_recordings.csv",

    index=False

)

directory_counts.to_csv(

    EXPORT_DIR / "directory_inventory.csv",

    index=False

)

chemical_counts.to_csv(

    EXPORT_DIR / "chemical_inventory.csv",

    index=False

)

date_counts.to_csv(

    EXPORT_DIR / "experiment_dates.csv",

    index=False

)

condition_counts.to_csv(

    EXPORT_DIR / "condition_inventory.csv",

    index=False

)

evidence_df.to_csv(

    EXPORT_DIR / "source_evidence.csv",

    index=False

)

result.loc[

    ~result["filename_verified"]

].to_csv(

    EXPORT_DIR / "unparsed_filenames.csv",

    index=False

)


# ==================================================
# 16. SUMMARY
# ==================================================

summary = {

    "total_recordings": len(result),

    "parsed_recordings": len(valid),

    "unparsed_recordings": len(result) - len(valid),

    "unique_chemical_codes":
        int(valid["chemical_code"].nunique()),

    "unique_experiment_dates":
        int(valid["experiment_date"].nunique()),

    "duplicate_recordings": len(duplicates),

    "source_code_files": len(source_files),

    "batch_verified": False,

    "channel_roles_verified": False,

    "ready_for_silhouette": False,

    "ready_for_drift": False,

    "validation": checks

}

with (

    EXPORT_DIR / "metadata_summary.json"

).open("w", encoding="utf-8") as file:

    json.dump(

        summary,

        file,

        indent=4

    )


# ==================================================
# 17. FINAL OUTPUT
# ==================================================

print("\nMATHEMATICAL VALIDATION")

for name, passed in checks.items():

    print(

        name,

        "PASS" if passed else "FAIL"

    )

print("\n" + "=" * 65)

print("METADATA EXTRACTION COMPLETED")

print("=" * 65)

print("Total recordings:", len(result))

print("Parsed recordings:", len(valid))

print("Unparsed recordings:", len(result) - len(valid))

print("Chemical codes:", valid["chemical_code"].nunique())

print("Duplicate recordings:", len(duplicates))

print("Original code files:", len(source_files))

print("Batch verification: PENDING")

print("Channel verification: PENDING")

print("Export directory:", EXPORT_DIR)

print(

    "Validation:",

    sum(checks.values()),

    "/",

    len(checks)

)
