
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    pairwise_distances
)

# ==================================================
# 01. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_ROOT = ROOT / "exports" / "learning"

METADATA_FILE = (
    ROOT / "learning" / "calibration_metadata.csv"
)

MIN_GROUP_SIZE = 3

MIN_FEATURES = 2

SHOW_PLOTS = True

# ==================================================
# 02. LOAD STEP 10B
# ==================================================

reports = sorted(
    EXPORT_ROOT.glob(
        "10b_calibration_features_*/"
        "calibration_feature_audit.json"
    )
)

if not reports:
    raise FileNotFoundError(
        "Run Step 10B first."
    )

REPORT_FILE = reports[-1]

FEATURE_DIR = REPORT_FILE.parent

report = json.loads(
    REPORT_FILE.read_text(encoding="utf-8")
)

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 10C - SILHOUETTE COEFFICIENT")
print("=" * 65)

print("Source:", FEATURE_DIR)

if report.get("dataset") != "calibration":
    raise ValueError("Invalid dataset.")

if not all(report["validation"].values()):
    raise RuntimeError(
        "Step 10B validation incomplete. "
        "Resolve failed checks first."
    )

recordings = pd.read_csv(
    FEATURE_DIR / "recording_index.csv",
    dtype=str
)

features = pd.read_csv(
    FEATURE_DIR / "feature_matrix_all.csv"
)

assert recordings["recording_uid"].is_unique
assert features["recording_uid"].is_unique

print("Recordings:", len(recordings))

# ==================================================
# 03. METADATA VERIFICATION TEMPLATE
# ==================================================

if not METADATA_FILE.exists():

    template = recordings[
        [
            "recording_uid",
            "recording_id",
            "source_entry",
            "raw_sha256"
        ]
    ].copy()

    template["batch"] = ""
    template["chemical"] = ""
    template["experiment_group"] = ""
    template["condition_id"] = ""
    template["partition"] = ""
    template["evidence"] = ""

    template.to_csv(
        METADATA_FILE,
        index=False
    )

    print("\nMETADATA TEMPLATE CREATED")
    print(METADATA_FILE)

    print(
        "Complete metadata using original "
        "dataset documentation."
    )

    print("Silhouette ranking: BLOCKED")
    print("Drift compensation: BLOCKED")

    raise SystemExit(0)

metadata = pd.read_csv(
    METADATA_FILE,
    dtype=str
).fillna("")

required = [
    "recording_uid",
    "recording_id",
    "source_entry",
    "raw_sha256",
    "batch",
    "chemical",
    "experiment_group",
    "condition_id",
    "partition",
    "evidence"
]

if not set(required).issubset(
    metadata.columns
):
    raise ValueError(
        "Metadata columns incomplete."
    )

for column in required:

    metadata[column] = (
        metadata[column].str.strip()
    )

    if metadata[column].eq("").any():

        raise ValueError(
            f"Unverified metadata: {column}"
        )

if not metadata["recording_uid"].is_unique:
    raise ValueError(
        "Duplicate metadata UID."
    )

if set(metadata["recording_uid"]) != set(
    recordings["recording_uid"]
):
    raise ValueError(
        "Metadata recording mismatch."
    )

if not set(metadata["batch"]).issubset(
    {"1", "2"}
):
    raise ValueError(
        "Batch must be 1 or 2."
    )

if set(metadata["partition"]) != {
    "calibration", "heldout"
}:
    raise ValueError(
        "Both partitions are required."
    )

# ==================================================
# 04. VERIFY SOURCE IDENTITY
# ==================================================

identity_columns = [
    "recording_id",
    "source_entry",
    "raw_sha256"
]

left = recordings.set_index(
    "recording_uid"
).sort_index()

right = metadata.set_index(
    "recording_uid"
).sort_index()

for column in identity_columns:

    if not left[column].equals(
        right[column]
    ):
        raise ValueError(
            f"Metadata identity mismatch: {column}"
        )

# ==================================================
# 05. ANTI-LEAKAGE GUARDS
# ==================================================

for column in [
    "raw_sha256",
    "experiment_group"
]:

    overlap = metadata.groupby(
        column
    )["partition"].nunique()

    if (overlap > 1).any():

        raise ValueError(
            f"Partition leakage detected: {column}"
        )

duplicate_conflicts = metadata.groupby(
    "raw_sha256"
)[
    ["batch", "chemical", "condition_id"]
].nunique()

if (duplicate_conflicts > 1).any().any():

    raise ValueError(
        "Identical recordings have conflicting labels. "
        "Review original metadata."
    )

# Keep one representative per exact duplicate.
# Original source and feature exports remain unchanged.

metadata = metadata.drop_duplicates(
    subset="raw_sha256"
).copy()

# ==================================================
# 06. VERIFY GAS CHANNEL ROLES
# ==================================================

if not report.get(
    "role_schema_verified",
    False
):

    raise RuntimeError(
        "Gas and environmental channel roles "
        "must be verified first."
    )

gas_file = (
    FEATURE_DIR / "feature_matrix_gas.csv"
)

if not gas_file.exists():

    raise FileNotFoundError(gas_file)

features = pd.read_csv(gas_file)

assert features["recording_uid"].is_unique

data = metadata.merge(
    features,
    on="recording_uid",
    how="inner",
    validate="one_to_one"
)

if len(data) != len(metadata):

    raise ValueError(
        "Feature and metadata join incomplete."
    )

# ==================================================
# 07. COMPARABLE FEATURE SELECTION
# ==================================================

# Only full-waveform features are considered.
# Observed-only statistics are not mixed with them.

candidate_columns = [

    column

    for column in features.columns

    if column != "recording_uid"

    and not column.endswith(
        "_observed_only"
    )

    and "_sample_index" not in column
]

cal = data[
    data["partition"] == "calibration"
].copy()

held = data[
    data["partition"] == "heldout"
].copy()

retained = []

for column in candidate_columns:

    values = pd.to_numeric(
        cal[column],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(values).all():
        continue

    if np.std(values) <= 1e-12:
        continue

    retained.append(column)

if len(retained) < MIN_FEATURES:

    raise ValueError(
        "Insufficient comparable features."
    )

# Fit preprocessing only on calibration data.

scaler = StandardScaler()

X_cal = scaler.fit_transform(
    cal[retained].to_numpy(dtype=float)
)

# ==================================================
# 08. HELD-OUT TRANSFORMATION
# ==================================================

held_matrix = held[
    retained
].to_numpy(dtype=float)

complete_mask = np.isfinite(
    held_matrix
).all(axis=1)

excluded_held = held.loc[
    ~complete_mask
].copy()

held = held.loc[
    complete_mask
].copy()

if len(held) < 3:

    raise ValueError(
        "Insufficient complete held-out recordings."
    )

X_held = scaler.transform(
    held[retained].to_numpy(dtype=float)
)

print("\nFEATURE AUDIT")
print("Unique recordings:", len(data))
print("Calibration rows:", len(cal))
print("Held-out rows:", len(held))
print("Excluded held-out:", len(excluded_held))
print("Retained features:", len(retained))

# ==================================================
# 09. MANUAL SILHOUETTE
# ==================================================

def manual_silhouette(X, labels):

    X = np.asarray(X, dtype=float)

    labels = np.asarray(labels)

    classes = np.unique(labels)

    if not 2 <= len(classes) < len(X):

        raise ValueError(
            "Invalid number of groups."
        )

    D = pairwise_distances(
        X,
        metric="euclidean"
    )

    result = np.zeros(len(X))

    for i in range(len(X)):

        same = labels == labels[i]

        same[i] = False

        if not same.any():

            result[i] = 0.0
            continue

        a = np.mean(
            D[i, same]
        )

        b = min(

            np.mean(
                D[i, labels == group]
            )

            for group in classes

            if group != labels[i]
        )

        denominator = max(a, b)

        result[i] = (

            (b - a) / denominator

            if denominator > 0
            else 0.0
        )

    return result

# ==================================================
# 10. SYNTHETIC MATHEMATICAL VALIDATION
# ==================================================

X_test = np.array([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [8.0, 8.0],
    [8.0, 9.0],
    [9.0, 8.0]
])

labels_test = np.array(
    [0, 0, 0, 1, 1, 1]
)

manual = manual_silhouette(
    X_test,
    labels_test
)

reference = silhouette_samples(
    X_test,
    labels_test
)

np.testing.assert_allclose(
    manual,
    reference,
    atol=1e-10
)

print(
    "\nManual vs sklearn: PASS"
)

# ==================================================
# 11. CHEMICAL SEPARABILITY PER BATCH
# ==================================================

def chemical_analysis(frame, X, partition):

    output = []

    for batch in ["1", "2"]:

        selected = (
            frame["batch"].to_numpy() == batch
        )

        labels = frame.loc[
            selected,
            "chemical"
        ].to_numpy()

        values = X[selected]

        counts = pd.Series(
            labels
        ).value_counts()

        valid = np.isin(
            labels,
            counts[
                counts >= MIN_GROUP_SIZE
            ].index
        )

        labels = labels[valid]

        values = values[valid]

        if not 2 <= len(
            np.unique(labels)
        ) < len(labels):

            continue

        scores = silhouette_samples(
            values,
            labels
        )

        for chemical in np.unique(labels):

            mask = labels == chemical

            output.append({

                "partition": partition,

                "batch": batch,

                "chemical": chemical,

                "n_recordings":
                    int(mask.sum()),

                "mean_silhouette":
                    float(scores[mask].mean())
            })

    return output


chemical_rows = (

    chemical_analysis(
        cal, X_cal, "calibration"
    )

    + chemical_analysis(
        held, X_held, "heldout"
    )
)

chemical_df = pd.DataFrame(
    chemical_rows,
    columns=[
        "partition",
        "batch",
        "chemical",
        "n_recordings",
        "mean_silhouette"
    ]
)

# ==================================================
# 12. CROSS-BATCH SILHOUETTE
# ==================================================

def cross_batch_analysis(
    frame,
    X,
    partition
):

    rows = []

    for chemical in sorted(
        frame["chemical"].unique()
    ):

        chemical_mask = (
            frame["chemical"] == chemical
        )

        conditions = frame.loc[
            chemical_mask,
            "condition_id"
        ].unique()

        for condition in conditions:

            mask = (

                chemical_mask

                & (
                    frame["condition_id"]
                    == condition
                )
            ).to_numpy()

            labels = frame.loc[
                mask,
                "batch"
            ].to_numpy()

            values = X[mask]

            n1 = int(
                np.sum(labels == "1")
            )

            n2 = int(
                np.sum(labels == "2")
            )

            if min(n1, n2) < MIN_GROUP_SIZE:
                continue

            scores = silhouette_samples(
                values,
                labels
            )

            manual_scores = (
                manual_silhouette(
                    values,
                    labels
                )
            )

            np.testing.assert_allclose(

                scores,
                manual_scores,

                atol=1e-9
            )

            rows.append({

                "partition": partition,

                "chemical": chemical,

                "condition_id": condition,

                "batch1_n": n1,

                "batch2_n": n2,

                "batch_silhouette":
                    float(scores.mean()),

                "absolute_batch_silhouette":
                    float(
                        abs(scores.mean())
                    )
            })

    return rows


batch_rows = (

    cross_batch_analysis(
        cal,
        X_cal,
        "calibration"
    )

    + cross_batch_analysis(
        held,
        X_held,
        "heldout"
    )
)

batch_df = pd.DataFrame(
    batch_rows,
    columns=[
        "partition",
        "chemical",
        "condition_id",
        "batch1_n",
        "batch2_n",
        "batch_silhouette",
        "absolute_batch_silhouette"
    ]
)

# ==================================================
# 13. EXPLORATORY CHEMICAL RANKING
# ==================================================

# Ranking is determined from calibration only.
# Held-out measurements are reported separately.

ranking = batch_df[
    batch_df["partition"] == "calibration"
].copy()

ranking = ranking.groupby(
    "chemical",
    as_index=False
).agg(

    mean_absolute_batch_silhouette=(
        "absolute_batch_silhouette",
        "mean"
    ),

    n_conditions=(
        "condition_id",
        "nunique"
    )
)

ranking = ranking.sort_values(
    "mean_absolute_batch_silhouette"
)

ranking["rank"] = np.arange(
    1,
    len(ranking) + 1
)

# ==================================================
# 14. PCA VISUALIZATION
# ==================================================

pca = PCA(
    n_components=2,
    svd_solver="full"
)

P_cal = pca.fit_transform(X_cal)

P_held = pca.transform(X_held)

fig1, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, frame, P, name in [

    (
        axes[0],
        cal,
        P_cal,
        "Calibration"
    ),

    (
        axes[1],
        held,
        P_held,
        "Held-out"
    )
]:

    for batch, color in [

        ("1", "#0964EB"),
        ("2", "#008A7D")
    ]:

        mask = (
            frame["batch"].to_numpy()
            == batch
        )

        ax.scatter(

            P[mask, 0],

            P[mask, 1],

            label=f"Batch {batch}",

            color=color,

            alpha=0.75
        )

    ax.set_title(name)

    ax.set_xlabel(
        f"PC1 "
        f"({pca.explained_variance_ratio_[0]*100:.2f}%)"
    )

    ax.set_ylabel(
        f"PC2 "
        f"({pca.explained_variance_ratio_[1]*100:.2f}%)"
    )

    ax.legend()
    ax.grid(alpha=0.2)

fig1.tight_layout()

# ==================================================
# 15. CHEMICAL RANKING PLOT
# ==================================================

fig2, ax = plt.subplots(
    figsize=(11, 7)
)

if not ranking.empty:

    plot_data = ranking.iloc[::-1]

    ax.barh(

        plot_data["chemical"],

        plot_data[
            "mean_absolute_batch_silhouette"
        ],

        color="#0964EB"
    )

    ax.set_xlim(0, 1)

else:

    ax.text(

        0.5,
        0.5,

        "Insufficient matched batch groups",

        ha="center",

        transform=ax.transAxes
    )

ax.set_title(
    "Exploratory Calibration Chemical Ranking"
)

ax.set_xlabel(
    "Mean absolute batch silhouette"
)

ax.grid(
    axis="x",
    alpha=0.25
)

fig2.tight_layout()

# ==================================================
# 16. VALIDATION
# ==================================================

checks = {

    "manual_matches_sklearn":
        bool(np.allclose(
            manual,
            reference
        )),

    "synthetic_score_range":
        bool(np.all(
            np.abs(manual) <= 1
        )),

    "duplicate_groups_disjoint":
        not bool(

            set(cal["raw_sha256"])

            & set(held["raw_sha256"])
        ),

    "experiment_groups_disjoint":
        not bool(

            set(cal["experiment_group"])

            & set(held["experiment_group"])
        ),

    "finite_calibration":
        bool(np.isfinite(X_cal).all()),

    "finite_heldout":
        bool(np.isfinite(X_held).all()),

    "scaler_fit_calibration_only":
        bool(np.all(
            scaler.n_samples_seen_
            == len(cal)
        )),

    "ranking_available":
        bool(not ranking.empty),

    "heldout_batch_evaluation_available":
        bool(
            (
                batch_df["partition"]
                == "heldout"
            ).any()
        )
}

# ==================================================
# 17. EXPORT
# ==================================================

EXPORT_DIR = EXPORT_ROOT / (

    "10c_silhouette_"

    + datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

chemical_df.to_csv(
    EXPORT_DIR / "chemical_silhouette.csv",
    index=False
)

batch_df.to_csv(
    EXPORT_DIR / "cross_batch_silhouette.csv",
    index=False
)

ranking.to_csv(
    EXPORT_DIR / "chemical_ranking.csv",
    index=False
)

excluded_held[
    ["recording_uid", "chemical", "batch"]
].to_csv(
    EXPORT_DIR / "excluded_heldout.csv",
    index=False
)

pd.DataFrame({

    "feature": retained,

    "calibration_mean": scaler.mean_,

    "calibration_scale": scaler.scale_

}).to_csv(
    EXPORT_DIR / "scaler_parameters.csv",
    index=False
)

for name, fig in [

    ("pca_cross_batch", fig1),

    ("chemical_ranking", fig2)
]:

    fig.savefig(

        EXPORT_DIR / f"{name}.png",

        dpi=300,

        facecolor="white"
    )

    fig.savefig(

        EXPORT_DIR / f"{name}.svg",

        facecolor="white"
    )

summary = {

    "dataset": "calibration",

    "source_features":
        FEATURE_DIR.name,

    "retained_features":
        len(retained),

    "calibration_rows":
        len(cal),

    "heldout_rows":
        len(held),

    "excluded_heldout_rows":
        len(excluded_held),

    "ranked_chemicals":
        len(ranking),

    "validation": checks,

    "ranking_type":
        "exploratory_batch_overlap",

    "ready_for_drift_fitting":
        False
}

with open(

    EXPORT_DIR / "silhouette_summary.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        summary,
        file,
        indent=4,
        allow_nan=False
    )

# ==================================================
# 18. FINAL RESULT
# ==================================================

print("\nCHEMICAL RANKING")
print("-" * 65)

print(
    ranking.to_string(index=False)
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

print("Export directory:", EXPORT_DIR)

if all(checks.values()):

    print(
        "SILHOUETTE VALIDATION PASS"
    )

else:

    print(
        "WARNING: VALIDATION INCOMPLETE"
    )

if SHOW_PLOTS:

    plt.show()

else:

    plt.close("all")
