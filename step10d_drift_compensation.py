
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# ==================================================
# 01. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = ROOT / "exports" / "learning"

METADATA_FILE = (
    ROOT / "learning" / "calibration_metadata.csv"
)

MIN_GROUP_SIZE = 3
MIN_CALIBRATION_CONDITIONS = 3
MIN_FEATURES = 2

EPS = 1e-10
SHOW_PLOTS = True

METHODS = [
    "original",
    "additive",
    "ratio",
    "affine"
]

COLORS = {
    "original": "#647D96",
    "additive": "#0964EB",
    "ratio": "#199DE2",
    "affine": "#008A7D"
}


# ==================================================
# 02. LOAD PREVIOUS RESULTS
# ==================================================

def latest_file(pattern):

    files = sorted(EXPORT_ROOT.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"Required report not found: {pattern}"
        )

    return files[-1]


silhouette_path = latest_file(
    "10c_silhouette_*/silhouette_summary.json"
)

silhouette_report = json.loads(
    silhouette_path.read_text(encoding="utf-8")
)

if not all(
    silhouette_report["validation"].values()
):
    raise RuntimeError(
        "Step 10C validation is incomplete."
    )

FEATURE_DIR = (
    EXPORT_ROOT
    / silhouette_report["source_features"]
)

feature_report = json.loads(
    (
        FEATURE_DIR
        / "calibration_feature_audit.json"
    ).read_text(encoding="utf-8")
)

if feature_report.get("dataset") != "calibration":
    raise ValueError("Invalid dataset.")

if not all(
    feature_report["validation"].values()
):
    raise RuntimeError(
        "Step 10B validation is incomplete."
    )

if not feature_report.get(
    "role_schema_verified", False
):
    raise RuntimeError(
        "Channel roles must be verified."
    )

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        "Complete calibration_metadata.csv first."
    )


# ==================================================
# 03. LOAD DATA AND METADATA
# ==================================================

metadata = pd.read_csv(
    METADATA_FILE,
    dtype=str
).fillna("")

recordings = pd.read_csv(
    FEATURE_DIR / "recording_index.csv",
    dtype=str
).fillna("")

features = pd.read_csv(
    FEATURE_DIR / "feature_matrix_gas.csv"
)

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

for column in required:

    if column not in metadata:
        raise ValueError(
            f"Missing metadata: {column}"
        )

    metadata[column] = (
        metadata[column].str.strip()
    )

    if metadata[column].eq("").any():
        raise ValueError(
            f"Unverified metadata: {column}"
        )

for frame in [metadata, recordings, features]:

    if not frame["recording_uid"].is_unique:
        raise ValueError(
            "Recording UID must be unique."
        )

if set(metadata["recording_uid"]) != set(
    recordings["recording_uid"]
):
    raise ValueError(
        "Metadata and recording inventory mismatch."
    )

if set(metadata["recording_uid"]) != set(
    features["recording_uid"]
):
    raise ValueError(
        "Metadata and feature inventory mismatch."
    )


# ==================================================
# 04. VERIFY PROVENANCE
# ==================================================

left = metadata.set_index(
    "recording_uid"
).sort_index()

right = recordings.set_index(
    "recording_uid"
).sort_index()

for column in [
    "recording_id",
    "source_entry",
    "raw_sha256"
]:

    if not left[column].equals(right[column]):
        raise ValueError(
            f"Provenance mismatch: {column}"
        )

if set(metadata["batch"]) != {"1", "2"}:
    raise ValueError(
        "Both Batch 1 and Batch 2 are required."
    )

if set(metadata["partition"]) != {
    "calibration", "heldout"
}:
    raise ValueError(
        "Invalid calibration/heldout partition."
    )


# ==================================================
# 05. DATA LEAKAGE PREVENTION
# ==================================================

for column in [
    "raw_sha256",
    "experiment_group"
]:

    overlap = metadata.groupby(
        column
    )["partition"].nunique()

    if (overlap > 1).any():
        raise RuntimeError(
            f"Data leakage detected: {column}"
        )

conflicts = metadata.groupby(
    "raw_sha256"
)[
    ["batch", "chemical", "condition_id"]
].nunique()

if (conflicts > 1).any().any():
    raise RuntimeError(
        "Duplicate recordings have conflicting metadata."
    )

# One representative per identical recording.
metadata = metadata.drop_duplicates(
    "raw_sha256"
).copy()

data = metadata.merge(
    features,
    on="recording_uid",
    how="inner",
    validate="one_to_one"
)

cal = data[
    data["partition"] == "calibration"
].copy()

held = data[
    data["partition"] == "heldout"
].copy()

assert not set(cal["raw_sha256"]) & set(
    held["raw_sha256"]
)

assert not set(cal["experiment_group"]) & set(
    held["experiment_group"]
)


# ==================================================
# 06. SELECT COMPARABLE FEATURES
# ==================================================

# Use the feature list retained in Step 10C.
# Exclude observed-only and index-based features.

scaler_table = pd.read_csv(
    silhouette_path.parent / "scaler_parameters.csv"
)

columns = [
    column
    for column in scaler_table["feature"]
    if column in features.columns
    and not column.endswith("_observed_only")
    and "_sample_index" not in column
]

# Restrict compensation to amplitude features.
# Frequency, variance, energy and entropy are
# not assumed to obey an identical drift model.

allowed_features = {
    "mean",
    "median",
    "minimum",
    "maximum",
    "baseline_mean"
}

columns = [
    column
    for column in columns
    if column.rsplit("__", 1)[-1]
    in allowed_features
]

if len(columns) < MIN_FEATURES:
    raise RuntimeError(
        "Insufficient comparable amplitude features."
    )

# No global imputation.
# Missing rows are explicitly excluded.

def complete_rows(frame, columns):

    X = frame[columns].to_numpy(dtype=float)

    mask = np.isfinite(X).all(axis=1)

    return (
        frame.loc[mask].copy(),
        frame.loc[~mask].copy()
    )


cal, excluded_cal = complete_rows(cal, columns)
held, excluded_held = complete_rows(held, columns)

if min(len(cal), len(held)) < 3:
    raise RuntimeError(
        "Insufficient complete recordings."
    )


# ==================================================
# 07. MATCH BATCH CONDITIONS
# ==================================================

def matched_centroids(frame, columns):

    A = []
    B = []
    rows = []

    groups = frame.groupby(
        ["chemical", "condition_id"]
    )

    for (chemical, condition), group in groups:

        b1 = group[group["batch"] == "1"]
        b2 = group[group["batch"] == "2"]

        if min(len(b1), len(b2)) < MIN_GROUP_SIZE:
            continue

        # Average within experiment first to reduce
        # overweighting experiments with many recordings.

        g1 = b1.groupby(
            "experiment_group"
        )[columns].mean()

        g2 = b2.groupby(
            "experiment_group"
        )[columns].mean()

        if min(len(g1), len(g2)) < 2:
            continue

        A.append(
            g1.mean(axis=0).to_numpy(dtype=float)
        )

        B.append(
            g2.mean(axis=0).to_numpy(dtype=float)
        )

        rows.append({
            "chemical": chemical,
            "condition_id": condition,
            "batch1_n": len(b1),
            "batch2_n": len(b2),
            "batch1_groups": len(g1),
            "batch2_groups": len(g2)
        })

    return (
        np.asarray(A, dtype=float).reshape(-1, len(columns)),
        np.asarray(B, dtype=float).reshape(-1, len(columns)),
        pd.DataFrame(rows)
    )


A_cal, B_cal, cal_conditions = matched_centroids(
    cal, columns
)

if len(A_cal) < MIN_CALIBRATION_CONDITIONS:
    raise RuntimeError(
        "Insufficient matched calibration conditions."
    )

# Reference = Batch 1.
# Source to compensate = Batch 2.


# ==================================================
# 08. FIT COMPENSATION METHODS
# ==================================================

def fit_compensation(A, B, method):

    n_features = A.shape[1]

    gain = np.ones(n_features)
    offset = np.zeros(n_features)

    fallback = np.zeros(
        n_features,
        dtype=bool
    )

    if method == "original":
        return gain, offset, fallback

    if method == "additive":

        offset = np.mean(A - B, axis=0)

    elif method == "ratio":

        # Least-squares scale fitting through origin.

        denominator = np.sum(B ** 2, axis=0)

        valid = denominator > EPS

        gain[valid] = (
            np.sum(A[:, valid] * B[:, valid], axis=0)
            / denominator[valid]
        )

        invalid = (
            ~valid
            | ~np.isfinite(gain)
            | (gain <= 0)
        )

        gain[invalid] = 1.0
        fallback[invalid] = True

    elif method == "affine":

        for j in range(n_features):

            if np.std(B[:, j]) <= EPS:

                # Unidentifiable gain:
                # additive fallback.

                offset[j] = np.mean(
                    A[:, j] - B[:, j]
                )

                fallback[j] = True
                continue

            design = np.column_stack([
                B[:, j],
                np.ones(len(B))
            ])

            coef, _, _, _ = np.linalg.lstsq(
                design,
                A[:, j],
                rcond=None
            )

            a, b = coef

            if (
                not np.isfinite(a)
                or not np.isfinite(b)
                or a <= 0
            ):

                gain[j] = 1.0

                offset[j] = np.mean(
                    A[:, j] - B[:, j]
                )

                fallback[j] = True

            else:

                gain[j] = a
                offset[j] = b

    else:
        raise ValueError(method)

    return gain, offset, fallback


parameters = {}

for method in METHODS:

    parameters[method] = fit_compensation(
        A_cal,
        B_cal,
        method
    )


# ==================================================
# 09. STANDARDIZATION
# ==================================================

# Fit metric scaling only on reference Batch 1
# from the calibration partition.

reference_cal = cal[
    cal["batch"] == "1"
][columns].to_numpy(dtype=float)

reference_std = np.std(
    reference_cal,
    axis=0
)

valid_features = reference_std > EPS

if valid_features.sum() < MIN_FEATURES:
    raise RuntimeError(
        "Insufficient nonconstant reference features."
    )

scaler = StandardScaler()

scaler.fit(
    reference_cal[:, valid_features]
)


def standardized(X):

    return scaler.transform(
        X[:, valid_features]
    )


# ==================================================
# 10. DRIFT METRICS
# ==================================================

def evaluate(A, B, gain, offset):

    corrected = B * gain + offset

    A_std = standardized(A)
    B_std = standardized(corrected)

    error = A_std - B_std

    return {

        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),

        "mae": float(
            np.mean(np.abs(error))
        ),

        "mean_centroid_distance": float(
            np.mean(
                np.linalg.norm(
                    error,
                    axis=1
                )
            )
        )
    }


calibration_results = []

for method in METHODS:

    gain, offset, fallback = parameters[method]

    metrics = evaluate(
        A_cal,
        B_cal,
        gain,
        offset
    )

    calibration_results.append({

        "method": method,

        "partition": "calibration",

        "n_conditions": len(A_cal),

        "fallback_features": int(
            fallback.sum()
        ),

        **metrics
    })

calibration_df = pd.DataFrame(
    calibration_results
)

# Select the method before examining held-out results.

recommended = str(

    calibration_df.sort_values(
        ["rmse", "method"]
    ).iloc[0]["method"]
)


# ==================================================
# 11. HELD-OUT EVALUATION
# ==================================================

A_held, B_held, held_conditions = matched_centroids(
    held, columns
)

if len(A_held) == 0:
    raise RuntimeError(
        "No eligible matched held-out conditions."
    )

heldout_results = []

for method in METHODS:

    gain, offset, fallback = parameters[method]

    metrics = evaluate(
        A_held,
        B_held,
        gain,
        offset
    )

    heldout_results.append({

        "method": method,

        "partition": "heldout",

        "n_conditions": len(A_held),

        "fallback_features": int(
            fallback.sum()
        ),

        **metrics
    })

heldout_df = pd.DataFrame(
    heldout_results
)

metrics_df = pd.concat(
    [calibration_df, heldout_df],
    ignore_index=True
)

for partition in ["calibration", "heldout"]:

    mask = metrics_df["partition"] == partition

    baseline = metrics_df.loc[
        mask
        & (metrics_df["method"] == "original"),
        "rmse"
    ].iloc[0]

    if baseline > EPS:

        metrics_df.loc[
            mask,
            "rmse_reduction_pct"
        ] = 100 * (
            1 - metrics_df.loc[mask, "rmse"]
            / baseline
        )

    else:

        metrics_df.loc[
            mask,
            "rmse_reduction_pct"
        ] = np.nan


# ==================================================
# 12. APPLY COMPENSATION
# ==================================================

def transform_frame(frame, method):

    X = frame[columns].to_numpy(
        dtype=float,
        copy=True
    )

    gain, offset, _ = parameters[method]

    batch2 = (
        frame["batch"].to_numpy() == "2"
    )

    # Batch 1 remains unchanged.

    X[batch2] = (
        X[batch2] * gain + offset
    )

    return X


X_cal_original = transform_frame(
    cal,
    "original"
)

X_held_original = transform_frame(
    held,
    "original"
)

X_held_corrected = transform_frame(
    held,
    recommended
)


# ==================================================
# 13. SILHOUETTE BEFORE / AFTER
# ==================================================

silhouette_rows = []

for method in METHODS:

    X = standardized(
        transform_frame(held, method)
    )

    for (chemical, condition), group in held.groupby(
        ["chemical", "condition_id"]
    ):

        mask = (

            (held["chemical"] == chemical)

            & (held["condition_id"] == condition)

        ).to_numpy()

        labels = held.loc[
            mask,
            "batch"
        ].to_numpy()

        n1 = int(np.sum(labels == "1"))
        n2 = int(np.sum(labels == "2"))

        if min(n1, n2) < MIN_GROUP_SIZE:
            continue

        score = silhouette_score(
            X[mask],
            labels
        )

        silhouette_rows.append({

            "method": method,

            "chemical": chemical,

            "condition_id": condition,

            "batch1_n": n1,

            "batch2_n": n2,

            "silhouette": float(score)
        })

silhouette_df = pd.DataFrame(

    silhouette_rows,

    columns=[
        "method",
        "chemical",
        "condition_id",
        "batch1_n",
        "batch2_n",
        "silhouette"
    ]
)


# ==================================================
# 14. PCA BEFORE / AFTER
# ==================================================

pca = PCA(
    n_components=2,
    svd_solver="full"
)

# Same PCA coordinate system before and after.

pca.fit(
    standardized(X_cal_original)
)

P_before = pca.transform(
    standardized(X_held_original)
)

P_after = pca.transform(
    standardized(X_held_corrected)
)


# ==================================================
# 15. FIGURE 1 - PCA CROSS-BATCH
# ==================================================

fig1, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6),
    sharex=True,
    sharey=True
)

for ax, P, title in [

    (
        axes[0],
        P_before,
        "Before compensation"
    ),

    (
        axes[1],
        P_after,
        f"After compensation: {recommended}"
    )

]:

    for batch, color in [

        ("1", "#0964EB"),
        ("2", "#008A7D")

    ]:

        mask = (
            held["batch"].to_numpy()
            == batch
        )

        ax.scatter(

            P[mask, 0],

            P[mask, 1],

            color=color,

            label=f"Batch {batch}",

            alpha=0.75,

            s=25
        )

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    ax.grid(alpha=0.2)

fig1.suptitle(
    "HELD-OUT CROSS-BATCH DRIFT COMPENSATION"
)

fig1.tight_layout()


# ==================================================
# 16. FIGURE 2 - METRIC COMPARISON
# ==================================================

fig2, axes = plt.subplots(
    1,
    3,
    figsize=(16, 6)
)

for ax, metric in zip(

    axes,

    [
        "rmse",
        "mae",
        "mean_centroid_distance"
    ]

):

    values = heldout_df.set_index(
        "method"
    ).loc[METHODS, metric]

    ax.bar(

        METHODS,

        values,

        color=[
            COLORS[m]
            for m in METHODS
        ]
    )

    ax.set_title(
        metric.upper()
    )

    ax.tick_params(
        axis="x",
        labelrotation=30
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

fig2.suptitle(
    "HELD-OUT DRIFT COMPENSATION BENCHMARK"
)

fig2.tight_layout()


# ==================================================
# 17. FIGURE 3 - SILHOUETTE COMPARISON
# ==================================================

fig3, ax = plt.subplots(
    figsize=(10, 6)
)

if not silhouette_df.empty:

    means = silhouette_df.groupby(
        "method"
    )["silhouette"].mean()

    means = means.reindex(METHODS)

    ax.bar(

        METHODS,

        means,

        color=[
            COLORS[m]
            for m in METHODS
        ]
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_ylim(-1, 1)

else:

    ax.text(

        0.5,
        0.5,

        "No eligible silhouette groups",

        transform=ax.transAxes,

        ha="center"
    )

ax.set_title(
    "Mean Held-out Batch Silhouette"
)

ax.set_ylabel(
    "Silhouette coefficient"
)

ax.grid(
    axis="y",
    alpha=0.25
)

fig3.tight_layout()


# ==================================================
# 18. MATHEMATICAL VALIDATION
# ==================================================

test_B = np.array([

    [1., 2.],
    [2., 4.],
    [3., 6.],
    [4., 8.]

])

# Additive test.

test_A = test_B + 5

a, b, _ = fit_compensation(
    test_A,
    test_B,
    "additive"
)

test_additive = np.allclose(
    test_B * a + b,
    test_A
)

# Ratio test.

test_A = test_B * 2

a, b, _ = fit_compensation(
    test_A,
    test_B,
    "ratio"
)

test_ratio = np.allclose(
    test_B * a + b,
    test_A
)

# Affine test.

test_A = test_B * 2 + 5

a, b, _ = fit_compensation(
    test_A,
    test_B,
    "affine"
)

test_affine = np.allclose(
    test_B * a + b,
    test_A
)

batch1 = (
    held["batch"].to_numpy() == "1"
)

checks = {

    "additive_mathematical_identity":
        bool(test_additive),

    "ratio_mathematical_identity":
        bool(test_ratio),

    "affine_mathematical_identity":
        bool(test_affine),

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

    "calibration_conditions_available":
        bool(
            len(A_cal)
            >= MIN_CALIBRATION_CONDITIONS
        ),

    "heldout_conditions_available":
        bool(len(A_held) > 0),

    "batch1_unchanged":
        bool(np.array_equal(
            X_held_original[batch1],
            X_held_corrected[batch1]
        )),

    "corrected_features_finite":
        bool(
            np.isfinite(
                X_held_corrected
            ).all()
        ),

    "metric_scaler_reference_only":
        bool(
            np.all(
                scaler.n_samples_seen_
                == len(reference_cal)
            )
        ),

    "valid_silhouette_range":
        bool(
            not silhouette_df.empty
            and silhouette_df["silhouette"]
            .between(-1, 1).all()
        ),

    "all_methods_evaluated":
        bool(
            len(metrics_df)
            == 2 * len(METHODS)
        ),

    "positive_compensation_gains":
        bool(
            all(
                np.all(p[0] > 0)
                for p in parameters.values()
            )
        )
}


# ==================================================
# 19. EXPORT RESULTS
# ==================================================

EXPORT_DIR = EXPORT_ROOT / (

    "10d_drift_compensation_"

    + datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

metrics_df.to_csv(
    EXPORT_DIR / "drift_metrics.csv",
    index=False
)

silhouette_df.to_csv(
    EXPORT_DIR / "silhouette_comparison.csv",
    index=False
)

cal_conditions.to_csv(
    EXPORT_DIR / "calibration_conditions.csv",
    index=False
)

held_conditions.to_csv(
    EXPORT_DIR / "heldout_conditions.csv",
    index=False
)

parameter_rows = []

for method in METHODS:

    gain, offset, fallback = parameters[method]

    for j, name in enumerate(columns):

        parameter_rows.append({

            "method": method,

            "feature": name,

            "gain": float(gain[j]),

            "offset": float(offset[j]),

            "fallback": bool(fallback[j])
        })

pd.DataFrame(parameter_rows).to_csv(
    EXPORT_DIR / "compensation_parameters.csv",
    index=False
)

corrected_df = held[
    [
        "recording_uid",
        "batch",
        "chemical",
        "experiment_group",
        "condition_id"
    ]
].reset_index(drop=True)

corrected_df = pd.concat(

    [

        corrected_df,

        pd.DataFrame(
            X_held_corrected,
            columns=columns
        )

    ],

    axis=1
)

corrected_df.to_csv(
    EXPORT_DIR / "heldout_corrected_features.csv",
    index=False
)

pd.concat(

    [

        excluded_cal[
            ["recording_uid", "partition"]
        ],

        excluded_held[
            ["recording_uid", "partition"]
        ]

    ],

    ignore_index=True

).to_csv(

    EXPORT_DIR / "excluded_recordings.csv",

    index=False
)

for name, figure in [

    ("pca_before_after", fig1),

    ("drift_benchmark", fig2),

    ("silhouette_comparison", fig3)

]:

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
# 20. FINAL SUMMARY
# ==================================================

summary = {

    "dataset": "calibration",

    "stage": "feature_level_drift_compensation",

    "source_features": FEATURE_DIR.name,

    "source_silhouette":
        silhouette_path.parent.name,

    "recommended_method": recommended,

    "selection_basis": "calibration_rmse_only",

    "evaluation_basis": "heldout_conditions",

    "n_features": len(columns),

    "n_metric_features":
        int(valid_features.sum()),

    "calibration_rows": len(cal),

    "heldout_rows": len(held),

    "calibration_conditions": len(A_cal),

    "heldout_conditions": len(A_held),

    "excluded_calibration": len(excluded_cal),

    "excluded_heldout": len(excluded_held),

    "validation": checks,

    "raw_data_modified": False,

    "scientific_notes": [

        "Compensation is performed in feature space.",

        "Batch 1 is the reference.",

        "Fitting uses calibration data only.",

        "Held-out data is used only for evaluation.",

        "Method selection uses calibration RMSE.",

        "Missing rows are excluded and recorded.",

        "Reduced drift does not prove improved "
        "chemical discrimination."
    ]
}

with open(

    EXPORT_DIR / "drift_summary.json",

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
# 21. TERMINAL OUTPUT
# ==================================================

print("=" * 70)

print("MULTI SIGNAL LAB DATA V1")

print("STEP 10D - CROSS-BATCH DRIFT COMPENSATION")

print("=" * 70)

print("Calibration rows:", len(cal))

print("Held-out rows:", len(held))

print("Calibration conditions:", len(A_cal))

print("Held-out conditions:", len(A_held))

print("Retained features:", len(columns))

print("\nCOMPENSATION BENCHMARK")

print(
    metrics_df.round(6).to_string(index=False)
)

print("\nRecommended method:", recommended)

print(
    "Selection basis: CALIBRATION RMSE ONLY"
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

    print("SEMUA VALIDASI MATEMATIS PASS")

else:

    print("WARNING: VALIDATION INCOMPLETE")

if SHOW_PLOTS:

    plt.show()

else:

    plt.close("all")
