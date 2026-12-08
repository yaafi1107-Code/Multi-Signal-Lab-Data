
from pathlib import Path
from datetime import datetime

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_ROOT = ROOT / "exports" / "learning"

MAX_MISSING_RATIO = 0.25

CONSTANT_TOL = 1e-10

TARGET_VARIANCE = 0.95

TOP_LOADINGS = 15

BIPLOT_FEATURES = 8

EPS = 1e-12

# None = automatically use latest Step 08 result.
# You can also specify a folder name manually.

FEATURE_RUN = None

# ==================================================
# 2. FIND STEP 08 RESULTS
# ==================================================

feature_runs = sorted([

    folder

    for folder in EXPORT_ROOT.glob(
        "08_feature_extraction_*"
    )

    if folder.is_dir()

    and (
        folder / "feature_matrix.csv"
    ).exists()

    and (
        folder / "feature_audit.json"
    ).exists()
])

if not feature_runs:

    raise FileNotFoundError(
        "Jalankan Step 08 terlebih dahulu."
    )

if FEATURE_RUN is None:

    FEATURE_DIR = feature_runs[-1]

else:

    FEATURE_DIR = EXPORT_ROOT / FEATURE_RUN

INPUT_FILE = (
    FEATURE_DIR / "feature_matrix.csv"
)

AUDIT_FILE = (
    FEATURE_DIR / "feature_audit.json"
)

with open(
    AUDIT_FILE,
    encoding="utf-8"
) as file:

    provenance = json.load(file)

if provenance["dataset"] != "beef":

    raise ValueError(
        "Script ini khusus dataset Beef."
    )

if not all(
    provenance["validation"].values()
):

    raise ValueError(
        "Validasi Step 08 belum seluruhnya PASS."
    )

# ==================================================
# 3. LOAD FEATURE MATRIX
# ==================================================

data = pd.read_csv(
    INPUT_FILE
)

if "recording_id" not in data.columns:

    raise ValueError(
        "Kolom recording_id tidak ditemukan."
    )

if data["recording_id"].duplicated().any():

    raise ValueError(
        "Recording ID tidak unik."
    )

recording_ids = (
    data["recording_id"]
    .astype(str)
    .to_numpy()
)

# Select feature columns only.
# Labels and targets are not included.

feature_columns = [

    column

    for column in data.columns

    if "__" in column

    and column.rsplit(
        "__", 1
    )[-1] in provenance["feature_names"]
]

if not feature_columns:

    raise ValueError(
        "Tidak ada kolom fitur yang valid."
    )

features = data[
    feature_columns
].apply(

    pd.to_numeric,

    errors="raise"
)

features = features.replace(

    [np.inf, -np.inf],

    np.nan
)

original_features = features.copy(
    deep=True
)

X_original = features.to_numpy(
    dtype=float
)

N, P = X_original.shape

if [N, P] != provenance[
    "feature_matrix_shape"
]:

    raise ValueError(
        "Dimensi matriks tidak sesuai audit."
    )

if N < 3:

    raise ValueError(
        "Minimal diperlukan tiga rekaman."
    )

print("=" * 70)

print("MULTI SIGNAL LAB DATA V1")

print("STEP 09 - PCA VISUALIZATION")

print("=" * 70)

print("Dataset:", provenance["dataset"])

print("Feature source:", FEATURE_DIR)

print("Original matrix:", X_original.shape)

print("Total values:", X_original.size)

print(
    "Missing values:",
    np.isnan(X_original).sum()
)

# ==================================================
# 4. INSPECT EXCLUDED CHANNELS
# ==================================================

CHANNEL_AUDIT_FILE = (
    FEATURE_DIR / "channel_audit.csv"
)

excluded_channels = pd.DataFrame()

if CHANNEL_AUDIT_FILE.exists():

    channel_audit = pd.read_csv(
        CHANNEL_AUDIT_FILE
    )

    if "status" in channel_audit.columns:

        excluded_channels = channel_audit[

            channel_audit["status"]
            == "EXCLUDED"

        ].copy()

        print("\nEXCLUDED CHANNEL AUDIT")

        print("-" * 70)

        available_columns = [

            column

            for column in [

                "recording_id",

                "channel_index",

                "sensor",

                "status",

                "error"

            ]

            if column in excluded_channels.columns
        ]

        if available_columns:

            print(

                excluded_channels[
                    available_columns
                ].to_string(index=False)
            )

# ==================================================
# 5. MISSING VALUE AUDIT
# ==================================================

missing_counts = features.isna().sum()

missing_ratios = features.isna().mean()

missing_audit = pd.DataFrame({

    "feature": features.columns,

    "n_missing": missing_counts.to_numpy(),

    "missing_ratio":
        missing_ratios.to_numpy(),

    "missing_pct":
        missing_ratios.to_numpy() * 100
})

recording_missing = pd.DataFrame({

    "recording_id": recording_ids,

    "n_missing":
        features.isna().sum(axis=1),

    "missing_pct":
        features.isna().mean(axis=1) * 100
})

# Remove columns containing too many missing values.

keep_missing = (

    (missing_ratios <= MAX_MISSING_RATIO)

    &

    (missing_ratios < 1)
)

dropped_missing = features.columns[

    ~keep_missing

].tolist()

features_screened = features.loc[

    :, keep_missing

].copy()

if features_screened.shape[1] < 2:

    raise ValueError(
        "Fitur tersisa terlalu sedikit."
    )

# Prevent records with no actual observed values
# from becoming entirely synthetic observations.

if features_screened.isna().all(axis=1).any():

    raise ValueError(
        "Ada rekaman tanpa fitur observasi "
        "setelah screening."
    )

print("\nMISSING VALUE SCREENING")

print("-" * 70)

print(

    "Dropped high-missing features:",

    len(dropped_missing)
)

print(

    "Remaining features:",

    features_screened.shape[1]
)

# ==================================================
# 6. MEDIAN IMPUTATION
# ==================================================

missing_mask = (
    features_screened.isna()
)

imputer = SimpleImputer(

    strategy="median"
)

X_imputed = imputer.fit_transform(

    features_screened
)

imputed_df = pd.DataFrame(

    X_imputed,

    columns=features_screened.columns
)

n_imputed = int(

    missing_mask.to_numpy().sum()
)

if not np.all(

    np.isfinite(X_imputed)
):

    raise ValueError(
        "Imputation belum menghasilkan "
        "matriks finite."
    )

print("\nMEDIAN IMPUTATION")

print("-" * 70)

print("Imputed values:", n_imputed)

# ==================================================
# 7. QUASI-CONSTANT FEATURE SCREENING
# ==================================================

std = np.std(

    X_imputed,

    axis=0
)

scale = np.maximum(

    np.max(

        np.abs(X_imputed),

        axis=0
    ),

    EPS
)

keep_variance = (

    std > CONSTANT_TOL * scale
)

dropped_constant = (

    imputed_df.columns[
        ~keep_variance
    ].tolist()
)

retained_features = (

    imputed_df.columns[
        keep_variance
    ].tolist()
)

X_ready = X_imputed[

    :, keep_variance
]

if X_ready.shape[1] < 2:

    raise ValueError(
        "Fitur nonkonstan terlalu sedikit."
    )

print("\nFEATURE VARIABILITY")

print("-" * 70)

print(

    "Dropped quasi-constant features:",

    len(dropped_constant)
)

print(

    "Retained features:",

    len(retained_features)
)

# ==================================================
# 8. FEATURE PROCESSING AUDIT
# ==================================================

median_map = dict(zip(

    features_screened.columns,

    imputer.statistics_
))

missing_audit["status"] = "RETAINED"

missing_audit.loc[

    missing_audit["feature"].isin(
        dropped_missing
    ),

    "status"

] = "DROPPED_HIGH_MISSING"

missing_audit.loc[

    missing_audit["feature"].isin(
        dropped_constant
    ),

    "status"

] = "DROPPED_QUASI_CONSTANT"

missing_audit["imputation_median"] = (

    missing_audit["feature"].map(
        median_map
    )
)

# ==================================================
# 9. STANDARD SCALER
# ==================================================

# Exploratory PCA only.
# Never reuse this fitted scaler for ML evaluation.

scaler = StandardScaler()

Z = scaler.fit_transform(

    X_ready
)

if not np.all(np.isfinite(Z)):

    raise ValueError(
        "Standardized matrix tidak finite."
    )

print("\nSTANDARDIZATION")

print("-" * 70)

print("Standardized matrix:", Z.shape)

print(

    "Maximum absolute column mean:",

    np.max(
        np.abs(np.mean(Z, axis=0))
    )
)

print(

    "Maximum variance error:",

    np.max(
        np.abs(
            np.var(Z, axis=0) - 1
        )
    )
)

# ==================================================
# 10. COVARIANCE MATRIX
# ==================================================

Z_centered = Z - np.mean(

    Z,

    axis=0
)

covariance = (

    Z_centered.T @ Z_centered

) / (N - 1)

# ==================================================
# 11. MANUAL PCA USING NUMPY SVD
# ==================================================

U, singular_values, Vt = np.linalg.svd(

    Z_centered,

    full_matrices=False
)

rank_tolerance = (

    max(Z_centered.shape)

    * np.finfo(float).eps

    * singular_values[0]
)

numerical_rank = int(

    np.sum(

        singular_values
        > rank_tolerance
    )
)

if numerical_rank < 2:

    raise ValueError(
        "Rank data kurang dari dua. "
        "Scatter PC1-PC2 tidak valid."
    )

manual_eigenvalues = (

    singular_values ** 2

) / (N - 1)

manual_scores = (

    U * singular_values
)

# ==================================================
# 12. PCA USING SCIKIT-LEARN
# ==================================================

pca = PCA(

    n_components=numerical_rank,

    svd_solver="full"
)

scores = pca.fit_transform(Z)

components = pca.components_

explained_variance = (

    pca.explained_variance_
)

explained_ratio = (

    pca.explained_variance_ratio_
)

cumulative_ratio = np.cumsum(

    explained_ratio
)

K = len(explained_ratio)

pc_names = [

    f"PC{i + 1}"

    for i in range(K)
]

required_components = min(

    K,

    int(

        np.searchsorted(

            cumulative_ratio,

            TARGET_VARIANCE
        ) + 1
    )
)

print("\nPCA INFORMATION")

print("-" * 70)

print("Numerical rank:", numerical_rank)

print("Available components:", K)

print(

    "Components for 95% variance:",

    required_components
)

print(

    "PC1 explained variance (%):",

    explained_ratio[0] * 100
)

print(

    "PC2 explained variance (%):",

    explained_ratio[1] * 100
)

print(

    "PC1 + PC2 (%):",

    np.sum(explained_ratio[:2]) * 100
)

# ==================================================
# 13. EXPLAINED VARIANCE TABLE
# ==================================================

variance_df = pd.DataFrame({

    "component": pc_names,

    "eigenvalue":
        explained_variance,

    "explained_variance_ratio":
        explained_ratio,

    "explained_variance_pct":
        explained_ratio * 100,

    "cumulative_variance_pct":
        cumulative_ratio * 100
})

print("\nEXPLAINED VARIANCE")

print("-" * 70)

print(

    variance_df.round(6)
    .to_string(index=False)
)

# ==================================================
# 14. PCA SCORES
# ==================================================

scores_df = pd.DataFrame(

    scores,

    columns=pc_names
)

scores_df.insert(

    0,

    "recording_id",

    recording_ids
)

# ==================================================
# 15. PCA LOADINGS
# ==================================================

# Eigenvector coefficients.

components_df = pd.DataFrame(

    components.T,

    index=retained_features,

    columns=pc_names
)

# Covariance loadings:
# eigenvectors multiplied by sqrt(eigenvalue).

loadings = (

    components.T

    * np.sqrt(explained_variance)
)

loadings_df = pd.DataFrame(

    loadings,

    index=retained_features,

    columns=pc_names
)

# Correlations of standardized features with PCs.
# StandardScaler uses population variance,
# therefore use actual sample standard deviations.

sample_std = np.std(

    Z,

    axis=0,

    ddof=1
)

correlation_loadings = (

    loadings / sample_std[:, None]
)

correlation_df = pd.DataFrame(

    correlation_loadings,

    index=retained_features,

    columns=pc_names
)

top_pc1 = (

    components_df["PC1"]

    .abs()

    .nlargest(TOP_LOADINGS)

    .index
)

top_pc2 = (

    components_df["PC2"]

    .abs()

    .nlargest(TOP_LOADINGS)

    .index
)

print("\nTOP PC1 FEATURES")

print(

    components_df.loc[
        top_pc1, ["PC1"]
    ].round(6).to_string()
)

print("\nTOP PC2 FEATURES")

print(

    components_df.loc[
        top_pc2, ["PC2"]
    ].round(6).to_string()
)

# ==================================================
# 16. RECONSTRUCTION ERROR
# ==================================================

reconstruction_rows = []

reconstructions = {}

for k in range(1, K + 1):

    Z_reconstructed = (

        scores[:, :k]

        @ components[:k, :]

        + pca.mean_
    )

    residual = Z - Z_reconstructed

    mse = float(

        np.mean(residual ** 2)
    )

    rmse = float(

        np.sqrt(mse)
    )

    reconstruction_rows.append({

        "n_components": k,

        "explained_variance_pct":

            float(
                cumulative_ratio[k - 1] * 100
            ),

        "mse": mse,

        "rmse": rmse
    })

    reconstructions[k] = (

        Z_reconstructed
    )

reconstruction_df = pd.DataFrame(

    reconstruction_rows
)

print("\nRECONSTRUCTION ERROR")

print("-" * 70)

print(

    reconstruction_df.round(8)
    .to_string(index=False)
)

# ==================================================
# 17. MANUAL EIGENVALUE VERIFICATION
# ==================================================

# Covariance matrix eigenvalues.
# Used for mathematical verification only.

eigenvalues_cov = np.linalg.eigvalsh(

    covariance
)[::-1]

# ==================================================
# 18. MATHEMATICAL VALIDATION
# ==================================================

# Individual PCA signs may differ between solvers.
# Comparing Gram matrices avoids sign ambiguity
# and basis rotations within degenerate subspaces.

manual_gram = (

    manual_scores[:, :K]

    @ manual_scores[:, :K].T
)

sklearn_gram = (

    scores @ scores.T
)

# Verify original observed values remain unchanged
# during median imputation.

observed_mask = (

    ~missing_mask.to_numpy()
)

observed_unchanged = np.allclose(

    X_imputed[observed_mask],

    features_screened.to_numpy()[
        observed_mask
    ]
)

# Expected total sample variance after scaling.

expected_total_variance = (

    Z.shape[1] * N / (N - 1)
)

checks = {

    "original_matrix_unchanged":

        bool(
            original_features.equals(
                features
            )
        ),

    "recording_count_preserved":

        bool(
            Z.shape[0] == N
        ),

    "observed_values_preserved":

        bool(observed_unchanged),

    "imputed_matrix_finite":

        bool(
            np.all(np.isfinite(X_imputed))
        ),

    "standardized_matrix_finite":

        bool(
            np.all(np.isfinite(Z))
        ),

    "standardized_mean_zero":

        bool(

            np.allclose(

                np.mean(Z, axis=0),

                0,

                atol=1e-8
            )
        ),

    "standardized_variance_one":

        bool(

            np.allclose(

                np.var(Z, axis=0),

                1,

                atol=1e-8
            )
        ),

    "covariance_symmetric":

        bool(

            np.allclose(

                covariance,

                covariance.T
            )
        ),

    "covariance_trace_valid":

        bool(

            np.isclose(

                np.trace(covariance),

                expected_total_variance
            )
        ),

    "pca_rank_bound":

        bool(

            K <= min(

                N - 1,

                Z.shape[1]
            )
        ),

    "svd_eigenvalues_match":

        bool(

            np.allclose(

                manual_eigenvalues[:K],

                explained_variance,

                rtol=1e-7,

                atol=1e-8
            )
        ),

    "covariance_eigenvalues_match":

        bool(

            np.allclose(

                eigenvalues_cov[:K],

                explained_variance,

                rtol=1e-7,

                atol=1e-8
            )
        ),

    "pca_scores_subspace_match":

        bool(

            np.allclose(

                manual_gram,

                sklearn_gram,

                rtol=1e-7,

                atol=1e-8
            )
        ),

    "components_orthonormal":

        bool(

            np.allclose(

                components @ components.T,

                np.eye(K),

                atol=1e-8
            )
        ),

    "explained_variance_sum":

        bool(

            np.isclose(

                np.sum(explained_ratio),

                1,

                atol=1e-8
            )
        ),

    "variance_sorted":

        bool(

            np.all(

                np.diff(explained_variance)

                <= 1e-10
            )
        ),

    "reconstruction_error_decreasing":

        bool(

            np.all(

                np.diff(
                    reconstruction_df["mse"]
                )

                <= 1e-10
            )
        ),

    "full_rank_reconstruction":

        bool(

            np.allclose(

                reconstructions[K],

                Z,

                atol=1e-8
            )
        ),

    "correlation_loadings_bounded":

        bool(

            np.all(

                np.abs(correlation_loadings)

                <= 1 + 1e-8
            )
        )
}

print("\nMATHEMATICAL VALIDATION")

print("-" * 70)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==================================================
# 19. CREATE UNIQUE EXPORT DIRECTORY
# ==================================================

run_id = datetime.now().strftime(

    "%Y%m%d_%H%M%S_%f"
)

EXPORT_DIR = (

    EXPORT_ROOT

    / f"09_pca_{run_id}"
)

EXPORT_DIR.mkdir(

    parents=True,

    exist_ok=False
)

# ==================================================
# 20. FIGURE 1 - MISSING DATA AUDIT
# ==================================================

fig1, axes = plt.subplots(

    2,

    2,

    figsize=(15, 10)
)

axes = axes.ravel()

# Missing data map

mesh = axes[0].imshow(

    np.isnan(X_original),

    aspect="auto",

    cmap="Oranges",

    vmin=0,

    vmax=1,

    interpolation="nearest"
)

axes[0].set_title(

    "1. Original Missing Value Map"
)

axes[0].set_xlabel("Feature index")

axes[0].set_ylabel("Recording index")

fig1.colorbar(

    mesh,

    ax=axes[0],

    ticks=[0, 1],

    label="0: observed / 1: missing"
)

# Missing percentage by recording

axes[1].bar(

    np.arange(N),

    recording_missing["missing_pct"],

    color="#E48B35"
)

axes[1].set_title(

    "2. Missing Values by Recording"
)

axes[1].set_xlabel("Recording index")

axes[1].set_ylabel("Missing (%)")

# Feature screening

axes[2].bar(

    [

        "Original",

        "After missing\nscreening",

        "Retained"

    ],

    [

        P,

        features_screened.shape[1],

        Z.shape[1]

    ],

    color=[

        "#647D96",

        "#199DE2",

        "#008A7D"
    ]
)

axes[2].set_title(

    "3. Feature Screening"
)

axes[2].set_ylabel("Feature count")

# Standardized feature matrix

mesh = axes[3].imshow(

    Z,

    aspect="auto",

    cmap="viridis",

    interpolation="nearest"
)

axes[3].set_title(

    "4. Standardized Feature Matrix"
)

axes[3].set_xlabel("Retained feature index")

axes[3].set_ylabel("Recording index")

fig1.colorbar(

    mesh,

    ax=axes[3],

    label="Z-score"
)

fig1.suptitle(

    "PCA DATA PREPARATION",

    fontsize=16,

    fontweight="bold"
)

fig1.tight_layout(

    rect=[0, 0, 1, 0.95]
)

# ==================================================
# 21. FIGURE 2 - SCREE PLOT
# ==================================================

fig2, axes = plt.subplots(

    1,

    2,

    figsize=(14, 6)
)

positions = np.arange(

    1,

    K + 1
)

axes[0].bar(

    positions,

    explained_ratio * 100,

    color="#0964EB"
)

axes[0].plot(

    positions,

    explained_ratio * 100,

    color="#7951BE",

    marker="o"
)

axes[0].set_title(

    "Explained Variance - Scree Plot"
)

axes[0].set_xlabel(

    "Principal component"
)

axes[0].set_ylabel(

    "Explained variance (%)"
)

axes[0].set_xticks(positions)

axes[1].plot(

    positions,

    cumulative_ratio * 100,

    color="#008A7D",

    marker="o"
)

axes[1].axhline(

    TARGET_VARIANCE * 100,

    color="#E48B35",

    linestyle="--",

    label="Target variance"
)

axes[1].axvline(

    required_components,

    color="#7951BE",

    linestyle="--",

    label=f"{required_components} components"
)

axes[1].set_title(

    "Cumulative Explained Variance"
)

axes[1].set_xlabel(

    "Number of components"
)

axes[1].set_ylabel(

    "Cumulative variance (%)"
)

axes[1].set_xticks(positions)

axes[1].set_ylim(0, 105)

axes[1].legend()

for ax in axes:

    ax.grid(True, alpha=0.25)

fig2.tight_layout()

# ==================================================
# 22. FIGURE 3 - PCA SCORE PLOT 2D
# ==================================================

fig3, ax = plt.subplots(

    figsize=(10, 8)
)

ax.scatter(

    scores[:, 0],

    scores[:, 1],

    color="#0964EB",

    s=85,

    edgecolors="white",

    linewidths=1
)

# Use numeric recording identifiers for readability.
# Mapping is exported separately.

for i in range(N):

    ax.annotate(

        f"R{i + 1:02d}",

        (

            scores[i, 0],

            scores[i, 1]
        ),

        xytext=(5, 5),

        textcoords="offset points",

        fontsize=9
    )

ax.axhline(

    0,

    color="gray",

    linestyle="--",

    linewidth=0.8
)

ax.axvline(

    0,

    color="gray",

    linestyle="--",

    linewidth=0.8
)

ax.set_xlabel(

    f"PC1 ({explained_ratio[0] * 100:.2f}%)"
)

ax.set_ylabel(

    f"PC2 ({explained_ratio[1] * 100:.2f}%)"
)

ax.set_title(

    "PCA SCORE PLOT - BEEF DATASET\n"

    "Exploratory analysis, no class labels"
)

ax.grid(True, alpha=0.25)

fig3.tight_layout()

# ==================================================
# 23. FIGURE 4 - PCA SCORE PLOT 3D
# ==================================================

fig4 = plt.figure(

    figsize=(10, 8)
)

if K >= 3:

    ax = fig4.add_subplot(

        111,

        projection="3d"
    )

    ax.scatter(

        scores[:, 0],

        scores[:, 1],

        scores[:, 2],

        color="#0964EB",

        s=75
    )

    for i in range(N):

        ax.text(

            scores[i, 0],

            scores[i, 1],

            scores[i, 2],

            f"R{i + 1:02d}",

            fontsize=8
        )

    ax.set_xlabel(

        f"PC1 ({explained_ratio[0] * 100:.2f}%)"
    )

    ax.set_ylabel(

        f"PC2 ({explained_ratio[1] * 100:.2f}%)"
    )

    ax.set_zlabel(

        f"PC3 ({explained_ratio[2] * 100:.2f}%)"
    )

    ax.set_title(

        "3D PCA SCORE VISUALIZATION"
    )

else:

    ax = fig4.add_subplot(111)

    ax.axis("off")

    ax.text(

        0.5, 0.5,

        "PC3 unavailable: rank < 3",

        ha="center",

        va="center",

        transform=ax.transAxes
    )

fig4.tight_layout()

# ==================================================
# 24. FIGURE 5 - TOP FEATURE LOADINGS
# ==================================================

fig5, axes = plt.subplots(

    1,

    2,

    figsize=(17, 8)
)

for ax, pc, top in [

    (axes[0], "PC1", top_pc1),

    (axes[1], "PC2", top_pc2)

]:

    values = correlation_df.loc[

        top,

        pc
    ]

    values = values.sort_values()

    colors = [

        "#0964EB"

        if value >= 0

        else "#E48B35"

        for value in values
    ]

    ax.barh(

        values.index,

        values.to_numpy(),

        color=colors
    )

    ax.axvline(

        0,

        color="gray",

        linewidth=0.8
    )

    ax.set_xlim(-1.05, 1.05)

    ax.set_title(

        f"Top {pc} Correlation Loadings"
    )

    ax.set_xlabel(

        "Feature-PC correlation"
    )

    ax.tick_params(

        axis="y",

        labelsize=8
    )

    ax.grid(

        True,

        axis="x",

        alpha=0.25
    )

fig5.tight_layout()

# ==================================================
# 25. FIGURE 6 - PCA BIPLOT
# ==================================================

fig6, ax = plt.subplots(

    figsize=(12, 9)
)

ax.scatter(

    scores[:, 0],

    scores[:, 1],

    color="#0964EB",

    s=65,

    alpha=0.8
)

for i in range(N):

    ax.annotate(

        f"R{i + 1:02d}",

        (

            scores[i, 0],

            scores[i, 1]
        ),

        xytext=(4, 4),

        textcoords="offset points",

        fontsize=8
    )

# Select features strongly represented
# in the first two components.

representation = np.sum(

    correlation_loadings[:, :2] ** 2,

    axis=1
)

top_indices = np.argsort(

    representation

)[::-1][:BIPLOT_FEATURES]

# One common visualization scale for all arrows.

score_extent = max(

    float(
        np.max(
            np.abs(scores[:, :2])
        )
    ),

    EPS
)

arrow_scale = 0.75 * score_extent

biplot_rows = []

for i in top_indices:

    vx = (

        correlation_loadings[i, 0]

        * arrow_scale
    )

    vy = (

        correlation_loadings[i, 1]

        * arrow_scale
    )

    ax.annotate(

        "",

        xy=(vx, vy),

        xytext=(0, 0),

        arrowprops={

            "arrowstyle": "->",

            "color": "#E48B35",

            "lw": 1.5
        }
    )

    ax.text(

        vx * 1.05,

        vy * 1.05,

        retained_features[i],

        color="#7951BE",

        fontsize=8
    )

    biplot_rows.append({

        "feature":

            retained_features[i],

        "pc1_correlation":

            float(
                correlation_loadings[i, 0]
            ),

        "pc2_correlation":

            float(
                correlation_loadings[i, 1]
            ),

        "arrow_scale":

            arrow_scale
    })

ax.axhline(

    0,

    color="gray",

    linestyle="--"
)

ax.axvline(

    0,

    color="gray",

    linestyle="--"
)

ax.set_xlabel(

    f"PC1 ({explained_ratio[0] * 100:.2f}%)"
)

ax.set_ylabel(

    f"PC2 ({explained_ratio[1] * 100:.2f}%)"
)

ax.set_title(

    "PCA BIPLOT\n"

    "Correlation arrows scaled for display"
)

ax.set_aspect(

    "equal",

    adjustable="datalim"
)

ax.grid(True, alpha=0.25)

fig6.tight_layout()

# ==================================================
# 26. FIGURE 7 - RECONSTRUCTION ERROR
# ==================================================

fig7, axes = plt.subplots(

    1,

    2,

    figsize=(14, 6)
)

axes[0].plot(

    reconstruction_df["n_components"],

    reconstruction_df["rmse"],

    marker="o",

    color="#0964EB"
)

axes[0].set_title(

    "Reconstruction RMSE"
)

axes[0].set_xlabel(

    "Number of components"
)

axes[0].set_ylabel(

    "RMSE in standardized units"
)

# Use the first retained feature as illustration.

feature_index = 0

axes[1].plot(

    np.arange(N),

    Z[:, feature_index],

    marker="o",

    color="#647D96",

    label="Original standardized feature"
)

axes[1].plot(

    np.arange(N),

    reconstructions[required_components][

        :, feature_index
    ],

    marker="x",

    linestyle="--",

    color="#008A7D",

    label="PCA reconstruction"
)

axes[1].set_title(

    retained_features[feature_index]
)

axes[1].set_xlabel("Recording index")

axes[1].set_ylabel("Z-score")

axes[1].legend(fontsize=8)

for ax in axes:

    ax.grid(True, alpha=0.25)

fig7.tight_layout()

# ==================================================
# 27. EXPORT ALL FIGURES
# ==================================================

figures = {

    "data_preparation": fig1,

    "scree_plot": fig2,

    "pca_scores_2d": fig3,

    "pca_scores_3d": fig4,

    "feature_loadings": fig5,

    "pca_biplot": fig6,

    "reconstruction_error": fig7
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
# 28. EXPORT FEATURE PREPARATION TABLES
# ==================================================

missing_audit.to_csv(

    EXPORT_DIR / "missing_value_audit.csv",

    index=False
)

recording_missing.to_csv(

    EXPORT_DIR / "recording_missing_audit.csv",

    index=False
)

excluded_channels.to_csv(

    EXPORT_DIR / "excluded_channels.csv",

    index=False
)

prepared_df = pd.DataFrame(

    X_ready,

    columns=retained_features
)

prepared_df.insert(

    0,

    "recording_id",

    recording_ids
)

prepared_df.to_csv(

    EXPORT_DIR / "imputed_features.csv",

    index=False
)

standardized_df = pd.DataFrame(

    Z,

    columns=retained_features
)

standardized_df.insert(

    0,

    "recording_id",

    recording_ids
)

standardized_df.to_csv(

    EXPORT_DIR / "standardized_features.csv",

    index=False
)

# ==================================================
# 29. EXPORT PCA TABLES
# ==================================================

variance_df.to_csv(

    EXPORT_DIR / "explained_variance.csv",

    index=False
)

scores_df.to_csv(

    EXPORT_DIR / "pca_scores.csv",

    index=False
)

components_df.to_csv(

    EXPORT_DIR / "pca_components.csv",

    index_label="feature"
)

loadings_df.to_csv(

    EXPORT_DIR / "pca_loadings.csv",

    index_label="feature"
)

correlation_df.to_csv(

    EXPORT_DIR / "correlation_loadings.csv",

    index_label="feature"
)

reconstruction_df.to_csv(

    EXPORT_DIR / "reconstruction_metrics.csv",

    index=False
)

pd.DataFrame(

    biplot_rows

).to_csv(

    EXPORT_DIR / "biplot_features.csv",

    index=False
)

pd.DataFrame({

    "plot_id": [

        f"R{i + 1:02d}"

        for i in range(N)
    ],

    "recording_id": recording_ids

}).to_csv(

    EXPORT_DIR / "recording_mapping.csv",

    index=False
)

pd.DataFrame(

    covariance,

    index=retained_features,

    columns=retained_features

).to_csv(

    EXPORT_DIR / "covariance_matrix.csv",

    index_label="feature"
)

# ==================================================
# 30. EXPORT REPRODUCIBILITY ARRAYS
# ==================================================

np.savez_compressed(

    EXPORT_DIR / "pca_arrays.npz",

    standardized_matrix=Z,

    scores=scores,

    components=components,

    singular_values=singular_values,

    covariance=covariance,

    scaler_mean=scaler.mean_,

    scaler_scale=scaler.scale_,

    pca_mean=pca.mean_,

    retained_features=np.array(
        retained_features,
        dtype=str
    )
)

# ==================================================
# 31. EXPORT AUDIT JSON
# ==================================================

report = {

    "dataset":

        provenance["dataset"],

    "analysis_mode":

        "exploratory_pca_only",

    "feature_source":

        FEATURE_DIR.name,

    "original_shape":

        [N, P],

    "original_missing_values":

        int(
            np.isnan(X_original).sum()
        ),

    "original_missing_pct":

        float(

            np.isnan(X_original).sum()

            / X_original.size * 100
        ),

    "imputation_method":

        "median",

    "maximum_missing_ratio":

        MAX_MISSING_RATIO,

    "imputed_values":

        n_imputed,

    "dropped_high_missing":

        dropped_missing,

    "dropped_quasi_constant":

        dropped_constant,

    "retained_features":

        retained_features,

    "standardized_shape":

        list(Z.shape),

    "numerical_rank":

        numerical_rank,

    "pca_solver":

        "full_svd",

    "target_explained_variance":

        TARGET_VARIANCE,

    "required_components":

        required_components,

    "explained_variance":

        explained_variance.tolist(),

    "explained_variance_ratio":

        explained_ratio.tolist(),

    "cumulative_explained_variance":

        cumulative_ratio.tolist(),

    "pc1_pc2_variance_pct":

        float(

            np.sum(explained_ratio[:2])

            * 100
        ),

    "reconstruction_metrics":

        reconstruction_rows,

    "validation":

        checks,

    "scientific_notes": [

        "PCA is exploratory and unsupervised.",

        "No class labels or targets were inferred.",

        "Global imputation and scaling are for exploration only.",

        "ML preprocessing must be fitted inside training folds.",

        "Median imputation may reduce feature variance.",

        "The 25 percent missing threshold is exploratory.",

        "PCA loadings do not establish causal relationships.",

        "PCA score separation does not establish classification accuracy.",

        "Small sample size limits generalization.",

        "Biplot arrows use a common visual scaling factor."
    ]
}

with open(

    EXPORT_DIR / "pca_audit.json",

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
# 32. FINAL STATUS
# ==================================================

print("\n" + "=" * 70)

print("PCA VISUALIZATION COMPLETED")

print("=" * 70)

print(

    "Original matrix:",

    X_original.shape
)

print(

    "Original missing values:",

    np.isnan(X_original).sum()
)

print(

    "Imputed values:",

    n_imputed
)

print(

    "Retained features:",

    Z.shape[1]
)

print(

    "PCA components:",

    K
)

print(

    "PC1 + PC2 explained variance:",

    round(

        np.sum(explained_ratio[:2])

        * 100,

        4
    ),

    "%"
)

print(

    "Components for target variance:",

    required_components
)

print(

    "Validation:",

    sum(checks.values()),

    "/",

    len(checks)
)

print(

    "Export directory:",

    EXPORT_DIR
)

if all(checks.values()):

    print(

        "SEMUA VALIDASI MATEMATIS PASS"
    )

else:

    print(

        "WARNING: ADA VALIDASI GAGAL"
    )

plt.show()
