
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

from backend.data import Registry
from backend import dsp


# ==================================================
# 01. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Datasets"

EXPORT_ROOT = ROOT / "exports" / "learning"

EXPORT_DIR = EXPORT_ROOT / (
    "11_machine_learning_"
    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

RANDOM_STATE = 42
N_SPLITS = 5
N_PERMUTATIONS = 30

RIDGE_ALPHA = 1.0

SHOW_PLOTS = True

rng = np.random.default_rng(RANDOM_STATE)

registry = Registry(str(DATA_ROOT))

checks = {}
regression_results = []
classification_results = []
prediction_results = []
fold_results = []
permutation_results = []
errors = []

print("=" * 70)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 11 - MACHINE LEARNING")
print("=" * 70)


# ==================================================
# 02. CAPABILITY GUARDS
# ==================================================

def require_ml_capability(dataset):

    if dataset not in {"beef", "nh3_h2"}:

        raise ValueError(
            f"Machine learning blocked: {dataset}"
        )


blocked_datasets = [
    "explosives",
    "polymer",
    "staircase",
    "fruit",
    "calibration",
    "pork"
]

for dataset in blocked_datasets:

    blocked = False

    try:

        require_ml_capability(dataset)

    except ValueError:

        blocked = True

    checks[f"guard_{dataset}"] = blocked


# ==================================================
# 03. RAW DATA HASH
# ==================================================

def signal_hash(x):

    array = np.ascontiguousarray(
        x,
        dtype=np.float64
    )

    return hashlib.sha256(
        str(array.shape).encode()
        + array.tobytes()
    ).hexdigest()


# ==================================================
# 04. SIGNAL FEATURE EXTRACTION
# ==================================================

def channel_features(raw):

    raw = np.asarray(raw, dtype=float)

    cleaned, audit = dsp.clean(raw.copy())

    cleaned = np.asarray(
        cleaned,
        dtype=float
    )

    names = [
        "mean",
        "std",
        "min",
        "max",
        "median",
        "rms",
        "delta",
        "roughness"
    ]

    if (
        audit.get("excluded", False)
        or len(cleaned) < 3
        or not np.isfinite(cleaned).all()
    ):

        return {
            name: np.nan
            for name in names
        }

    return {
        "mean": float(np.mean(cleaned)),
        "std": float(np.std(cleaned)),
        "min": float(np.min(cleaned)),
        "max": float(np.max(cleaned)),
        "median": float(np.median(cleaned)),
        "rms": float(
            np.sqrt(np.mean(cleaned ** 2))
        ),
        "delta": float(
            cleaned[-1] - cleaned[0]
        ),
        "roughness": float(
            np.mean(np.abs(np.diff(cleaned)))
        )
    }


def recording_features(rec):

    output = {}

    original_hash = signal_hash(rec.raw)

    for j, channel in enumerate(rec.channels):

        result = channel_features(
            rec.raw[:, j]
        )

        for name, value in result.items():

            output[
                f"{channel}__{name}"
            ] = value

    if signal_hash(rec.raw) != original_hash:

        raise RuntimeError(
            "Raw signal was modified."
        )

    return output


# ==================================================
# 05. CONNECTED GROUP COMPONENTS
# ==================================================

def leakage_groups(source_groups, hashes):

    n = len(source_groups)

    parent = list(range(n))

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

    for values in [
        source_groups,
        hashes
    ]:

        index = {}

        for i, value in enumerate(values):

            if value in index:

                union(i, index[value])

            else:

                index[value] = i

    return np.array([
        f"G{find(i):05d}"
        for i in range(n)
    ])


# ==================================================
# 06. LOAD BEEF DATASET
# ==================================================

def build_beef_dataset():

    require_ml_capability("beef")

    rows = []

    entries = registry.entries("beef")

    for entry in entries:

        rec = registry.load(
            "beef",
            entry
        )

        targets = np.asarray(
            rec.target,
            dtype=float
        ).ravel()

        if len(targets) != len(rec.raw):

            raise ValueError(
                f"TVC alignment mismatch: {entry}"
            )

        # Causal historical features:
        # predict TVC at the final point of a window.
        # Never use future samples.

        window = 30
        stride = 30

        for end in range(
            window - 1,
            len(rec.raw),
            stride
        ):

            if not np.isfinite(targets[end]):

                continue

            start = end - window + 1

            raw = rec.raw[
                start:end + 1
            ]

            row = {}

            for j, channel in enumerate(rec.channels):

                result = channel_features(
                    raw[:, j]
                )

                for name, value in result.items():

                    row[
                        f"{channel}__{name}"
                    ] = value

            row["recording_id"] = str(entry)

            # Entire source recording remains together.

            row["source_group"] = (
                str(rec.group)
                if rec.group is not None
                else str(entry)
            )

            row["raw_sha256"] = signal_hash(raw)

            row["target"] = float(
                targets[end]
            )

            row["sample_index"] = end

            rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:

        raise RuntimeError(
            "No eligible Beef windows."
        )

    df["group"] = leakage_groups(

        df["source_group"].tolist(),

        df["raw_sha256"].tolist()

    )

    return df


# ==================================================
# 07. LOAD NH3-H2 DATASET
# ==================================================

def build_nh3_dataset():

    require_ml_capability("nh3_h2")

    rows = []

    for entry in registry.entries("nh3_h2"):

        rec = registry.load(
            "nh3_h2",
            entry
        )

        target = np.asarray(
            rec.target,
            dtype=float
        ).ravel()

        if len(target) != 2:

            raise ValueError(
                "Expected Gas A and Gas B."
            )

        if not np.isfinite(target).all():

            continue

        row = recording_features(rec)

        row["recording_id"] = str(entry)

        # Keep identical concentration combinations
        # together in cross-validation.

        row["source_group"] = (
            f"{target[0]:.12g}|{target[1]:.12g}"
        )

        row["raw_sha256"] = signal_hash(rec.raw)

        row["gas_a"] = float(target[0])
        row["gas_b"] = float(target[1])

        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:

        raise RuntimeError(
            "No eligible NH3-H2 recordings."
        )

    df["group"] = leakage_groups(

        df["source_group"].tolist(),

        df["raw_sha256"].tolist()

    )

    return df


# ==================================================
# 08. BUILD SCIENTIFIC PIPELINE
# ==================================================

def regression_pipeline():

    return Pipeline([

        (
            "imputation",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaling",
            StandardScaler()
        ),

        (
            "model",
            Ridge(alpha=RIDGE_ALPHA)
        )

    ])


def classification_pipeline(method):

    if method == "LDA":

        model = LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto"
        )

    elif method == "kNN":

        model = KNeighborsClassifier(
            n_neighbors=5
        )

    else:

        raise ValueError(method)

    return Pipeline([

        (
            "imputation",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaling",
            StandardScaler()
        ),

        (
            "model",
            model
        )

    ])


# ==================================================
# 09. REGRESSION METRICS
# ==================================================

def regression_metrics(y, prediction):

    return {
        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y,
                    prediction
                )
            )
        ),

        "mae": float(
            mean_absolute_error(
                y,
                prediction
            )
        ),

        "r2": (
            float(
                r2_score(y, prediction)
            )
            if len(y) >= 2
            and np.var(y) > 0
            else np.nan
        )
    }


# ==================================================
# 10. GROUPKFold REGRESSION
# ==================================================

def run_regression(df, dataset, target_name):

    require_ml_capability(dataset)

    features = [
        c for c in df.columns
        if "__" in c
    ]

    X = df[features].to_numpy(
        dtype=float
    )

    y = df[target_name].to_numpy(
        dtype=float
    )

    groups = df["group"].to_numpy()

    hashes = df["raw_sha256"].to_numpy()

    n_groups = len(np.unique(groups))

    if n_groups < 2:

        raise RuntimeError(
            "Insufficient independent groups."
        )

    folds = GroupKFold(
        n_splits=min(N_SPLITS, n_groups)
    )

    splits = list(
        folds.split(X, y, groups)
    )

    oof = np.full(len(y), np.nan)

    dummy_oof = np.full(len(y), np.nan)

    visits = np.zeros(
        len(y),
        dtype=int
    )

    all_disjoint = True

    for fold, (train, test) in enumerate(
        splits,
        start=1
    ):

        train_groups = set(groups[train])
        test_groups = set(groups[test])

        assert not train_groups & test_groups

        assert not (
            set(hashes[train])
            & set(hashes[test])
        )

        # Feature selection is based on training only.

        valid_features = np.isfinite(
            X[train]
        ).any(axis=0)

        if not valid_features.any():

            raise RuntimeError(
                "No valid training features."
            )

        X_train = X[train][:, valid_features]
        X_test = X[test][:, valid_features]

        model = regression_pipeline()

        model.fit(
            X_train,
            y[train]
        )

        prediction = model.predict(X_test)

        oof[test] = prediction

        dummy_oof[test] = np.mean(y[train])

        visits[test] += 1

        metrics = regression_metrics(
            y[test],
            prediction
        )

        fold_results.append({

            "dataset": dataset,

            "target": target_name,

            "fold": fold,

            "train_samples": len(train),

            "test_samples": len(test),

            "train_groups": len(train_groups),

            "test_groups": len(test_groups),

            "retained_features":
                int(valid_features.sum()),

            "group_overlap": 0,

            **metrics

        })

        print(
            dataset,
            target_name,
            "Fold", fold,
            "RMSE:", round(metrics["rmse"], 6)
        )

    assert np.all(visits == 1)

    assert np.isfinite(oof).all()

    actual = regression_metrics(y, oof)

    baseline = regression_metrics(
        y,
        dummy_oof
    )

    regression_results.append({

        "dataset": dataset,

        "target": target_name,

        "method": "Ridge",

        "samples": len(y),

        "groups": n_groups,

        "folds": len(splits),

        **actual,

        "dummy_rmse": baseline["rmse"],

        "dummy_mae": baseline["mae"]

    })

    for i in range(len(y)):

        prediction_results.append({

            "dataset": dataset,

            "target": target_name,

            "recording_id":
                df.iloc[i]["recording_id"],

            "group": groups[i],

            "actual": float(y[i]),

            "predicted": float(oof[i]),

            "dummy": float(dummy_oof[i]),

            "residual":
                float(y[i] - oof[i])

        })

    # ==================================================
    # GROUP-LEVEL PERMUTATION SANITY BASELINE
    # ==================================================

    # Permute group target means while retaining
    # within-group target deviations.
    # This is an exploratory baseline, not a formal
    # permutation significance test.

    unique_groups = np.unique(groups)

    group_means = np.array([

        np.mean(y[groups == group])

        for group in unique_groups

    ])

    group_index = {

        group: i

        for i, group in enumerate(unique_groups)

    }

    group_positions = np.array([

        group_index[g]

        for g in groups

    ])

    deviations = (
        y - group_means[group_positions]
    )

    for iteration in range(N_PERMUTATIONS):

        shuffled_means = rng.permutation(
            group_means
        )

        shuffled_y = (
            shuffled_means[group_positions]
            + deviations
        )

        perm_oof = np.full(
            len(y),
            np.nan
        )

        for train, test in splits:

            valid_features = np.isfinite(
                X[train]
            ).any(axis=0)

            model = regression_pipeline()

            model.fit(

                X[train][:, valid_features],

                shuffled_y[train]

            )

            perm_oof[test] = model.predict(

                X[test][:, valid_features]

            )

        perm_metrics = regression_metrics(
            shuffled_y,
            perm_oof
        )

        permutation_results.append({

            "dataset": dataset,

            "target": target_name,

            "iteration": iteration + 1,

            **perm_metrics

        })

    checks[
        f"{dataset}_{target_name}_groups_disjoint"
    ] = all_disjoint

    checks[
        f"{dataset}_{target_name}_oof_complete"
    ] = bool(np.all(visits == 1))

    checks[
        f"{dataset}_{target_name}_finite_prediction"
    ] = bool(np.isfinite(oof).all())

    return y, oof


# ==================================================
# 11. RUN REAL DATASET REGRESSION
# ==================================================

real_predictions = {}

try:

    beef = build_beef_dataset()

    beef.to_csv(
        EXPORT_DIR / "beef_ml_features.csv",
        index=False
    )

    real_predictions["Beef TVC"] = run_regression(

        beef,

        "beef",

        "target"

    )

except Exception as exc:

    errors.append({
        "dataset": "beef",
        "error": str(exc)
    })

    checks["beef_execution"] = False

else:

    checks["beef_execution"] = True


try:

    nh3 = build_nh3_dataset()

    nh3.to_csv(
        EXPORT_DIR / "nh3_h2_ml_features.csv",
        index=False
    )

    for target_name in [
        "gas_a",
        "gas_b"
    ]:

        real_predictions[
            f"NH3-H2 {target_name}"
        ] = run_regression(

            nh3,

            "nh3_h2",

            target_name

        )

except Exception as exc:

    errors.append({
        "dataset": "nh3_h2",
        "error": str(exc)
    })

    checks["nh3_h2_execution"] = False

else:

    checks["nh3_h2_execution"] = True


# ==================================================
# 12. SYNTHETIC CLASSIFICATION VALIDATION
# ==================================================

X, y = make_classification(

    n_samples=300,

    n_features=12,

    n_informative=8,

    n_redundant=2,

    n_classes=3,

    class_sep=2.0,

    random_state=RANDOM_STATE

)

groups = np.repeat(
    np.arange(60),
    5
)

splitter = GroupKFold(
    n_splits=5
)

confusion_matrices = {}

for method in [
    "LDA",
    "kNN"
]:

    predicted = np.full(
        len(y),
        -1,
        dtype=int
    )

    visits = np.zeros(
        len(y),
        dtype=int
    )

    for train, test in splitter.split(
        X, y, groups
    ):

        assert not (

            set(groups[train])

            & set(groups[test])

        )

        model = classification_pipeline(
            method
        )

        model.fit(
            X[train],
            y[train]
        )

        predicted[test] = model.predict(
            X[test]
        )

        visits[test] += 1

    classification_results.append({

        "dataset": "synthetic_validation",

        "method": method,

        "accuracy": float(
            accuracy_score(
                y, predicted
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y, predicted
            )
        ),

        "macro_f1": float(
            f1_score(
                y,
                predicted,
                average="macro"
            )
        )

    })

    cm = confusion_matrix(
        y,
        predicted,
        labels=[0, 1, 2]
    )

    confusion_matrices[method] = cm

    checks[
        f"synthetic_{method}_oof_complete"
    ] = bool(np.all(visits == 1))

    checks[
        f"synthetic_{method}_confusion_total"
    ] = bool(cm.sum() == len(y))


# ==================================================
# 13. PLOT REAL REGRESSION RESULTS
# ==================================================

def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(

        EXPORT_DIR / f"{name}.png",

        dpi=300,

        facecolor="white"

    )

    fig.savefig(

        EXPORT_DIR / f"{name}.svg",

        facecolor="white"

    )


for name, (actual, predicted) in (
    real_predictions.items()
):

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(

        actual,

        predicted,

        color="#0964EB",

        alpha=0.65,

        edgecolors="none"

    )

    low = min(

        actual.min(),

        predicted.min()

    )

    high = max(

        actual.max(),

        predicted.max()

    )

    ax.plot(

        [low, high],

        [low, high],

        linestyle="--",

        color="#E48B35",

        label="Ideal prediction"

    )

    metrics = regression_metrics(
        actual,
        predicted
    )

    ax.set_title(
        f"{name} - GroupKFold Ridge"
    )

    ax.set_xlabel("Actual target")

    ax.set_ylabel("Predicted target")

    ax.grid(alpha=0.25)

    ax.legend()

    ax.text(

        0.03,

        0.97,

        f"RMSE = {metrics['rmse']:.4f}\n"
        f"MAE = {metrics['mae']:.4f}\n"
        f"R2 = {metrics['r2']:.4f}",

        transform=ax.transAxes,

        va="top"

    )

    safe_name = name.lower().replace(
        " ", "_"
    )

    save_figure(
        fig,
        f"regression_{safe_name}"
    )


# ==================================================
# 14. CONFUSION MATRIX VISUALIZATION
# ==================================================

for method, cm in confusion_matrices.items():

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        cm,
        cmap="Blues"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(

                j,
                i,
                str(cm[i, j]),

                ha="center",
                va="center",

                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )

            )

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    ax.set_title(
        f"{method} - SYNTHETIC VALIDATION"
    )

    save_figure(
        fig,
        f"confusion_matrix_{method.lower()}"
    )


# ==================================================
# 15. PERMUTATION BASELINE VISUALIZATION
# ==================================================

permutation_df = pd.DataFrame(
    permutation_results
)

regression_df = pd.DataFrame(
    regression_results
)

if not permutation_df.empty:

    for (dataset, target), group in (
        permutation_df.groupby(
            ["dataset", "target"]
        )
    ):

        actual_row = regression_df.loc[

            (regression_df["dataset"] == dataset)

            & (regression_df["target"] == target)

        ]

        if actual_row.empty:
            continue

        actual_rmse = float(
            actual_row.iloc[0]["rmse"]
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        ax.hist(

            group["rmse"],

            bins=12,

            color="#199DE2",

            alpha=0.8

        )

        ax.axvline(

            actual_rmse,

            color="#E48B35",

            linewidth=2,

            label="Actual model RMSE"

        )

        ax.set_title(
            f"{dataset} / {target} - Sanity Baseline"
        )

        ax.set_xlabel("RMSE")
        ax.set_ylabel("Frequency")

        ax.legend()
        ax.grid(alpha=0.2)

        save_figure(

            fig,

            f"permutation_{dataset}_{target}"

        )


# ==================================================
# 16. EXPORT RESULTS
# ==================================================

tables = {

    "regression_metrics.csv":
        regression_results,

    "classification_metrics_synthetic.csv":
        classification_results,

    "regression_predictions.csv":
        prediction_results,

    "groupkfold_metrics.csv":
        fold_results,

    "permutation_baseline.csv":
        permutation_results,

    "execution_errors.csv":
        errors

}

for name, rows in tables.items():

    pd.DataFrame(rows).to_csv(

        EXPORT_DIR / name,

        index=False

    )


# ==================================================
# 17. VALIDATION SUMMARY
# ==================================================

checks["no_execution_errors"] = (
    len(errors) == 0
)

checks["three_regression_targets"] = (
    len(regression_results) == 3
)

checks["two_synthetic_classifiers"] = (
    len(classification_results) == 2
)

checks["permutation_runs_complete"] = (

    len(permutation_results)

    == 3 * N_PERMUTATIONS

)

summary = {

    "stage": "11_machine_learning",

    "random_state": RANDOM_STATE,

    "ridge_alpha": RIDGE_ALPHA,

    "requested_folds": N_SPLITS,

    "permutations_per_target":
        N_PERMUTATIONS,

    "real_regression_models":
        len(regression_results),

    "synthetic_classifiers":
        len(classification_results),

    "validation": checks,

    "errors": errors,

    "calibration_drift_status":
        "BLOCKED_UNVERIFIED_METADATA",

    "raw_data_modified": False,

    "scientific_notes": [

        "All preprocessing is fitted within training folds.",

        "Exact duplicate signals remain in the same group.",

        "Beef uses source recording groups.",

        "Beef uses historical windows of 30 samples.",

        "NH3-H2 uses concentration combination groups.",

        "Classification results are synthetic only.",

        "Permutation results are exploratory.",

        "Passing validation does not guarantee predictive accuracy."

    ]

}

with open(

    EXPORT_DIR / "ml_summary.json",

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
# 18. TERMINAL OUTPUT
# ==================================================

print("\nREGRESSION RESULTS")

print("-" * 70)

print(
    regression_df.to_string(index=False)
)

print("\nSYNTHETIC CLASSIFICATION RESULTS")

print("-" * 70)

print(
    pd.DataFrame(
        classification_results
    ).to_string(index=False)
)

print("\nVALIDATION")

print("-" * 70)

for name, passed in checks.items():

    print(

        name,

        "PASS" if passed else "FAIL"

    )

if errors:

    print("\nEXECUTION ERRORS")

    for error in errors:

        print(error)

print("\nValidation:",

      sum(checks.values()),

      "/",

      len(checks))

print("Export directory:", EXPORT_DIR)

if all(checks.values()):

    print("SEMUA VALIDASI PASS")

else:

    print("WARNING: VALIDATION INCOMPLETE")

if SHOW_PLOTS:

    plt.show()

else:

    plt.close("all")
