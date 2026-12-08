
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backend.data import Registry


# ==================================================
# 01. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "Datasets"

EXPORT_DIR = (
    ROOT / "exports" / "learning" /
    (
        "10h_sampling_diagnostic_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
)

EXPORT_DIR.mkdir(parents=True, exist_ok=False)

registry = Registry(str(DATA_ROOT))

entries = registry.entries("calibration")

results = []

errors = []

examples = {}


# ==================================================
# 02. ANALYZE ALL RECORDINGS
# ==================================================

for i, entry in enumerate(entries, start=1):

    try:

        rec = registry.load(
            "calibration",
            entry
        )

        axis = np.asarray(
            rec.axis,
            dtype=float
        )

        dt = np.diff(axis)

        finite_dt = dt[np.isfinite(dt)]

        positive_dt = finite_dt[
            finite_dt > 0
        ]

        n_invalid = int(
            (~np.isfinite(axis)).sum()
        )

        n_repeated = int(
            (finite_dt == 0).sum()
        )

        n_negative = int(
            (finite_dt < 0).sum()
        )

        n_one_second = int(
            np.isclose(
                finite_dt,
                1.0,
                rtol=1e-5,
                atol=1e-8
            ).sum()
        )

        median_dt = (

            float(np.median(positive_dt))

            if len(positive_dt)

            else np.nan

        )

        repeated_pct = (
            100 * n_repeated / max(len(dt), 1)
        )

        one_second_pct = (
            100 * n_one_second / max(len(dt), 1)
        )

        monotonic = bool(

            len(dt) > 0

            and n_invalid == 0

            and np.all(dt > 0)

        )

        regular = bool(rec.regular)

        fs = rec.fs

        spectral_allowed = bool(

            regular

            and rec.unit == "s"

            and fs is not None

            and np.isclose(fs, 1.0)

        )

        if n_invalid:

            status = "INVALID_TIMESTAMP"

        elif n_negative:

            status = "TIMESTAMP_RESET_OR_REORDERED"

        elif n_repeated:

            status = "REPEATED_TIMESTAMP"

        elif not regular:

            status = "IRREGULAR_SAMPLING"

        elif not spectral_allowed:

            status = "REGULAR_NOT_1HZ"

        else:

            status = "REGULAR_1HZ"

        results.append({

            "recording": entry,

            "n_samples": len(axis),

            "n_channels": rec.raw.shape[1],

            "invalid_timestamp": n_invalid,

            "repeated_timestamp": n_repeated,

            "negative_dt": n_negative,

            "repeated_pct": repeated_pct,

            "one_second_pct": one_second_pct,

            "median_positive_dt": median_dt,

            "monotonic": monotonic,

            "regular": regular,

            "fs": fs,

            "spectral_allowed": spectral_allowed,

            "status": status,

            "raw_readonly":
                not rec.raw.flags.writeable,

            "axis_readonly":
                not rec.axis.flags.writeable

        })

        if status not in examples:

            examples[status] = axis.copy()

        print(

            f"[{i}/{len(entries)}]",

            status,

            entry

        )

    except Exception as exc:

        errors.append({

            "recording": entry,

            "error": str(exc)

        })


# ==================================================
# 03. SUMMARY TABLE
# ==================================================

df = pd.DataFrame(results)

if df.empty:

    pd.DataFrame(errors).to_csv(
        EXPORT_DIR / "loader_errors.csv",
        index=False
    )

    raise RuntimeError(
        "No recordings successfully loaded."
    )

counts = df["status"].value_counts()

print("\nSAMPLING AXIS DISTRIBUTION")

print("-" * 65)

print(counts.to_string())

print("\nRECORDING SUMMARY")

print("Discovered:", len(entries))

print("Loaded:", len(df))

print("Loader errors:", len(errors))

print(
    "Spectral allowed:",
    int(df["spectral_allowed"].sum())
)

print(
    "Repeated timestamp recordings:",
    int((df["repeated_timestamp"] > 0).sum())
)

print(
    "Negative timestamp recordings:",
    int((df["negative_dt"] > 0).sum())
)


# ==================================================
# 04. PLOT SAMPLING AXIS EXAMPLES
# ==================================================

fig, axes = plt.subplots(

    len(examples),

    1,

    figsize=(12, 3 * len(examples)),

    squeeze=False

)

for ax, (status, axis) in zip(

    axes.ravel(),

    examples.items()

):

    ax.plot(

        np.arange(len(axis)),

        axis,

        linewidth=1

    )

    ax.set_title(status)

    ax.set_xlabel("Sample index")

    ax.set_ylabel("Elapsed time (s)")

    ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(

    EXPORT_DIR / "sampling_axis_examples.png",

    dpi=300,

    facecolor="white"

)

fig.savefig(
    EXPORT_DIR / "sampling_axis_examples.svg"
)


# ==================================================
# 05. PLOT RECORDING DISTRIBUTION
# ==================================================

fig2, ax = plt.subplots(
    figsize=(12, 6)
)

counts.plot.barh(
    ax=ax
)

ax.set_title(
    "Calibration Sampling Axis Quality"
)

ax.set_xlabel("Number of recordings")

ax.grid(
    axis="x",
    alpha=0.25
)

fig2.tight_layout()

fig2.savefig(

    EXPORT_DIR / "sampling_quality_distribution.png",

    dpi=300,

    facecolor="white"

)

fig2.savefig(
    EXPORT_DIR / "sampling_quality_distribution.svg"
)


# ==================================================
# 06. VALIDATION
# ==================================================

checks = {

    "all_recordings_loaded":

        len(df) == len(entries),

    "expected_419_recordings":

        len(entries) == 419,

    "all_recordings_have_46_channels":

        bool((df["n_channels"] == 46).all()),

    "raw_data_readonly":

        bool(df["raw_readonly"].all()),

    "original_axis_readonly":

        bool(df["axis_readonly"].all()),

    "irregular_spectrum_blocked":

        bool(

            not df.loc[

                ~df["regular"],

                "spectral_allowed"

            ].any()

        ),

    "nonmonotonic_spectrum_blocked":

        bool(

            not df.loc[

                ~df["monotonic"],

                "spectral_allowed"

            ].any()

        ),

    "no_loader_errors":

        len(errors) == 0

}


# ==================================================
# 07. EXPORT
# ==================================================

df.to_csv(

    EXPORT_DIR / "sampling_diagnostic.csv",

    index=False

)

pd.DataFrame(

    errors,

    columns=["recording", "error"]

).to_csv(

    EXPORT_DIR / "loader_errors.csv",

    index=False

)

df.loc[

    ~df["spectral_allowed"]

].to_csv(

    EXPORT_DIR / "spectral_blocked_recordings.csv",

    index=False

)

summary = {

    "total_recordings": len(entries),

    "loaded_recordings": len(df),

    "loader_errors": len(errors),

    "spectral_allowed":
        int(df["spectral_allowed"].sum()),

    "status_distribution": {

        str(k): int(v)

        for k, v in counts.items()

    },

    "validation": checks,

    "batch_verified": False,

    "channel_roles_verified": False

}

with open(

    EXPORT_DIR / "sampling_summary.json",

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
# 08. FINAL OUTPUT
# ==================================================

print("\nMATHEMATICAL VALIDATION")

for name, passed in checks.items():

    print(

        name,

        "PASS" if passed else "FAIL"

    )

print("\nValidation:",

      sum(checks.values()),

      "/",

      len(checks))

print("Export directory:", EXPORT_DIR)

plt.show()
