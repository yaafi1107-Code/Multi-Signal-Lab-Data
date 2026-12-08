
from pathlib import Path
from backend.data import Registry
from backend.dsp import clean

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==========================================
# 1. KONFIGURASI PROJECT
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Datasets"
EXPORT_DIR = ROOT / "exports" / "learning"

dataset = "beef"
recording_index = 0

channel_a = 0
channel_b = 1

# Pilihan preprocessing:
# none, difference, relative, zscore

preprocessing = "none"

baseline_samples = 30

weight_a = 0.7
weight_b = 0.3

max_gap = 3
spike_sigma = 8

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

registry = Registry(DATA_ROOT)

recordings = registry.entries(dataset)

rec = registry.load(
    dataset,
    recordings[recording_index]
)

t = np.asarray(rec.axis, dtype=float)

raw_a = rec.raw[:, channel_a]
raw_b = rec.raw[:, channel_b]

sensor_a = str(rec.channels[channel_a])
sensor_b = str(rec.channels[channel_b])

print("=" * 60)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 04 - SIGNAL OPERATIONS")
print("=" * 60)

print("Dataset:", dataset)
print("Recording:", rec.id)
print("Channel A:", sensor_a)
print("Channel B:", sensor_b)
print("Jumlah sampel:", len(t))

# ==========================================
# 3. CLEANING KEDUA KANAL
# ==========================================

cleaned_a, audit_a = clean(
    raw_a,
    sentinel=None,
    max_gap=max_gap,
    spike_sigma=spike_sigma
)

cleaned_b, audit_b = clean(
    raw_b,
    sentinel=None,
    max_gap=max_gap,
    spike_sigma=spike_sigma
)

print("\nCLEANING AUDIT")
print("-" * 40)

print(sensor_a, audit_a)
print(sensor_b, audit_b)

if audit_a["excluded"] or audit_b["excluded"]:
    raise ValueError(
        "Salah satu kanal belum lolos cleaning."
    )

# ==========================================
# 4. VALIDASI KOMPATIBILITAS
# ==========================================

if len(t) < 2:
    raise ValueError(
        "Minimal diperlukan dua sampel."
    )

if not (
    len(t) == len(cleaned_a) == len(cleaned_b)
):
    raise ValueError(
        "Panjang sinyal dan sumbu tidak cocok."
    )

if not np.all(np.isfinite(cleaned_a)):
    raise ValueError("Channel A tidak valid.")

if not np.all(np.isfinite(cleaned_b)):
    raise ValueError("Channel B tidak valid.")

if not np.all(np.isfinite(t)):
    raise ValueError("Sumbu waktu tidak valid.")

dt = np.diff(t)

if np.any(dt <= 0):
    raise ValueError(
        "Timestamp harus meningkat."
    )

if not np.isclose(weight_a + weight_b, 1.0):
    raise ValueError(
        "Jumlah bobot harus sama dengan 1."
    )

if min(weight_a, weight_b) < 0:
    raise ValueError(
        "Bobot tidak boleh negatif."
    )

print("\nCOMPATIBILITY CHECK: PASS")
print("Median dt:", np.median(dt))
print("Axis unit:", rec.unit)

# ==========================================
# 5. PREPROCESSING OPSIONAL
# ==========================================

def preprocess(x, mode):

    if mode == "none":
        return x.copy()

    if not 2 <= baseline_samples <= len(x):
        raise ValueError(
            "Jumlah baseline tidak valid."
        )

    baseline = x[:baseline_samples]

    mean = np.mean(baseline)
    std = np.std(baseline)

    if mode == "difference":
        return x - mean

    if mode == "relative":

        if np.isclose(mean, 0):
            raise ValueError(
                "Baseline mean mendekati nol."
            )

        return (x - mean) / mean

    if mode == "zscore":

        if np.isclose(std, 0):
            raise ValueError(
                "Baseline std mendekati nol."
            )

        return (x - mean) / std

    raise ValueError(
        "Metode preprocessing tidak dikenal."
    )


x1 = preprocess(
    cleaned_a,
    preprocessing
)

x2 = preprocess(
    cleaned_b,
    preprocessing
)

print("\nPreprocessing:", preprocessing)

# ==========================================
# 6. OPERASI DASAR SINYAL
# ==========================================

# A. Addition
addition = x1 + x2

# B. Subtraction
subtraction = x1 - x2

# C. Multiplication
multiplication = x1 * x2

# D. Weighted Sum
weighted = (
    weight_a * x1
    + weight_b * x2
)

# E. First-order Difference
difference = np.diff(x1)

# F. Signal Derivative
derivative = difference / dt

# Sumbu midpoint untuk interval difference
t_mid = t[:-1] + dt / 2

# ==========================================
# 7. PERHITUNGAN METRIK
# ==========================================

def metrics(name, x):

    return {
        "signal": name,
        "n_samples": len(x),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "rms": float(
            np.sqrt(np.mean(x ** 2))
        )
    }


signals = {
    "channel_a": x1,
    "channel_b": x2,
    "addition": addition,
    "subtraction": subtraction,
    "multiplication": multiplication,
    "weighted_sum": weighted,
    "first_difference": difference,
    "derivative": derivative
}

summary = [
    metrics(name, values)
    for name, values in signals.items()
]

summary_df = pd.DataFrame(summary)

print("\nSIGNAL OPERATIONS SUMMARY")
print("-" * 60)

print(
    summary_df.round(6).to_string(
        index=False
    )
)

# ==========================================
# 8. VALIDASI MATEMATIS
# ==========================================

# Referensi difference menggunakan loop manual
manual_difference = np.array([
    x1[i] - x1[i - 1]
    for i in range(1, len(x1))
])

checks = {

    "addition_inverse":
        bool(np.allclose(
            addition - x2,
            x1
        )),

    "subtraction_inverse":
        bool(np.allclose(
            subtraction + x2,
            x1
        )),

    "multiplication_manual":
        bool(np.allclose(
            multiplication,
            np.array([
                a * b
                for a, b in zip(x1, x2)
            ])
        )),

    "weights_sum_one":
        bool(np.isclose(
            weight_a + weight_b,
            1
        )),

    "weighted_bounds":
        bool(np.all(
            (weighted >= np.minimum(x1, x2) - 1e-10)
            & (weighted <= np.maximum(x1, x2) + 1e-10)
        )),

    "difference_manual":
        bool(np.allclose(
            difference,
            manual_difference
        )),

    "difference_length":
        bool(
            len(difference) == len(x1) - 1
        ),

    "derivative_reconstruction":
        bool(np.allclose(
            derivative * dt,
            difference
        ))
}

print("\nMATHEMATICAL VALIDATION")
print("-" * 40)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==========================================
# 9. VISUALISASI DELAPAN GRAFIK
# ==========================================

fig, axes = plt.subplots(
    4,
    2,
    figsize=(15, 12),
    sharex=True
)

axes = axes.ravel()

plots = [

    (
        t, x1,
        f"1. Input A - {sensor_a}",
        "#0964EB", "Input A"
    ),

    (
        t, x2,
        f"2. Input B - {sensor_b}",
        "#008A7D", "Input B"
    ),

    (
        t, addition,
        "3. Addition (A + B)",
        "#199DE2", "Sum"
    ),

    (
        t, subtraction,
        "4. Subtraction (A - B)",
        "#D68030", "Difference"
    ),

    (
        t, multiplication,
        "5. Multiplication (A x B)",
        "#7951BE", "Product"
    ),

    (
        t, weighted,
        "6. Weighted Sum (0.7A + 0.3B)",
        "#008A7D", "Weighted response"
    ),

    (
        t_mid, difference,
        f"7. First-order Difference - {sensor_a}",
        "#E48B35", "Change per sample"
    ),

    (
        t_mid, derivative,
        f"8. Derivative - {sensor_a}",
        "#0964EB", "Change per second"
    )
]

for ax, plot in zip(axes, plots):

    axis, values, title, color, ylabel = plot

    ax.plot(
        axis,
        values,
        color=color,
        linewidth=1.1
    )

    ax.set_title(
        title,
        fontsize=11
    )

    ax.set_ylabel(
        ylabel,
        fontsize=9
    )

    ax.grid(
        True,
        alpha=0.25
    )

for i in [3, 6, 7]:

    axes[i].axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=0.8
    )

axes[6].set_xlabel("Time (seconds)")
axes[7].set_xlabel("Time (seconds)")

# Update judul weighted sum jika bobot diubah
axes[5].set_title(
    f"6. Weighted Sum "
    f"({weight_a:.2f}A + {weight_b:.2f}B)",
    fontsize=11
)

fig.suptitle(
    "Signal Operations Lab\n"
    f"{sensor_a} and {sensor_b} "
    f"| Preprocessing: {preprocessing}",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.94]
)

# ==========================================
# 10. EXPORT PNG DAN SVG
# ==========================================

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    EXPORT_DIR / "04_beef_signal_operations.png",
    dpi=300,
    facecolor="white"
)

fig.savefig(
    EXPORT_DIR / "04_beef_signal_operations.svg"
)

# ==========================================
# 11. EXPORT DATA CSV
# ==========================================

# Operasi yang memiliki panjang N

result_df = pd.DataFrame({

    "time_seconds": t,

    "raw_a": raw_a,
    "raw_b": raw_b,

    "cleaned_a": cleaned_a,
    "cleaned_b": cleaned_b,

    "input_a": x1,
    "input_b": x2,

    "addition": addition,
    "subtraction": subtraction,
    "multiplication": multiplication,
    "weighted_sum": weighted
})

result_df.to_csv(
    EXPORT_DIR / "04_beef_operations.csv",
    index=False
)

# Operasi yang memiliki panjang N-1
# Disimpan terpisah untuk menjaga sumbu

diff_df = pd.DataFrame({

    "time_midpoint_seconds": t_mid,

    "delta_time": dt,

    "first_difference": difference,

    "derivative": derivative
})

diff_df.to_csv(
    EXPORT_DIR / "04_beef_derivative.csv",
    index=False
)

summary_df.to_csv(
    EXPORT_DIR / "04_beef_operations_metrics.csv",
    index=False
)

# ==========================================
# 12. EXPORT AUDIT JSON
# ==========================================

report = {

    "dataset": dataset,
    "recording": rec.id,

    "sensor_a": sensor_a,
    "sensor_b": sensor_b,

    "channel_a": channel_a,
    "channel_b": channel_b,

    "preprocessing": preprocessing,

    "baseline_samples": baseline_samples,

    "baseline_type": (
        "exploratory_initial_samples"
    ),

    "weight_a": weight_a,
    "weight_b": weight_b,

    "axis_unit": rec.unit,

    "median_sampling_interval":
        float(np.median(dt)),

    "max_gap": max_gap,
    "spike_sigma": spike_sigma,

    "audit_a": audit_a,
    "audit_b": audit_b,

    "validation": checks,

    "metrics": summary
}

with open(
    EXPORT_DIR / "04_beef_operations_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\nEXPORT BERHASIL")
print("Lokasi:", EXPORT_DIR)

if all(checks.values()):

    print("SEMUA VALIDASI MATEMATIS PASS")

else:

    print("WARNING: ADA VALIDASI GAGAL")

plt.show()
