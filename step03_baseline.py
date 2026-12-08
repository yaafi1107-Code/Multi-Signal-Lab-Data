
from pathlib import Path
from scipy import signal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==========================================
# 1. KONFIGURASI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EXPORT_DIR = ROOT / "exports" / "learning"

INPUT_FILE = EXPORT_DIR / "02_beef_cleaning.csv"
AUDIT_FILE = EXPORT_DIR / "02_beef_audit.json"

# Jumlah sampel referensi baseline
baseline_samples = 30

# ==========================================
# 2. MEMBACA HASIL CLEANING
# ==========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Jalankan step02_cleaning terlebih dahulu."
    )

with open(AUDIT_FILE, encoding="utf-8") as file:
    audit = json.load(file)

data = pd.read_csv(INPUT_FILE)

t = data["time_seconds"].to_numpy(dtype=float)
raw = data["raw"].to_numpy(dtype=float)
cleaned = data["cleaned"].to_numpy(dtype=float)

sensor = audit["sensor"]

# Validasi sinyal sebelum preprocessing

if audit["audit"]["excluded"]:
    raise ValueError(
        "Sinyal belum lolos cleaning."
    )

if not np.all(np.isfinite(cleaned)):
    raise ValueError(
        "Cleaned signal masih memiliki NaN atau Inf."
    )

if not np.all(np.isfinite(t)):
    raise ValueError("Sumbu waktu tidak valid.")

if len(t) < 2 or np.any(np.diff(t) <= 0):
    raise ValueError("Sumbu waktu tidak monoton.")

if not 2 <= baseline_samples <= len(cleaned):
    raise ValueError("Jumlah sampel baseline tidak valid.")

dt = np.diff(t)

if not np.allclose(dt, np.median(dt)):
    raise ValueError(
        "Linear detrend berbasis indeks membutuhkan "
        "sampling waktu regular."
    )

print("=" * 60)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 03 - BASELINE AND DETRENDING")
print("=" * 60)

print("Dataset:", audit["dataset"])
print("Recording:", audit["recording"])
print("Sensor:", sensor)
print("Jumlah sampel:", len(cleaned))

# ==========================================
# 3. MENENTUKAN BASELINE
# ==========================================

baseline_region = cleaned[:baseline_samples]

baseline_mean = float(np.mean(baseline_region))
baseline_std = float(np.std(baseline_region))

print("\nBASELINE INFORMATION")
print("-" * 40)

print("Baseline samples:", baseline_samples)
print("Baseline start:", t[0], "seconds")
print("Baseline end:", t[baseline_samples - 1], "seconds")
print("Baseline mean:", baseline_mean)
print("Baseline std:", baseline_std)

print(
    "WARNING: baseline awal merupakan "
    "referensi eksploratif, bukan fase "
    "eksperimen yang sudah diverifikasi."
)

# ==========================================
# 4. BASELINE CORRECTION
# ==========================================

# A. None
y_none = cleaned.copy()

# B. Difference
y_difference = cleaned - baseline_mean

# C. Relative
if np.isclose(baseline_mean, 0):
    raise ValueError(
        "Baseline mean mendekati nol."
    )

y_relative = (
    cleaned - baseline_mean
) / baseline_mean

# D. Z-score
if np.isclose(baseline_std, 0):
    raise ValueError(
        "Baseline std mendekati nol."
    )

y_zscore = (
    cleaned - baseline_mean
) / baseline_std

# ==========================================
# 5. LINEAR DETREND
# ==========================================

y_detrend = signal.detrend(
    cleaned,
    type="linear"
)

# Estimasi komponen tren yang dihilangkan
linear_trend = cleaned - y_detrend

# Menghitung slope tren terhadap waktu
slope, intercept = np.polyfit(
    t - t[0],
    cleaned,
    1
)

print("\nLINEAR TREND")
print("-" * 40)

print("Slope per second:", slope)
print("Intercept:", intercept)

# ==========================================
# 6. EVALUASI NUMERIK
# ==========================================

methods = {
    "none": y_none,
    "difference": y_difference,
    "relative": y_relative,
    "zscore": y_zscore,
    "detrend": y_detrend
}

summary = []

for name, values in methods.items():

    row = {
        "method": name,
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "rms": float(
            np.sqrt(np.mean(values ** 2))
        ),
        "baseline_mean": float(
            np.mean(values[:baseline_samples])
        ),
        "baseline_std": float(
            np.std(values[:baseline_samples])
        )
    }

    summary.append(row)

summary_df = pd.DataFrame(summary)

print("\nPREPROCESSING SUMMARY")
print("-" * 60)

print(
    summary_df.round(6).to_string(index=False)
)

# ==========================================
# 7. VALIDASI MATEMATIS
# ==========================================

checks = {
    "difference_baseline_zero":
        bool(np.isclose(
            np.mean(y_difference[:baseline_samples]),
            0
        )),

    "relative_baseline_zero":
        bool(np.isclose(
            np.mean(y_relative[:baseline_samples]),
            0
        )),

    "zscore_baseline_zero":
        bool(np.isclose(
            np.mean(y_zscore[:baseline_samples]),
            0
        )),

    "zscore_baseline_unit_std":
        bool(np.isclose(
            np.std(y_zscore[:baseline_samples]),
            1
        )),

    "detrend_mean_zero":
        bool(np.isclose(np.mean(y_detrend), 0)),

    "detrend_slope_zero":
        bool(np.isclose(
            np.polyfit(t - t[0], y_detrend, 1)[0],
            0,
            atol=1e-10
        ))
}

print("\nMATHEMATICAL VALIDATION")
print("-" * 40)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")

# ==========================================
# 8. VISUALISASI ENAM GRAFIK
# ==========================================

fig, ax = plt.subplots(
    3,
    2,
    figsize=(15, 10),
    sharex=True
)

ax = ax.ravel()

# Grafik 1 - Cleaned signal

ax[0].plot(
    t,
    cleaned,
    color="#647D96",
    linewidth=1,
    label="Cleaned Signal"
)

ax[0].axvspan(
    t[0],
    t[baseline_samples - 1],
    color="#00A89B",
    alpha=0.2,
    label="Baseline Reference"
)

ax[0].axhline(
    baseline_mean,
    color="#D68030",
    linestyle="--",
    label="Baseline Mean"
)

ax[0].set_title("1. Cleaned Signal and Baseline")
ax[0].set_ylabel("Sensor Response")
ax[0].legend(fontsize=8)

# Grafik 2 - Difference

ax[1].plot(
    t,
    y_difference,
    color="#0964EB",
    linewidth=1
)

ax[1].set_title("2. Difference Correction")
ax[1].set_ylabel("Response Difference")

# Grafik 3 - Relative

ax[2].plot(
    t,
    y_relative,
    color="#008A7D",
    linewidth=1
)

ax[2].set_title("3. Relative Correction")
ax[2].set_ylabel("Relative Response")

# Grafik 4 - Z-score

ax[3].plot(
    t,
    y_zscore,
    color="#7951BE",
    linewidth=1
)

ax[3].set_title("4. Z-score Correction")
ax[3].set_ylabel("Z-score")

# Grafik 5 - Linear trend

ax[4].plot(
    t,
    cleaned,
    color="#91A4B9",
    linewidth=1,
    label="Cleaned"
)

ax[4].plot(
    t,
    linear_trend,
    color="#D68030",
    linewidth=2,
    label="Linear Trend"
)

ax[4].set_title("5. Estimated Linear Trend")
ax[4].set_ylabel("Sensor Response")
ax[4].legend(fontsize=8)

# Grafik 6 - Detrended signal

ax[5].plot(
    t,
    y_detrend,
    color="#008A7D",
    linewidth=1
)

ax[5].set_title("6. Linear Detrended Signal")
ax[5].set_ylabel("Detrended Response")

# Pengaturan seluruh grafik

for i, axis in enumerate(ax):

    axis.grid(True, alpha=0.25)

    if i in [1, 2, 3, 5]:
        axis.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=0.8
        )

ax[4].set_xlabel("Time (seconds)")
ax[5].set_xlabel("Time (seconds)")

fig.suptitle(
    f"Baseline Correction and Detrending - {sensor}",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

# ==========================================
# 9. EXPORT HASIL
# ==========================================

EXPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    EXPORT_DIR / "03_beef_baseline.png",
    dpi=300,
    facecolor="white"
)

fig.savefig(
    EXPORT_DIR / "03_beef_baseline.svg"
)

result_df = pd.DataFrame({
    "time_seconds": t,
    "raw": raw,
    "cleaned": cleaned,
    "none": y_none,
    "difference": y_difference,
    "relative": y_relative,
    "zscore": y_zscore,
    "linear_trend": linear_trend,
    "detrended": y_detrend
})

result_df.to_csv(
    EXPORT_DIR / "03_beef_baseline.csv",
    index=False
)

summary_df.to_csv(
    EXPORT_DIR / "03_beef_baseline_metrics.csv",
    index=False
)

report = {
    "dataset": audit["dataset"],
    "recording": audit["recording"],
    "sensor": sensor,
    "input_file": INPUT_FILE.name,
    "baseline_samples": baseline_samples,
    "baseline_mean": baseline_mean,
    "baseline_std": baseline_std,
    "baseline_type": "exploratory_initial_samples",
    "baseline_start_seconds": float(t[0]),
    "baseline_end_seconds": float(
        t[baseline_samples - 1]
    ),
    "linear_slope_per_second": float(slope),
    "linear_intercept": float(intercept),
    "validation": checks,
    "metrics": summary
}

with open(
    EXPORT_DIR / "03_beef_baseline_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\nEXPORT BERHASIL")
print("Lokasi:", EXPORT_DIR)

if all(checks.values()):
    print("SEMUA VALIDASI MATEMATIS PASS")
else:
    print("WARNING: ADA VALIDASI YANG GAGAL")

plt.show()
