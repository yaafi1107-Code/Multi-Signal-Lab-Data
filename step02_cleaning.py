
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

dataset = "beef"
recording_index = 0
channel = 0

# Parameter cleaning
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

t = rec.axis
raw = rec.raw[:, channel]

sensor = rec.channels[channel]

print("=" * 60)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 02 - DATA QUALITY AND CLEANING")
print("=" * 60)

print("Dataset:", dataset)
print("Recording:", rec.id)
print("Sensor:", sensor)
print("Jumlah sampel:", len(raw))

# ==========================================
# 3. AUDIT RAW SIGNAL
# ==========================================

n_nan = int(np.isnan(raw).sum())
n_inf = int(np.isinf(raw).sum())

finite = raw[np.isfinite(raw)]

print("\nRAW SIGNAL AUDIT")
print("-" * 40)

print("Jumlah NaN:", n_nan)
print("Jumlah Inf:", n_inf)

if len(finite) > 0:
    print("Minimum:", np.min(finite))
    print("Maximum:", np.max(finite))
    print("Mean:", np.mean(finite))
    print("Standard deviation:", np.std(finite))

# Audit sampling interval
dt = np.diff(t)

if len(dt) > 0:
    print("Median sampling interval:",
          np.median(dt))

print("Regular sampling:", rec.regular)
print("Sampling frequency:", rec.fs)

# Sample-and-hold repeat pada data asli
if len(raw) > 1:
    raw_repeat_pct = float(
        100 * np.mean(
            (raw[1:] == raw[:-1])
            & np.isfinite(raw[1:])
            & np.isfinite(raw[:-1])
        )
    )
else:
    raw_repeat_pct = 0.0

print("Raw repeated samples (%):",
      raw_repeat_pct)

# ==========================================
# 4. SIGNAL CLEANING
# ==========================================

# Sentinel -5000 hanya untuk Calibration
sentinel = -5000 if dataset == "calibration" else None

cleaned, audit = clean(
    raw,
    sentinel=sentinel,
    max_gap=max_gap,
    spike_sigma=spike_sigma
)

print("\nCLEANING AUDIT")
print("-" * 40)

for key, value in audit.items():
    print(f"{key}: {value}")

# ==========================================
# 5. DETEKSI TITIK YANG BERUBAH
# ==========================================

changed = ~np.isclose(
    raw,
    cleaned,
    rtol=0,
    atol=0,
    equal_nan=True
)

corrected = changed & np.isfinite(cleaned)

print("\nJumlah titik direkonstruksi:",
      corrected.sum())

# Selisih raw dengan cleaned
correction = raw - cleaned

if audit["excluded"]:
    print("\nWARNING:")
    print("Masih terdapat nilai tidak valid.")
    print("Sinyal belum siap untuk filtering.")
else:
    print("\nSTATUS: CLEANING BERHASIL")
    print("Sinyal finite dan siap diperiksa")
    print("untuk tahap filtering.")

# ==========================================
# 6. VISUALISASI
# ==========================================

fig, ax = plt.subplots(
    3,
    1,
    figsize=(12, 9),
    sharex=True
)

# Grafik 1: Raw Signal
ax[0].plot(
    t,
    raw,
    color="#647D96",
    linewidth=1,
    label="Raw Signal"
)

ax[0].set_title("1. Raw Signal")
ax[0].set_ylabel("Sensor Response")
ax[0].legend()
ax[0].grid(True, alpha=0.25)

# Grafik 2: Raw vs Cleaned
ax[1].plot(
    t,
    raw,
    color="#91A4B9",
    linewidth=1,
    alpha=0.6,
    label="Raw"
)

ax[1].plot(
    t,
    cleaned,
    color="#199DE2",
    linewidth=1.2,
    label="Cleaned"
)

# Marker nilai yang direkonstruksi
ax[1].scatter(
    t[corrected],
    cleaned[corrected],
    color="red",
    s=18,
    zorder=5,
    label="Corrected Points"
)

ax[1].set_title("2. Raw vs Cleaned")
ax[1].set_ylabel("Sensor Response")
ax[1].legend()
ax[1].grid(True, alpha=0.25)

# Grafik 3: Cleaning Correction
ax[2].plot(
    t,
    correction,
    color="#E48B35",
    linewidth=1,
    label="Raw - Cleaned"
)

ax[2].axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=0.8
)

ax[2].set_title("3. Cleaning Correction")
ax[2].set_xlabel("Time (seconds)")
ax[2].set_ylabel("Difference")
ax[2].legend()
ax[2].grid(True, alpha=0.25)

fig.suptitle(
    f"Data Quality and Cleaning - {sensor}",
    fontsize=14,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

# ==========================================
# 7. EXPORT HASIL
# ==========================================

export_dir = ROOT / "exports" / "learning"

export_dir.mkdir(
    parents=True,
    exist_ok=True
)

# Export PNG 300 DPI
fig.savefig(
    export_dir / "02_beef_cleaning.png",
    dpi=300,
    facecolor="white"
)

# Export SVG
fig.savefig(
    export_dir / "02_beef_cleaning.svg"
)

# Export CSV
table = pd.DataFrame({
    "time_seconds": t,
    "raw": raw,
    "cleaned": cleaned,
    "corrected": corrected,
    "cleaning_correction": correction
})

table.to_csv(
    export_dir / "02_beef_cleaning.csv",
    index=False
)

# Export audit JSON
report = {
    "dataset": dataset,
    "recording": rec.id,
    "sensor": str(sensor),
    "n_samples": len(raw),
    "n_nan": n_nan,
    "n_inf": n_inf,
    "raw_repeat_pct": raw_repeat_pct,
    "max_gap": max_gap,
    "spike_sigma": spike_sigma,
    "audit": audit
}

with open(
    export_dir / "02_beef_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\nEXPORT BERHASIL")
print("Lokasi:", export_dir)

plt.show()
