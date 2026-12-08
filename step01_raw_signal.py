
from pathlib import Path
from backend.data import Registry

import numpy as np
import matplotlib.pyplot as plt

# 1. Menentukan lokasi dataset
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Datasets"

# 2. Inisialisasi dataset registry
registry = Registry(DATA_ROOT)

# 3. Memilih dataset
dataset = "beef"

# 4. Mengambil daftar rekaman
recordings = registry.entries(dataset)

print("=" * 60)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 01 - RAW SIGNAL")
print("=" * 60)

print("Dataset:", dataset)
print("Jumlah rekaman:", len(recordings))

# 5. Menampilkan seluruh rekaman
for i, name in enumerate(recordings):
    print(f"{i + 1}. {name}")

# 6. Membaca rekaman pertama
rec = registry.load(dataset, recordings[0])

# 7. Menampilkan informasi rekaman
print("\nINFORMASI REKAMAN")
print("Recording ID:", rec.id)
print("Sumber:", rec.source)
print("Dimensi:", rec.raw.shape)
print("Jumlah sampel:", rec.raw.shape[0])
print("Jumlah kanal:", rec.raw.shape[1])
print("Nama kanal:", rec.channels)
print("Satuan sumbu:", rec.unit)
print("Sampling regular:", rec.regular)
print("Sampling frequency:", rec.fs)

# 8. Memilih kanal pertama
channel = 0

t = rec.axis
x = rec.raw[:, channel]

print("\nINFORMASI SINYAL")
print("Sensor:", rec.channels[channel])
print("10 sampel pertama:", x[:10])
print("Jumlah NaN:", np.isnan(x).sum())
print("Jumlah Inf:", np.isinf(x).sum())

# 9. Membuat grafik sinyal mentah
fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    t,
    x,
    color="#647D96",
    linewidth=1.5,
    label="Raw Signal"
)

ax.set_title(
    f"Raw Signal - {rec.channels[channel]}"
)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Sensor Response")

ax.grid(True, alpha=0.25)
ax.legend()

fig.tight_layout()

# 10. Menyimpan grafik 300 DPI
export_dir = ROOT / "exports" / "learning"
export_dir.mkdir(parents=True, exist_ok=True)

output = export_dir / "01_beef_raw_signal.png"

fig.savefig(
    output,
    dpi=300,
    facecolor="white"
)

print("\nGrafik tersimpan di:", output)

plt.show()
