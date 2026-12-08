
from pathlib import Path

import numpy as np
import json

from backend.data import Registry
from backend.worker import Worker


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Datasets"
EXPORT_DIR = ROOT / "exports" / "learning" / "15b_frequency_test"

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

registry = Registry(str(DATA_ROOT))
worker = Worker(str(DATA_ROOT))

dataset = "beef"
recording = registry.entries(dataset)[0]
channel = 0

checks = {}
results = {}

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 15B - FREQUENCY WORKER VALIDATION")
print("=" * 65)

print("Dataset:", dataset)
print("Recording:", recording)
print("Channel:", channel)


# ==========================================
# 2. CHECK ORIGINAL SIGNAL
# ==========================================

rec = registry.load(dataset, recording)

print("\nSIGNAL INFORMATION")
print("Number of samples:", len(rec.raw))
print("Axis unit:", rec.unit)
print("Regular sampling:", rec.regular)
print("Sampling frequency:", rec.fs)
print("Capabilities:", rec.capabilities)

checks["regular_sampling"] = bool(rec.regular)
checks["valid_sampling_frequency"] = bool(
    rec.fs is not None and rec.fs > 0
)


# ==========================================
# 3. TEST FFT AND WELCH PSD
# ==========================================

for action in ["fft", "welch"]:

    print("\n" + "=" * 65)
    print("TEST:", action.upper())
    print("=" * 65)

    request = {
        "action": action,
        "dataset": dataset,
        "recording": recording,
        "channel": channel,
        "params": {},
        "request_id": 1,
        "dataset_generation": 1
    }

    try:

        result = worker.call(request)

        print("Response keys:", list(result.keys()))

        spectrum = result.get("spectrum", {})

        print("Spectrum keys:", list(spectrum.keys()))

        frequency = np.asarray(
            spectrum.get("f", []),
            dtype=float
        )

        amplitude = np.asarray(
            spectrum.get("amplitude", []),
            dtype=float
        )

        psd = np.asarray(
            spectrum.get("psd", []),
            dtype=float
        )

        values = amplitude if action == "fft" else psd

        print("Frequency points:", len(frequency))
        print("Amplitude points:", len(amplitude))
        print("PSD points:", len(psd))

        print(
            "Physical resolution:",
            spectrum.get("physical_resolution")
        )

        print(
            "Grid spacing:",
            spectrum.get("grid_spacing")
        )

        print(
            "Parseval error:",
            spectrum.get("parseval_error")
        )

        checks[f"{action}_response"] = True

        checks[f"{action}_frequency_available"] = bool(
            frequency.size > 0
        )

        checks[f"{action}_values_available"] = bool(
            values.size > 0
        )

        checks[f"{action}_matching_dimensions"] = bool(
            frequency.size > 0
            and len(frequency) == len(values)
        )

        checks[f"{action}_finite_values"] = bool(
            values.size > 0
            and np.all(np.isfinite(values))
            and np.all(np.isfinite(frequency))
        )

        checks[f"{action}_nyquist"] = bool(
            frequency.size > 0
            and rec.fs is not None
            and np.min(frequency) >= -1e-10
            and np.max(frequency) <= rec.fs / 2 + 1e-10
        )

        if action == "fft":

            parseval = spectrum.get("parseval_error")

            checks["fft_parseval"] = bool(
                parseval is not None
                and np.isfinite(parseval)
                and abs(parseval) < 1e-8
            )

        results[action] = {
            "response_keys": list(result.keys()),
            "spectrum_keys": list(spectrum.keys()),
            "frequency_points": len(frequency),
            "amplitude_points": len(amplitude),
            "psd_points": len(psd)
        }

    except Exception as exc:

        checks[f"{action}_response"] = False

        results[action] = {
            "error": str(exc)
        }

        print("ERROR:", exc)


# ==========================================
# 4. CAPABILITY GUARD
# ==========================================

print("\nCAPABILITY GUARD")

try:

    worker.call({
        "action": "fft",
        "dataset": "fruit",
        "recording": registry.entries("fruit")[0],
        "channel": 0,
        "params": {}
    })

    checks["fruit_fft_blocked"] = False

except ValueError as exc:

    print("Fruit FFT rejected:", exc)

    checks["fruit_fft_blocked"] = True

except Exception as exc:

    print("Unexpected error:", exc)

    checks["fruit_fft_blocked"] = False


# ==========================================
# 5. EXPORT VALIDATION
# ==========================================

report = {
    "dataset": dataset,
    "recording": recording,
    "results": results,
    "checks": checks,
    "passed": sum(checks.values()),
    "total": len(checks)
}

output = EXPORT_DIR / "frequency_validation.json"

with open(output, "w", encoding="utf-8") as file:

    json.dump(report, file, indent=4)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("VALIDATION SUMMARY")
print("=" * 65)

for name, passed in checks.items():

    print(
        f"{name:40s}",
        "PASS" if passed else "FAIL"
    )

print("\nValidation:", sum(checks.values()), "/", len(checks))

print("Export:", output)

if all(checks.values()):

    print("SEMUA VALIDASI PASS")

else:

    print("WARNING: FREQUENCY VALIDATION INCOMPLETE")
