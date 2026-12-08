
from pathlib import Path
from datetime import datetime
import inspect
import json
import time

import numpy as np
import pandas as pd

from backend.worker import Worker
from backend.data import Registry, KEYS


# ==================================================
# 01. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Datasets"

EXPORT_DIR = (
    ROOT / "exports" / "learning" /
    (
        "12_worker_test_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
)

EXPORT_DIR.mkdir(parents=True, exist_ok=False)

checks = {}
results = []
errors = []

print("=" * 65)
print("MULTI SIGNAL LAB DATA V1")
print("STEP 12 - PYTHON JSON WORKER TEST")
print("=" * 65)


# ==================================================
# 02. JSON SERIALIZATION
# ==================================================

def json_safe(value):

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):
        return value if np.isfinite(value) else None

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]

    if isinstance(value, Path):
        return str(value)

    return value


sample = {
    "signal": np.array([1.0, 2.0, np.nan]),
    "mean": np.float64(1.5),
    "count": np.int64(3),
    "valid": np.bool_(True)
}

encoded = json.dumps(
    json_safe(sample),
    allow_nan=False
)

decoded = json.loads(encoded)

checks["json_numpy_serialization"] = (
    decoded["signal"] == [1.0, 2.0, None]
    and decoded["count"] == 3
    and decoded["valid"] is True
)


# ==================================================
# 03. WORKER INITIALIZATION
# ==================================================

start = time.perf_counter()

worker = Worker(str(DATA_ROOT))

initialization_ms = (
    time.perf_counter() - start
) * 1000

checks["worker_initialization"] = (
    worker is not None
)

checks["worker_call_available"] = callable(
    getattr(worker, "call", None)
)

print("\nWorker initialized")
print("Initialization time (ms):", initialization_ms)

print(
    "Worker constructor:",
    inspect.signature(Worker)
)

print(
    "Worker call signature:",
    inspect.signature(worker.call)
)


# ==================================================
# 04. INSPECT EXISTING WORKER PROTOCOL
# ==================================================

worker_source = inspect.getsource(Worker)

(
    EXPORT_DIR / "worker_source.txt"
).write_text(
    worker_source,
    encoding="utf-8"
)

call_source = inspect.getsource(
    Worker.call
)

(
    EXPORT_DIR / "worker_call_protocol.txt"
).write_text(
    call_source,
    encoding="utf-8"
)

print("\nWORKER CALL PROTOCOL")
print("-" * 65)
print(call_source)


# ==================================================
# 05. DATASET REGISTRY TEST
# ==================================================

registry = Registry(str(DATA_ROOT))

for index, key in enumerate(KEYS, start=1):

    start = time.perf_counter()

    try:

        ids = registry.entries(key)

        if not ids:
            raise ValueError("No recordings found")

        rec = registry.load(
            key,
            ids[0]
        )

        payload = {
            "dataset": key,
            "recording": str(ids[0]),
            "n_recordings": len(ids),
            "n_samples": len(rec.raw),
            "n_channels": len(rec.channels),
            "channels": rec.channels,
            "unit": rec.unit,
            "regular": rec.regular,
            "fs": rec.fs,
            "capabilities": rec.capabilities
        }

        encoded = json.dumps(
            json_safe(payload),
            allow_nan=False
        )

        decoded = json.loads(encoded)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        results.append({
            "dataset": key,
            "recordings": len(ids),
            "samples": len(rec.raw),
            "channels": len(rec.channels),
            "unit": rec.unit,
            "regular": bool(rec.regular),
            "execution_time_ms": elapsed_ms,
            "status": "PASS"
        })

        checks[f"registry_{key}"] = (
            decoded["n_samples"] > 0
            and decoded["n_channels"] > 0
            and not rec.raw.flags.writeable
        )

        print(
            f"[{index:02d}]",
            key,
            "PASS",
            f"{elapsed_ms:.2f} ms"
        )

    except Exception as exc:

        checks[f"registry_{key}"] = False

        errors.append({
            "dataset": key,
            "error": str(exc)
        })

        print(
            f"[{index:02d}]",
            key,
            "FAIL",
            str(exc)
        )


# ==================================================
# 06. RESTRICTED CAPABILITY TEST
# ==================================================

blocked = False

try:

    recording = registry.entries(
        "explosives"
    )[0]

    worker.call({
        "action": "features",
        "dataset": "explosives",
        "recording": recording
    })

except ValueError:

    blocked = True

checks["restricted_features_blocked"] = blocked


# ==================================================
# 07. REQUEST GENERATION TEST
# ==================================================

def accept_response(
    response,
    active_generation,
    active_request
):

    return (
        response.get("dataset_generation")
        == active_generation
        and response.get("request_id")
        == active_request
    )


current_response = {
    "request_id": 15,
    "dataset_generation": 3,
    "ok": True
}

old_response = {
    "request_id": 14,
    "dataset_generation": 2,
    "ok": True
}

old_same_generation = {
    "request_id": 14,
    "dataset_generation": 3,
    "ok": True
}

checks["current_response_accepted"] = (
    accept_response(
        current_response, 3, 15
    )
)

checks["old_dataset_response_rejected"] = (
    not accept_response(
        old_response, 3, 15
    )
)

checks["old_request_response_rejected"] = (
    not accept_response(
        old_same_generation, 3, 15
    )
)


# ==================================================
# 08. EXPORT RESULTS
# ==================================================

pd.DataFrame(results).to_csv(
    EXPORT_DIR / "worker_dataset_inventory.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["dataset", "error"]
).to_csv(
    EXPORT_DIR / "worker_errors.csv",
    index=False
)

summary = {
    "stage": "12_worker_test",
    "initialization_time_ms": initialization_ms,
    "datasets_available": len(KEYS),
    "datasets_loaded": len(results),
    "validation": checks,
    "errors": errors
}

with open(
    EXPORT_DIR / "worker_test_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        json_safe(summary),
        file,
        indent=4,
        allow_nan=False
    )


# ==================================================
# 09. FINAL VALIDATION
# ==================================================

print("\nMATHEMATICAL AND PROTOCOL VALIDATION")
print("-" * 65)

for name, passed in checks.items():

    print(
        name,
        "PASS" if passed else "FAIL"
    )

print("\nValidation:",
      sum(checks.values()),
      "/",
      len(checks))

print("Datasets loaded:", len(results))
print("Export directory:", EXPORT_DIR)

if all(checks.values()):
    print("SEMUA VALIDASI PASS")
else:
    print("WARNING: VALIDATION INCOMPLETE")
