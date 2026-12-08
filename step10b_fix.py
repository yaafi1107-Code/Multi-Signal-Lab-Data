
from pathlib import Path
from datetime import datetime
import ast
import re
import shutil
import textwrap

ROOT = Path(__file__).resolve().parents[1]

TARGET = (
    ROOT / "learning"
    / "step10b_calibration_features.py"
)

if not TARGET.exists():
    raise FileNotFoundError(TARGET)

source = TARGET.read_text(encoding="utf-8-sig")

# Validate the original file.
ast.parse(source)

# ==================================================
# 1. AUTOMATIC BACKUP
# ==================================================

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = TARGET.with_suffix(f".{stamp}.bak")

shutil.copy2(TARGET, backup)

print("Backup:", backup)

# ==================================================
# 2. PATCH HELPERS
# ==================================================

def replace_function(source, name, replacement):
    tree = ast.parse(source)

    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    if len(nodes) != 1:
        raise RuntimeError(
            f"Expected exactly one function: {name}"
        )

    node = nodes[0]
    lines = source.splitlines(keepends=True)

    return (
        "".join(lines[:node.lineno - 1])
        + textwrap.dedent(replacement).strip()
        + "\n\n"
        + "".join(lines[node.end_lineno:])
    )


def replace_once(source, pattern, replacement):
    result, count = re.subn(
        pattern,
        replacement,
        source
    )

    if count != 1:
        raise RuntimeError(
            f"Patch failed. Matches: {count}\n"
            f"Pattern: {pattern}"
        )

    return result


# ==================================================
# 3. REPLACE AXIS VALIDATION
# ==================================================

axis_code = '''
def validate_axis(t, rec):

    t = np.asarray(t, dtype=float)

    if t.ndim != 1 or len(t) < 12:
        raise ValueError("Invalid axis length or shape.")

    finite = bool(np.isfinite(t).all())

    dt = np.diff(t)

    monotonic = bool(
        finite and np.all(dt > 0)
    )

    if not monotonic:
        return None, False

    Ts = float(np.median(dt))

    regular = bool(
        np.allclose(
            dt, Ts,
            rtol=1e-6,
            atol=1e-9
        )
    )

    declared_fs = getattr(rec, "fs", None)

    try:
        declared_fs = float(declared_fs)
    except (TypeError, ValueError):
        declared_fs = None

    spectral_allowed = bool(
        regular
        and bool(getattr(rec, "regular", False))
        and declared_fs is not None
        and np.isclose(declared_fs, EXPECTED_FS)
        and np.isclose(1.0 / Ts, EXPECTED_FS)
    )

    return Ts, spectral_allowed
'''

source = replace_function(
    source,
    "validate_axis",
    axis_code
)

print("Patch 1: Axis validation OK")

# ==================================================
# 4. LIMITED STATISTICAL FEATURES
# ==================================================

limited_code = '''
def limited_statistical_features(raw):

    raw = np.asarray(raw, dtype=float)

    valid_mask = (
        np.isfinite(raw)
        & (raw != SENTINEL)
    )

    observed = raw[valid_mask]

    if len(observed) < 12:
        raise ValueError(
            "Insufficient valid observations."
        )

    # No interpolation or time-domain processing
    # across an unverified sampling axis.

    features = {
        name: np.nan
        for name in FEATURE_NAMES
    }

    features.update({
        "mean": float(np.mean(observed)),
        "median": float(np.median(observed)),
        "std": float(np.std(observed)),
        "variance": float(np.var(observed)),
        "minimum": float(np.min(observed)),
        "maximum": float(np.max(observed)),
        "peak_to_peak": float(np.ptp(observed)),
        "rms": float(
            np.sqrt(np.mean(observed ** 2))
        ),
        "energy": float(
            np.sum(observed ** 2)
        )
    })

    audit = {
        "processing_mode": "OBSERVED_ONLY",
        "n_invalid": int((~valid_mask).sum()),
        "n_observed_used": len(observed),
        "n_corrected": 0,
        "interpolation_performed": False,
        "spectral_allowed": False
    }

    return observed, features, audit
'''

tree = ast.parse(source)

node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "extract_features"
)

lines = source.splitlines(keepends=True)

source = (
    "".join(lines[:node.lineno - 1])
    + textwrap.dedent(limited_code).strip()
    + "\n\n"
    + "".join(lines[node.lineno - 1:])
)

print("Patch 2: Limited features OK")

# ==================================================
# 5. PATCH CHANNEL PROCESSING
# ==================================================

pattern = (
    r"(?m)^([ ]*)cleaned,\s*audit\s*=\s*"
    r"clean_channel\(\s*original\s*\)"
    r"\s*features\s*=\s*extract_features\("
    r"\s*cleaned\s*,\s*feature_axis\s*,"
    r"\s*spectral_allowed\s*\)"
)


def processing_patch(match):
    indent = match.group(1)

    block = """
if spectral_allowed:
    cleaned, audit = clean_channel(original)
    features = extract_features(
        cleaned, feature_axis, True
    )
else:
    cleaned, features, audit = (
        limited_statistical_features(original)
    )

channel_audit["processing_mode"] = (
    "FULL_DSP"
    if spectral_allowed
    else "OBSERVED_ONLY"
)
"""

    return textwrap.indent(
        textwrap.dedent(block).strip(),
        indent
    )


source = replace_once(
    source,
    pattern,
    processing_patch
)

print("Patch 3: Channel processing OK")

# ==================================================
# 6. PATCH CORRECTION COUNT
# ==================================================

pattern = (
    r'(?m)^([ ]*)channel_audit\["n_corrected"\]'
    r"\s*=\s*int\(\s*np.sum\("
    r"\s*mask\s*\|\s*"
    r"\(original\s*!=\s*cleaned\)"
    r"\s*\)\s*\)"
)


def correction_patch(match):
    indent = match.group(1)

    block = """
if spectral_allowed:
    channel_audit["n_corrected"] = int(
        np.sum(mask | (original != cleaned))
    )
else:
    channel_audit["n_corrected"] = 0
"""

    return textwrap.indent(
        textwrap.dedent(block).strip(),
        indent
    )


source = replace_once(
    source,
    pattern,
    correction_patch
)

print("Patch 4: Correction count OK")

# ==================================================
# 7. PATCH EXAMPLE PLOT
# ==================================================

pattern = (
    r"if example is None or \("
    r"\s*mask.any\(\)"
    r'\s*and not example\["mask"\].any\(\)'
    r"\s*\):"
)

source = replace_once(
    source,
    pattern,
    (
        "if spectral_allowed and "
        "(example is None or "
        '(mask.any() and not example["mask"].any())):'
    )
)

print("Patch 5: Plot guard OK")

# ==================================================
# 8. SEPARATE OBSERVED-ONLY FEATURE NAMES
# ==================================================

pattern = (
    r'(?m)^([ ]*)key\s*=\s*\('
    r'\s*f"\{name\}__\{feature_key\}"'
    r'\s*\)'
)


def feature_name_patch(match):
    indent = match.group(1)

    block = """
if not spectral_allowed:
    feature_key = f"{feature_key}_observed_only"

key = f"{name}__{feature_key}"
"""

    return textwrap.indent(
        textwrap.dedent(block).strip(),
        indent
    )


source = replace_once(
    source,
    pattern,
    feature_name_patch
)

print("Patch 6: Feature separation OK")

# ==================================================
# 9. VERIFY SYNTAX BEFORE SAVING
# ==================================================

ast.parse(source)

compile(
    source,
    str(TARGET),
    "exec"
)

# Write only after all patches succeed.

temporary = TARGET.with_suffix(".tmp")

temporary.write_text(
    source,
    encoding="utf-8"
)

temporary.replace(TARGET)

print("=" * 60)
print("STEP 10B PATCH SUCCESS")
print("Syntax validation: PASS")
print("Original source backup: AVAILABLE")
print("Raw dataset: UNCHANGED")
print("FFT on invalid axes: BLOCKED")
print("=" * 60)
