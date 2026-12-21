"""Verify PawCare ML model and reference artifacts against model/manifest.json.

Read-only integrity check: validates presence, byte size, SHA-256 checksum,
NumPy array schema/finiteness, and (when onnxruntime is installed) ONNX
input/output signatures. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any

import numpy as np

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
DEFAULT_MANIFEST_NAME = "manifest.json"
HASH_CHUNK_BYTES = 1 << 20


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_artifact_path(model_dir: str, rel_name: str) -> str | None:
    if not rel_name or os.path.isabs(rel_name):
        return None
    base = os.path.abspath(model_dir)
    candidate = os.path.abspath(os.path.join(base, rel_name))
    try:
        common = os.path.commonpath([base, candidate])
    except ValueError:
        return None
    if common != base or candidate == base:
        return None
    return candidate


def _check_npy(path: str, entry: dict[str, Any], errors: list[str]) -> None:
    name = entry["filename"]
    expected_shape = entry.get("shape")
    expected_dtype = entry.get("dtype")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        errors.append(f"{name}: failed to load .npy array ({exc})")
        return

    if expected_shape is not None and list(arr.shape) != list(expected_shape):
        errors.append(
            f"{name}: shape mismatch (expected {expected_shape}, got {list(arr.shape)})"
        )
    if expected_dtype is not None and str(arr.dtype) != str(expected_dtype):
        errors.append(
            f"{name}: dtype mismatch (expected {expected_dtype}, got {arr.dtype})"
        )
    if entry.get("has_nan") is False and bool(np.isnan(arr).any()):
        errors.append(f"{name}: unexpected NaN values detected")
    if entry.get("has_inf") is False and bool(np.isinf(arr).any()):
        errors.append(f"{name}: unexpected Inf values detected")


def _normalize_tensor_spec(io_obj: Any) -> dict[str, Any]:
    return {
        "name": io_obj.name,
        "type": io_obj.type,
        "shape": list(io_obj.shape),
    }


def _check_onnx_runtime(path: str, entry: dict[str, Any], errors: list[str]) -> None:
    name = entry["filename"]
    try:
        import onnxruntime as ort
    except ImportError:
        errors.append(f"{name}: onnxruntime is not installed; cannot verify ONNX signature")
        return

    try:
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as exc:
        errors.append(f"{name}: failed to load ONNX session ({exc})")
        return

    actual_inputs = [_normalize_tensor_spec(i) for i in session.get_inputs()]
    actual_outputs = [_normalize_tensor_spec(o) for o in session.get_outputs()]

    expected_inputs = entry.get("inputs")
    if expected_inputs is not None and actual_inputs != expected_inputs:
        errors.append(
            f"{name}: ONNX inputs mismatch (expected {expected_inputs}, got {actual_inputs})"
        )
    expected_outputs = entry.get("outputs")
    if expected_outputs is not None and actual_outputs != expected_outputs:
        errors.append(
            f"{name}: ONNX outputs mismatch (expected {expected_outputs}, got {actual_outputs})"
        )


def verify_manifest(
    model_dir: str = DEFAULT_MODEL_DIR,
    manifest_path: str | None = None,
    check_runtime: bool = True,
) -> list[str]:
    """Verify all artifacts listed in the manifest. Returns a list of error strings."""
    if manifest_path is None:
        manifest_path = os.path.join(model_dir, DEFAULT_MANIFEST_NAME)

    if not os.path.isfile(manifest_path):
        return [f"Manifest not found: {manifest_path}"]

    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception as exc:
        return [f"Failed to parse manifest {manifest_path}: {exc}"]

    if not isinstance(manifest, dict):
        return ["Manifest root must be a JSON object"]

    if "schema_version" not in manifest:
        return ["Manifest missing required field: schema_version"]

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return ["Manifest must contain a non-empty 'artifacts' list"]

    errors: list[str] = []
    onnx_to_check: list[tuple[str, dict[str, Any]]] = []
    failed_files: set[str] = set()

    for idx, entry in enumerate(artifacts):
        if not isinstance(entry, dict):
            errors.append(f"artifacts[{idx}]: entry must be a JSON object")
            continue

        rel_name = entry.get("filename")
        if not isinstance(rel_name, str) or not rel_name:
            errors.append(f"artifacts[{idx}]: missing required string field 'filename'")
            continue

        expected_size = entry.get("size_bytes")
        expected_sha256 = entry.get("sha256")
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size < 0:
            errors.append(f"{rel_name}: missing or invalid integer 'size_bytes'")
            failed_files.add(rel_name)
            continue
        if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
            errors.append(f"{rel_name}: missing or invalid 'sha256'")
            failed_files.add(rel_name)
            continue

        path = _resolve_artifact_path(model_dir, rel_name)
        if path is None:
            errors.append(f"{rel_name}: invalid artifact path (must stay inside model_dir)")
            failed_files.add(rel_name)
            continue

        if not os.path.isfile(path):
            errors.append(f"{rel_name}: missing file")
            failed_files.add(rel_name)
            continue

        actual_size = os.path.getsize(path)
        if actual_size != expected_size:
            errors.append(
                f"{rel_name}: size mismatch (expected {expected_size} bytes, got {actual_size} bytes)"
            )
            failed_files.add(rel_name)

        actual_sha256 = sha256_file(path)
        if actual_sha256.lower() != expected_sha256.lower():
            errors.append(
                f"{rel_name}: checksum mismatch (expected {expected_sha256}, got {actual_sha256})"
            )
            failed_files.add(rel_name)

        if rel_name.endswith(".npy"):
            _check_npy(path, entry, errors)
        elif rel_name.endswith(".onnx") and check_runtime:
            onnx_to_check.append((path, entry))

    # Defer ONNX session loading until all companion external data files are checked.
    for path, entry in onnx_to_check:
        name = entry["filename"]
        if name in failed_files:
            continue
        ext_files = entry.get("external_data_files") or []
        if any(ext in failed_files for ext in ext_files):
            errors.append(
                f"{name}: skipping ONNX runtime check because external data file failed verification ({ext_files})"
            )
            continue
        _check_onnx_runtime(path, entry, errors)

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify PawCare ML model and OOD reference artifacts against manifest.json."
    )
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="Directory containing model files (default: backend/model).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to manifest JSON (default: <model-dir>/manifest.json).",
    )
    parser.add_argument(
        "--skip-runtime",
        action="store_true",
        help="Skip loading ONNX sessions with onnxruntime.",
    )
    args = parser.parse_args(argv)

    errors = verify_manifest(
        model_dir=args.model_dir,
        manifest_path=args.manifest,
        check_runtime=not args.skip_runtime,
    )
    if errors:
        print("Model artifact verification FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Model artifact verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
