import json

import numpy as np

import verify_models


def _make_temp_manifest(tmp_path):
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    npy_path = tmp_path / "sample.npy"
    np.save(npy_path, arr)

    blob_path = tmp_path / "weights.bin"
    blob_bytes = b"pawcare-model-bytes-v1"
    blob_path.write_bytes(blob_bytes)

    manifest = {
        "schema_version": 1,
        "artifacts": [
            {
                "filename": "sample.npy",
                "size_bytes": npy_path.stat().st_size,
                "sha256": verify_models.sha256_file(str(npy_path)),
                "shape": [2, 2],
                "dtype": "float32",
                "has_nan": False,
                "has_inf": False,
            },
            {
                "filename": "weights.bin",
                "size_bytes": len(blob_bytes),
                "sha256": verify_models.sha256_file(str(blob_path)),
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_real_repo_manifest_matches():
    errors = verify_models.verify_manifest()
    assert errors == []
    assert verify_models.main([]) == 0


def test_matching_temp_manifest_passes(tmp_path):
    manifest_path = _make_temp_manifest(tmp_path)
    errors = verify_models.verify_manifest(
        model_dir=str(tmp_path),
        manifest_path=str(manifest_path),
        check_runtime=False,
    )
    assert errors == []
    exit_code = verify_models.main(
        ["--model-dir", str(tmp_path), "--manifest", str(manifest_path), "--skip-runtime"]
    )
    assert exit_code == 0


def test_missing_file_fails(tmp_path):
    manifest_path = _make_temp_manifest(tmp_path)
    (tmp_path / "weights.bin").unlink()

    errors = verify_models.verify_manifest(
        model_dir=str(tmp_path),
        manifest_path=str(manifest_path),
        check_runtime=False,
    )
    assert any("weights.bin" in e and "missing file" in e for e in errors)
    exit_code = verify_models.main(
        ["--model-dir", str(tmp_path), "--manifest", str(manifest_path), "--skip-runtime"]
    )
    assert exit_code == 1


def test_checksum_mismatch_same_size_fails(tmp_path):
    manifest_path = _make_temp_manifest(tmp_path)
    blob_path = tmp_path / "weights.bin"
    original = bytearray(blob_path.read_bytes())
    original[0] ^= 0x01
    blob_path.write_bytes(bytes(original))

    errors = verify_models.verify_manifest(
        model_dir=str(tmp_path),
        manifest_path=str(manifest_path),
        check_runtime=False,
    )
    assert any("weights.bin" in e and "checksum mismatch" in e for e in errors)
    assert not any("size mismatch" in e for e in errors)
    exit_code = verify_models.main(
        ["--model-dir", str(tmp_path), "--manifest", str(manifest_path), "--skip-runtime"]
    )
    assert exit_code == 1


def test_path_traversal_rejected(tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("do not read", encoding="utf-8")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifacts": [
                    {
                        "filename": "../secret.txt",
                        "size_bytes": outside.stat().st_size,
                        "sha256": verify_models.sha256_file(str(outside)),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    errors = verify_models.verify_manifest(
        model_dir=str(model_dir),
        manifest_path=str(manifest_path),
        check_runtime=False,
    )
    assert any("invalid artifact path" in e for e in errors)
