"""Public result integrity and portable-release failure guards."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('scale_release_bundle', ROOT / 'scripts/scale_bundle.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


def test_public_bundle_checksums():
    assert bundle.verify(ROOT) == {'status': 'passed', 'files': 38}


def test_corrupted_gzip_refused_before_loading(tmp_path):
    path = tmp_path / 'published_results/scale_mechanism/summary.json.gz'
    path.parent.mkdir(parents=True)
    raw = gzip.compress(b'{"example": 1}', mtime=0)
    path.write_bytes(raw)
    manifest = tmp_path / 'provenance/scale_release_bundle.json'
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({'files': [{'path': str(path.relative_to(tmp_path)),
        'sha256': hashlib.sha256(raw).hexdigest(),
        'uncompressed_sha256': hashlib.sha256(b'{"example": 1}').hexdigest()}]}))
    assert bundle.load_summary(root=tmp_path) == {'example': 1}
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match='checksum mismatch'):
        bundle.load_summary(root=tmp_path)


def test_unknown_cohort_refused():
    with pytest.raises(ValueError, match='Unknown cohort'):
        bundle.load_summary('pooled_cohort')
