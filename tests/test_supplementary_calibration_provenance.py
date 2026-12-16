import hashlib

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from bosscrafts_model.semantic_calibration_promotion import _verify_dataset_pin
from bosscrafts_model.supplementary_calibration_import import _verify_signature


def test_ed25519_rejects_changed_claim_and_wrong_key():
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    message = b"independent signature verification"
    signature = private.sign(message).hex()
    _verify_signature(public, signature, message)
    with pytest.raises(ValueError, match="authentication failed"):
        _verify_signature(public, signature, b"changed")
    other = Ed25519PrivateKey.generate().public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw
    )
    with pytest.raises(ValueError, match="authentication failed"):
        _verify_signature(other, signature, message)


def test_supplementary_evidence_requires_pin_and_unchanged_files(tmp_path):
    names = {
        "reviewer_registry.json": "reviewer_registry_sha256",
        "review_cohort.json": "cohort_sha256",
        "signed_findings.jsonl": "supplementary_findings_sha256",
    }
    evidence = {}
    for filename in names:
        raw = filename.encode()
        (tmp_path / filename).write_bytes(raw)
        evidence[filename] = hashlib.sha256(raw).hexdigest()
    pin = "a" * 64
    manifest = {
        "manifest_sha256": pin,
        "supplementary_evidence": evidence,
        **{key: evidence[name] for name, key in names.items()},
    }
    with pytest.raises(ValueError, match="pinned dataset manifest"):
        _verify_dataset_pin(tmp_path, manifest, None)
    _verify_dataset_pin(tmp_path, manifest, pin)
    (tmp_path / "signed_findings.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence SHA-256 mismatch"):
        _verify_dataset_pin(tmp_path, manifest, pin)
