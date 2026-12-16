"""Import independently attested V10 calibration findings; never infer labels.

The registry is canonical JSON with schema_version, selection_protocol_sha256,
and reviewers (objects containing reviewer_id, public_key_hex, key_sha256).
Its raw SHA-256 and the base manifest's content SHA-256 must be pinned out of
band. Reviewers retain their Ed25519 private keys independently. Registry
administration and reviewer independence must be verified outside this process.

The independently pinned pre-review cohort is canonical JSON containing
schema_version, selection_protocol_sha256, base_manifest_sha256, and members.
Each member contains source_split, document_id, record_index, canonical_sha256,
record_sha256 and audit_receipt_sha256, without a label. The cohort hash must
be recorded independently before review; a hash alone cannot establish timing
or unbiased selection. Every member must receive exactly one finding.

Findings are canonical JSONL objects with schema_version, source_split,
document_id, record_index, canonical_sha256, record_sha256,
audit_receipt_sha256, decision, selection_protocol_sha256, cohort_sha256,
and attestations.
Each of exactly two attestations contains reviewer_id, notes and signature_hex.
The signature is Ed25519 over canonical UTF-8 JSON (no newline) of all finding
fields except attestations plus reviewer_id and notes. record_sha256 hashes
the canonical UTF-8 JSON record without a newline. Decisions must be based on
independent external review; the importer does not provide signing or labels.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

from .audited_semantic_calibration_dataset import (
    AuditedSemanticCalibrationDatasetBuilder,
)
from .bcnlt_source_pipeline import (
    CURRENT_RUNTIME_SPEC_SHA256,
    PARSER_RUNTIME_IDENTITY_SHA256,
)
from .resumable_training_semantic_audit import ResumableTrainingSemanticAudit
from .semantic_calibration_dataset import SemanticCalibrationDatasetBuilder
from .training_eligibility import AuditedTrainingEligibilityBuilder

DATASET_SCHEMA = "bosscrafts-semantic-calibration-dataset-v1"
OBSERVATION_SCHEMA = "bosscrafts-semantic-uncertainty-observation-v1"
REGISTRY_SCHEMA = "bosscrafts-v10-calibration-reviewer-registry-v2"
FINDING_SCHEMA = "bosscrafts-v10-supplementary-calibration-finding-v2"
COHORT_SCHEMA = "bosscrafts-v10-calibration-cohort-v1"
_MEMBER_FIELDS = {
    "source_split",
    "document_id",
    "record_index",
    "canonical_sha256",
    "record_sha256",
    "audit_receipt_sha256",
}


def _json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _object(raw: bytes, name: str, *, newline: bool = False) -> dict[str, Any]:
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid {name} JSON") from exc
    if type(obj) is not dict or raw != _json(obj) + (b"\n" if newline else b""):
        raise ValueError(f"{name} must be canonical JSON")
    return obj


def _manifest(root: Path, expected: str) -> dict[str, Any]:
    obj = _object((root / "manifest.json").read_bytes(), "base manifest", newline=True)
    unsigned = dict(obj)
    claimed = unsigned.pop("manifest_sha256", None)
    if (
        not _digest(expected)
        or claimed != expected
        or _sha(_json(unsigned)) != expected
    ):
        raise ValueError("base manifest identity mismatch")
    if (
        obj.get("schema_version") != DATASET_SCHEMA
        or obj.get("parser_runtime_identity_sha256") != PARSER_RUNTIME_IDENTITY_SHA256
    ):
        raise ValueError("base manifest runtime/schema mismatch")
    if set(obj.get("expected_languages", [])) != set(CURRENT_RUNTIME_SPEC_SHA256):
        raise ValueError("base language inventory mismatch")
    return obj


def _registry(path: Path, expected: str) -> tuple[str, dict[str, bytes], bytes]:
    raw = path.read_bytes()
    if not _digest(expected) or _sha(raw) != expected:
        raise ValueError("reviewer registry identity mismatch")
    obj = _object(raw, "reviewer registry", newline=True)
    if (
        set(obj) != {"schema_version", "selection_protocol_sha256", "reviewers"}
        or obj["schema_version"] != REGISTRY_SCHEMA
        or not _digest(obj["selection_protocol_sha256"])
        or type(obj["reviewers"]) is not list
    ):
        raise ValueError("invalid reviewer registry")
    keys: dict[str, bytes] = {}
    fingerprints: set[str] = set()
    for reviewer in obj["reviewers"]:
        if type(reviewer) is not dict or set(reviewer) != {
            "reviewer_id",
            "public_key_hex",
            "key_sha256",
        }:
            raise ValueError("invalid reviewer entry")
        rid, public_hex, fingerprint = (
            reviewer[k] for k in ("reviewer_id", "public_key_hex", "key_sha256")
        )
        if (
            type(rid) is not str
            or not rid.strip()
            or type(public_hex) is not str
            or len(public_hex) != 64
            or any(c not in "0123456789abcdef" for c in public_hex)
            or not _digest(fingerprint)
            or rid in keys
            or fingerprint in fingerprints
        ):
            raise ValueError("reviewer identities and keys must be distinct")
        key = bytes.fromhex(public_hex)
        if _sha(key) != fingerprint:
            raise ValueError(f"reviewer key fingerprint mismatch: {rid}")
        keys[rid] = key
        fingerprints.add(fingerprint)
    if len(keys) < 2:
        raise ValueError("at least two independent reviewer keys are required")
    return obj["selection_protocol_sha256"], keys, raw


def _cohort(
    path: Path, expected: str, protocol: str, base_sha256: str
) -> tuple[set[bytes], bytes]:
    raw = path.read_bytes()
    if not _digest(expected) or _sha(raw) != expected:
        raise ValueError("pre-review cohort identity mismatch")
    obj = _object(raw, "pre-review cohort", newline=True)
    if (
        set(obj)
        != {
            "schema_version",
            "selection_protocol_sha256",
            "base_manifest_sha256",
            "members",
        }
        or obj["schema_version"] != COHORT_SCHEMA
        or obj["selection_protocol_sha256"] != protocol
        or obj["base_manifest_sha256"] != base_sha256
        or type(obj["members"]) is not list
        or not obj["members"]
    ):
        raise ValueError("invalid pre-review cohort")
    members: set[bytes] = set()
    locations: set[tuple[str, str, int]] = set()
    for member in obj["members"]:
        if (
            type(member) is not dict
            or set(member) != _MEMBER_FIELDS
            or member["source_split"] not in ("validation", "test")
            or type(member["document_id"]) is not str
            or not member["document_id"].strip()
            or type(member["record_index"]) is not int
            or member["record_index"] < 0
            or not all(
                _digest(member[k])
                for k in ("canonical_sha256", "record_sha256", "audit_receipt_sha256")
            )
        ):
            raise ValueError("invalid pre-review cohort member")
        location = (
            member["source_split"],
            member["document_id"],
            member["record_index"],
        )
        if location in locations:
            raise ValueError("duplicate pre-review cohort member")
        locations.add(location)
        members.add(_json(member))
    return members, raw


def _verify_signature(key: bytes, signature: str, message: bytes) -> None:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise ValueError("Ed25519 verification requires cryptography") from exc
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(bytes.fromhex(signature), message)
    except (InvalidSignature, ValueError) as exc:
        raise ValueError("reviewer attestation authentication failed") from exc


def _connect(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise ValueError(f"source database missing: {path}")
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    con.execute("PRAGMA query_only=ON")
    return con


class _FrozenSplit:
    def __init__(
        self, split: str, admission: Path, audit: Path, manifest: dict[str, Any]
    ) -> None:
        self.split = split
        self.admission = _connect(admission)
        try:
            self.audit = _connect(audit)
        except BaseException:
            self.admission.close()
            raise
        try:
            am = dict(self.admission.execute("SELECT key,value FROM metadata"))
            tm = dict(self.audit.execute("SELECT key,value FROM metadata"))
            AuditedSemanticCalibrationDatasetBuilder._validate_metadata(
                am, tm, source_split=split
            )
            admission_id = ResumableTrainingSemanticAudit._admission_identity(
                self.admission, am
            )
            audit_id = AuditedTrainingEligibilityBuilder._audit_identity(self.audit, tm)
            if (
                admission_id
                != manifest.get(f"source_{split}_admission_identity_sha256")
                or audit_id != manifest.get(f"source_{split}_audit_identity_sha256")
                or admission_id != tm.get("source_admission_identity_sha256")
            ):
                raise ValueError(f"{split} frozen source identity mismatch")
            self.document_ids = {
                r[0]
                for r in self.admission.execute("SELECT document_id FROM documents")
            }
            self.cache: OrderedDict[str, tuple[Any, ...]] = OrderedDict()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.admission.close()
        self.audit.close()

    def record(
        self, doc: str, index: int
    ) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]:
        if type(doc) is not str or not doc or type(index) is not int or index < 0:
            raise ValueError("invalid document or record index")
        if doc not in self.cache:
            cur = self.audit.execute(
                "SELECT * FROM documents WHERE document_id=?", (doc,)
            )
            raw = cur.fetchone()
            if raw is None:
                raise ValueError("audit document absent")
            row = dict(zip((str(c[0]) for c in cur.description), raw, strict=True))
            source = self.admission.execute(
                """SELECT document_id,status,canonical_sha256,
                semantic_record_count,canonical_jsonl_zlib,semantic_ids_zlib,language,
                parser_runtime_identity_sha256,reason_code,detail FROM documents WHERE document_id=?""",
                (doc,),
            ).fetchone()
            if (
                source is None
                or source[1] != "admitted"
                or row["source_status"] != "admitted"
                or source[6] != row["language"]
                or source[7] != PARSER_RUNTIME_IDENTITY_SHA256
            ):
                raise ValueError("record is not an admitted frozen document")
            AuditedTrainingEligibilityBuilder._verify_admitted_receipt(row, source)
            findings = self.audit.execute(
                """SELECT record_index,review_id,gate,codes_json,evidence_json
                FROM findings WHERE document_id=? ORDER BY record_index,gate""",
                (doc,),
            ).fetchall()
            mapping, doc_codes, count = (
                AuditedSemanticCalibrationDatasetBuilder._validate_findings(
                    findings, document_id=doc, semantic_record_count=int(source[3])
                )
            )
            if (
                doc_codes
                or count != row["finding_count"]
                or len(mapping) != row["failed_record_count"]
            ):
                raise ValueError(
                    "document has unavailable or inconsistent audit evidence"
                )
            records = AuditedSemanticCalibrationDatasetBuilder._canonical_records(
                source[4], source[2], source[3]
            )
            self.cache[doc] = (row, source, mapping, records)
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(doc)
        row, source, mapping, records = self.cache[doc]
        if index >= len(records):
            raise ValueError("record index outside frozen document")
        return (
            row,
            {"canonical_sha256": source[2], "record": records[index]},
            mapping.get(index, ()),
        )


def import_supplementary_calibration(
    *,
    base: str | Path,
    base_manifest_sha256: str,
    registry: str | Path,
    registry_sha256: str,
    cohort: str | Path,
    cohort_sha256: str,
    findings: str | Path,
    validation_admission: str | Path,
    validation_audit: str | Path,
    test_admission: str | Path,
    test_audit: str | Path,
    output: str | Path,
) -> str:
    """Validate all input and atomically publish a new promotion-compatible dataset.

    Existing output is never overwritten. Files are staged beside the destination;
    the manifest is written last and the completed directory is renamed into place.
    """
    base_path, out = Path(base).resolve(), Path(output).resolve()
    if out.exists():
        raise ValueError("output already exists")
    manifest = _manifest(base_path, base_manifest_sha256)
    protocol, keys, registry_raw = _registry(Path(registry), registry_sha256)
    cohort_members, cohort_raw = _cohort(
        Path(cohort), cohort_sha256, protocol, base_manifest_sha256
    )
    reviewed_members: set[bytes] = set()
    splits: dict[str, _FrozenSplit] = {}
    try:
        splits["validation"] = _FrozenSplit(
            "validation", Path(validation_admission), Path(validation_audit), manifest
        )
        splits["test"] = _FrozenSplit(
            "test", Path(test_admission), Path(test_audit), manifest
        )
        if splits["validation"].document_ids & splits["test"].document_ids:
            raise ValueError("frozen validation and test document identities overlap")
        rows: dict[str, list[dict[str, Any]]] = {"validation": [], "test": []}
        seen: set[str] = set()

        def resolve(
            split: str, doc: str, index: int
        ) -> tuple[str, dict[str, Any], dict[str, Any], tuple[str, ...]]:
            if split not in splits:
                raise ValueError("only frozen validation/test sources are allowed")
            audit_row, source, codes = splits[split].record(doc, index)
            identity = {
                "source_split": split,
                "document_id": doc,
                "record_index": index,
                "canonical_sha256": source["canonical_sha256"],
                "audit_receipt_sha256": audit_row["receipt_sha256"],
            }
            return _sha(_json(identity)), audit_row, source, codes

        for split, prefix in (("validation", "calibration"), ("test", "heldout")):
            if manifest.get(f"{prefix}_file") != f"{prefix}_observations.jsonl":
                raise ValueError("unexpected base observation path")
            raw = (base_path / f"{prefix}_observations.jsonl").read_bytes()
            if _sha(raw) != manifest.get(f"{prefix}_sha256"):
                raise ValueError("base observations hash mismatch")
            lines = raw.splitlines(keepends=True)
            if len(lines) != manifest.get(f"{prefix}_count"):
                raise ValueError("base observation count mismatch")
            for line in lines:
                item = _object(line, "base observation", newline=True)
                sid, audit_row, source, codes = resolve(
                    split, item["document_id"], item["record_index"]
                )
                if (
                    item.get("schema_version") != OBSERVATION_SCHEMA
                    or item.get("source_split") != split
                    or item.get("sample_id") != sid
                    or sid in seen
                    or item.get("review_id")
                    != f"{item['document_id']}:{item['record_index']}"
                    or item.get("language") != audit_row["language"]
                    or item.get("parser_runtime_identity_sha256")
                    != PARSER_RUNTIME_IDENTITY_SHA256
                    or item.get("audit_receipt_sha256") != audit_row["receipt_sha256"]
                    or item.get("audit_finding_codes") != list(codes)
                    or item.get("decision") != ("reject" if codes else "keep")
                    or item.get("incorrect") is not bool(codes)
                    or item.get("raw_uncertainty")
                    != SemanticCalibrationDatasetBuilder._raw_uncertainty(
                        source["record"]
                    )
                ):
                    raise ValueError("base observation differs from frozen audit")
                seen.add(sid)
                rows[split].append(item)

        raw_findings = Path(findings).read_bytes()
        for line in raw_findings.splitlines(keepends=True):
            finding = _object(line, "supplementary finding", newline=True)
            required = {
                "schema_version",
                "source_split",
                "document_id",
                "record_index",
                "canonical_sha256",
                "record_sha256",
                "audit_receipt_sha256",
                "decision",
                "selection_protocol_sha256",
                "cohort_sha256",
                "attestations",
            }
            if (
                set(finding) != required
                or finding["schema_version"] != FINDING_SCHEMA
                or finding["selection_protocol_sha256"] != protocol
                or finding["cohort_sha256"] != cohort_sha256
                or finding["decision"] not in ("keep", "reject")
            ):
                raise ValueError("invalid supplementary finding schema or policy")
            member = _json({key: finding[key] for key in _MEMBER_FIELDS})
            if member not in cohort_members or member in reviewed_members:
                raise ValueError("finding is outside the cohort or duplicated")
            split = finding["source_split"]
            sid, audit_row, source, codes = resolve(
                split, finding["document_id"], finding["record_index"]
            )
            if codes and finding["decision"] == "keep":
                raise ValueError("keep contradicts an existing audit finding")
            if (
                sid in seen
                or finding["canonical_sha256"] != source["canonical_sha256"]
                or finding["record_sha256"] != _sha(_json(source["record"]))
                or finding["audit_receipt_sha256"] != audit_row["receipt_sha256"]
            ):
                raise ValueError("duplicate or mismatched supplementary record lineage")
            attestations = finding["attestations"]
            if type(attestations) is not list or len(attestations) != 2:
                raise ValueError("two independent attestations required")
            reviewers: set[str] = set()
            evidence: list[str] = []
            claim = {k: v for k, v in finding.items() if k != "attestations"}
            for att in attestations:
                if type(att) is not dict or set(att) != {
                    "reviewer_id",
                    "notes",
                    "signature_hex",
                }:
                    raise ValueError("invalid attestation fields")
                rid, notes, signature = (
                    att["reviewer_id"], att["notes"], att["signature_hex"]
                )
                if (
                    type(rid) is not str
                    or rid not in keys
                    or rid in reviewers
                    or type(notes) is not str
                    or not notes.strip()
                    or type(signature) is not str
                    or len(signature) != 128
                    or any(c not in "0123456789abcdef" for c in signature)
                ):
                    raise ValueError("invalid or repeated reviewer attestation")
                _verify_signature(
                    keys[rid],
                    signature,
                    _json({**claim, "reviewer_id": rid, "notes": notes}),
                )
                reviewers.add(rid)
                evidence.append(_sha(_json(att)))
            seen.add(sid)
            reviewed_members.add(member)
            rows[split].append(
                {
                    "schema_version": OBSERVATION_SCHEMA,
                    "sample_id": sid,
                    "review_id": f"{finding['document_id']}:{finding['record_index']}",
                    "document_id": finding["document_id"],
                    "record_index": finding["record_index"],
                    "source_split": split,
                    "language": audit_row["language"],
                    "raw_uncertainty": SemanticCalibrationDatasetBuilder._raw_uncertainty(
                        source["record"]
                    ),
                    "incorrect": finding["decision"] == "reject",
                    "decision": finding["decision"],
                    "resolution": "independently_attested_supplement",
                    "resolver": sorted(reviewers),
                    "reviewer_entry_sha256": sorted(evidence),
                    "audit_receipt_sha256": audit_row["receipt_sha256"],
                    "parser_runtime_identity_sha256": PARSER_RUNTIME_IDENTITY_SHA256,
                }
            )
        if reviewed_members != cohort_members:
            raise ValueError("pre-review cohort is not fully reviewed")
    finally:
        for source in splits.values():
            source.close()

    languages = sorted(CURRENT_RUNTIME_SPEC_SHA256)
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for language in languages:
        counts[language] = {}
        for split, name in (("validation", "calibration"), ("test", "heldout")):
            tally = Counter(
                row["decision"] for row in rows[split] if row["language"] == language
            )
            minimum = manifest.get(f"{name}_per_language")
            if (
                type(minimum) is not int
                or minimum < 2
                or sum(tally.values()) < minimum
                or not tally["keep"]
                or not tally["reject"]
            ):
                raise ValueError(
                    f"missing class or minimum coverage: {language}/{name}"
                )
            counts[language][name] = {"keep": tally["keep"], "reject": tally["reject"]}
    if any(row["language"] not in counts for group in rows.values() for row in group):
        raise ValueError("unexpected observation language")
    outputs = {
        name: b"".join(
            _json(row) + b"\n"
            for row in sorted(rows[split], key=lambda r: r["sample_id"])
        )
        for split, name in (("validation", "calibration"), ("test", "heldout"))
    }
    unsigned = {
        "schema_version": DATASET_SCHEMA,
        "parser_runtime_identity_sha256": PARSER_RUNTIME_IDENTITY_SHA256,
        "expected_languages": languages,
        "calibration_ready": True,
        "calibration_blockers": [],
        "training_ready": False,
        "training_blockers": [
            "calibration promotion and model acceptance remain required"
        ],
        "source_base_manifest_sha256": base_manifest_sha256,
        "reviewer_registry_sha256": registry_sha256,
        "cohort_sha256": cohort_sha256,
        "selection_protocol_sha256": protocol,
        "supplementary_findings_sha256": _sha(raw_findings),
        "supplementary_evidence": {
            "reviewer_registry.json": _sha(registry_raw),
            "review_cohort.json": _sha(cohort_raw),
            "signed_findings.jsonl": _sha(raw_findings),
        },
        "label_counts": {"per_language": counts},
        "source_validation_admission_identity_sha256": manifest[
            "source_validation_admission_identity_sha256"
        ],
        "source_validation_audit_identity_sha256": manifest[
            "source_validation_audit_identity_sha256"
        ],
        "source_test_admission_identity_sha256": manifest[
            "source_test_admission_identity_sha256"
        ],
        "source_test_audit_identity_sha256": manifest[
            "source_test_audit_identity_sha256"
        ],
    }
    for split, name in (("validation", "calibration"), ("test", "heldout")):
        unsigned.update(
            {
                f"{name}_file": f"{name}_observations.jsonl",
                f"{name}_sha256": _sha(outputs[name]),
                f"{name}_count": len(rows[split]),
                f"{name}_per_language": min(
                    sum(counts[l][name].values()) for l in languages
                ),
            }
        )
    digest = _sha(_json(unsigned))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{out.name}.", dir=out.parent
    ) as temporary:
        staged = Path(temporary)
        files = [(f"{name}_observations.jsonl", raw) for name, raw in outputs.items()]
        files.extend(
            [
                ("reviewer_registry.json", registry_raw),
                ("review_cohort.json", cohort_raw),
                ("signed_findings.jsonl", raw_findings),
            ]
        )
        files.append(
            ("manifest.json", _json({**unsigned, "manifest_sha256": digest}) + b"\n")
        )
        for name, raw in files:
            with (staged / name).open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
        if out.exists():
            raise ValueError("output already exists")
        staged.rename(out)
    return digest
