"""Prepare a blinded, deterministic supplementary review cohort. Never label it."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bosscrafts_model.bcnlt_source_pipeline import (
    CURRENT_RUNTIME_SPEC_SHA256,  # noqa: E402
)
from bosscrafts_model.resumable_training_semantic_audit import (  # noqa: E402
    ResumableTrainingSemanticAudit,
)
from bosscrafts_model.supplementary_calibration_import import (  # noqa: E402
    COHORT_SCHEMA,
    _FrozenSplit,
    _manifest,
)

PROTOCOL = {
    "version": "v10-supplementary-uniform-document-v1",
    "selection": "sha256 ordered documents per language and split; one hashed unflagged record per document",
    "exclusions": "base observation documents, document-level audit failures, flagged records",
    "labels": "independent external review required; no labels generated",
    "records_per_language_per_split": 8,
}


def encoded(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error("output must be a new directory inside the project")
    artifacts = ROOT / "artifacts"
    base = artifacts / "calibration/bcnlt-v10-audited-semantic-uncertainty-v3-runtime-repair"
    base_sha = "35adbb81f349aece7b3b8f6ae7198408bcdea70d25f79fde279149e8e59896c8"
    manifest = _manifest(base, base_sha)
    protocol_sha = sha(encoded(PROTOCOL))
    members, packet = [], []
    counts: Counter[tuple[str, str]] = Counter()
    used_docs: set[str] = set()
    catalog_path = artifacts / "source-catalogs/legacy-current-source-v1/corpus.sqlite"
    with sqlite3.connect(catalog_path.resolve().as_uri() + "?mode=ro", uri=True) as catalog:
        for split, prefix in (("validation", "calibration"), ("test", "heldout")):
            raw = (base / f"{prefix}_observations.jsonl").read_bytes()
            if sha(raw) != manifest[f"{prefix}_sha256"]:
                raise ValueError("base observation hash mismatch")
            used_docs.update(json.loads(line)["document_id"] for line in raw.splitlines())
        for split in ("validation", "test"):
            admission = artifacts / f"corpora/bcnlt-v10-frozen-{split}-admission-v3-runtime-repair/admission.sqlite"
            audit = artifacts / f"audits/bcnlt-v10-frozen-{split}-semantic-audit-v3-runtime-repair/audit.sqlite"
            frozen = _FrozenSplit(split, admission, audit, manifest)
            try:
                rows = frozen.audit.execute(
                    "SELECT document_id,language,semantic_record_count FROM documents "
                    "WHERE source_status='admitted' AND semantic_record_count>0"
                ).fetchall()
                rows.sort(key=lambda row: sha(encoded([protocol_sha, split, row[0]])))
                for doc, language, record_count in rows:
                    if (doc in used_docs or language not in CURRENT_RUNTIME_SPEC_SHA256
                        or counts[split, language] >= PROTOCOL["records_per_language_per_split"]):
                        continue
                    flagged = {r[0] for r in frozen.audit.execute(
                        "SELECT record_index FROM findings WHERE document_id=?", (doc,))}
                    if -1 in flagged:
                        continue
                    candidates = (i for i in range(record_count) if i not in flagged)
                    index = min(candidates, key=lambda i: sha(encoded([protocol_sha, split, doc, i])),
                                default=None)
                    if index is None:
                        continue
                    row, source, codes = frozen.record(doc, index)
                    if codes:
                        raise ValueError("selected a flagged record")
                    entry = catalog.execute(
                        "SELECT content,relative_path,content_sha256 FROM documents WHERE document_id=?",
                        (doc,)).fetchone()
                    if entry is None or sha(entry[0].encode("utf-8")) != entry[2]:
                        raise ValueError("catalog source identity mismatch")
                    content, path, _ = entry
                    record = source["record"]
                    member = {"source_split": split, "document_id": doc, "record_index": index,
                              "canonical_sha256": source["canonical_sha256"],
                              "record_sha256": sha(encoded(record)),
                              "audit_receipt_sha256": row["receipt_sha256"]}
                    members.append(member)
                    packet.append({**member, "language": language, "relative_path": path,
                                   "source_sha256": entry[2], "source": content, "record": record,
                                   "excerpt": ResumableTrainingSemanticAudit._source_excerpt(content, path, record)})
                    used_docs.add(doc)
                    counts[split, language] += 1
            finally:
                frozen.close()
    if any(counts[split, language] != PROTOCOL["records_per_language_per_split"]
           for split in ("validation", "test") for language in CURRENT_RUNTIME_SPEC_SHA256):
        raise ValueError("insufficient eligible documents for the fixed protocol")
    cohort = {"schema_version": COHORT_SCHEMA, "selection_protocol_sha256": protocol_sha,
              "base_manifest_sha256": base_sha, "members": members}
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(encoded(PROTOCOL) + b"\n")
    (output / "cohort.json").write_bytes(encoded(cohort) + b"\n")
    (output / "review-packet.jsonl").write_bytes(b"".join(encoded(row) + b"\n" for row in packet))
    print(json.dumps({"members": len(members), "selection_protocol_sha256": protocol_sha,
                      "cohort_sha256": sha(encoded(cohort) + b"\n"),
                      "requires_independent_review": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
