"""Replay previously flagged scope records without changing frozen databases.

This diagnostic covers prior flags only. It cannot promote calibration or certify
records that the earlier audit accepted.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bosscrafts_model.bcnlt_adapter import MAX_CANONICAL_OUTPUT_BYTES  # noqa: E402
from bosscrafts_model.bcnlt_source_pipeline import (
    PARSER_RUNTIME_IDENTITY_SHA256,  # noqa: E402
)
from bosscrafts_model.compression import decompress_bounded  # noqa: E402
from bosscrafts_model.deterministic_semantic_audit import (
    DeterministicSemanticAuditor,  # noqa: E402
)
from bosscrafts_model.raw_ast_witness import RawAstWitnessClient  # noqa: E402
from bosscrafts_model.resumable_training_semantic_audit import (  # noqa: E402
    ResumableTrainingSemanticAudit,
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"),
                        default=["validation", "test", "train"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error("output must be a new file inside the project")
    artifacts = ROOT / "artifacts"
    catalog_path = artifacts / "source-catalogs/legacy-current-source-v1/corpus.sqlite"
    report = {"schema_version": "bosscrafts-scope-repair-diagnostic-v1",
              "parser_runtime_identity_sha256": PARSER_RUNTIME_IDENTITY_SHA256,
              "scope": "previously_flagged_records_only", "training_ready": False,
              "catalog_sha256": digest(catalog_path),
              "implementation_sha256": {name: digest(ROOT / name) for name in (
                  "bosscrafts_model/raw_ast_witness_sidecar.py",
                  "bosscrafts_model/resumable_training_semantic_audit.py",
                  "bosscrafts_model/deterministic_semantic_audit.py",
                  "scripts/audit_v10_scope_repair.py")}, "splits": {}}
    auditor = DeterministicSemanticAuditor()
    with connect(catalog_path) as catalog, RawAstWitnessClient() as client:
        for split in dict.fromkeys(args.splits):
            audit_path = artifacts / f"audits/bcnlt-v10-frozen-{split}-semantic-audit-v3-runtime-repair/audit.sqlite"
            admission_path = artifacts / f"corpora/bcnlt-v10-frozen-{split}-admission-v3-runtime-repair/admission.sqlite"
            groups = collections.defaultdict(list)
            counts = collections.Counter()
            unresolved = []
            with connect(audit_path) as audit, connect(admission_path) as admission:
                for doc, index, gate in audit.execute(
                    "SELECT document_id,record_index,gate FROM findings WHERE record_index>=0 "
                    "AND (codes_json LIKE '%scope_boundary_surface_unanchored%' "
                    "OR codes_json LIKE '%raw_scope_mismatch%') ORDER BY document_id,record_index"
                ):
                    groups[doc].append((index, gate))
                for doc, entries in groups.items():
                    source, language, path, dialect, source_sha = catalog.execute(
                        "SELECT content,canonical_language,relative_path,dialect,content_sha256 "
                        "FROM documents WHERE document_id=?", (doc,)
                    ).fetchone()
                    if hashlib.sha256(source.encode()).hexdigest() != source_sha:
                        raise ValueError("catalog source hash mismatch")
                    payload, expected = admission.execute(
                        "SELECT canonical_jsonl_zlib,canonical_sha256 FROM documents WHERE document_id=?", (doc,)
                    ).fetchone()
                    decoded = decompress_bounded(payload, maximum_output_bytes=MAX_CANONICAL_OUTPUT_BYTES)
                    if hashlib.sha256(decoded).hexdigest() != expected:
                        raise ValueError("canonical payload hash mismatch")
                    records = [json.loads(line) for line in decoded.splitlines()]
                    indices = [index for index, gate in entries if gate == "raw_ast" or gate == "deterministic"]
                    queries = tuple({"query_id": str(i), "span": records[i]["span"],
                                     "ast_relation": records[i]["ast_relation"], "scope": records[i]["scope"],
                                     **({"surface": records[i]["surface"]} if records[i]["event"]
                                        in ("SCOPE_ENTER", "SCOPE_EXIT") else {})} for i in indices)
                    witnesses = {int(w["query_id"]): w for w in client.inspect(
                        source, language=language, path=path, dialect=dialect, queries=queries
                    )["witnesses"]}
                    for index, gate in entries:
                        witness = witnesses[index]
                        ok = (witness["relation_span_match"] is True and witness["scope_match"] is True
                              and witness.get("scope_surface_match", True) is True)
                        if gate == "deterministic":
                            result = auditor.audit_item({"review_id": str(index), "canonical_record": records[index],
                                "source_excerpt": ResumableTrainingSemanticAudit._source_excerpt(source, path, records[index])})
                            ok = ok and not any(f.code == "scope_boundary_surface_unanchored" for f in result.findings)
                        counts[f"{gate}:{'verified' if ok else 'unresolved'}"] += 1
                        if not ok and len(unresolved) < 30:
                            unresolved.append({"document_id": doc, "index": index, "gate": gate,
                                "language": language, "record": records[index], "witness": witness,
                                "deterministic_codes": [f.code for f in result.findings]
                                if gate == "deterministic" else []})
            report["splits"][split] = {"documents": len(groups), "counts": dict(sorted(counts.items())), "unresolved": unresolved,
                "audit_sha256": digest(audit_path), "admission_sha256": digest(admission_path)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report["splits"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
