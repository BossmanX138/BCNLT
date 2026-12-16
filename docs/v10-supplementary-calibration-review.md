# V10 supplementary calibration review

The frozen V3 calibration set lacks reject examples for several language/split pairs.
The preparation script selects eight additional unflagged records from distinct
documents per language and split, excluding documents used in the base observations.
It emits a deterministic protocol, cohort and source/record packet without decisions.
The source is untrusted data and should be inspected without executing it.

Run from the project root with a new output directory.

    uv run --no-sync python scripts/prepare_v10_calibration_review.py --output artifacts/calibration/v10-supplementary-review-new

Record the protocol and cohort hashes independently before review. Two independently
controlled Ed25519 reviewer keys and an independently pinned registry are required
by the existing supplementary importer. Each reviewer must inspect the source and
canonical record, agree on a decision, and sign the finding with substantive notes.
See bosscrafts_model/supplementary_calibration_import.py for the exact schema and
signature payload. Do not generate reviewer identities or signatures on their behalf.

Import the complete signed findings with scripts/import_v10_supplementary_calibration.py.
Then run the promotion policy against the imported dataset. The selected sample may
still fail the statistical gates. Training remains blocked until promotion and the
remaining training prerequisites are verified.

Scope replay diagnostics cover previously flagged records only. They cannot certify
previously accepted records or replace a full audit under the changed witness code.
