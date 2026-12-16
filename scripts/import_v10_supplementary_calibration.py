"""Import externally reviewed, authenticated V10 calibration findings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bosscrafts_model.supplementary_calibration_import import (  # noqa: E402
    import_supplementary_calibration,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--base-manifest-sha256", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--registry-sha256", required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--findings", type=Path, required=True)
    parser.add_argument("--validation-admission", type=Path, required=True)
    parser.add_argument("--validation-audit", type=Path, required=True)
    parser.add_argument("--test-admission", type=Path, required=True)
    parser.add_argument("--test-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = import_supplementary_calibration(
        base=args.base,
        base_manifest_sha256=args.base_manifest_sha256,
        registry=args.registry,
        registry_sha256=args.registry_sha256,
        cohort=args.cohort,
        cohort_sha256=args.cohort_sha256,
        findings=args.findings,
        validation_admission=args.validation_admission,
        validation_audit=args.validation_audit,
        test_admission=args.test_admission,
        test_audit=args.test_audit,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "manifest_sha256": digest,
                "output": str(args.output.resolve()),
                "training_ready": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
