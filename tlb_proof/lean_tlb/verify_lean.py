#!/usr/bin/env python3
"""Build the TLB library and reject nonstandard axioms in its public results."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def main() -> None:
    logs = ROOT / "verification"
    logs.mkdir(exist_ok=True)
    for name, args in (
        ("build", ["lake", "build"]),
        ("axioms", ["lake", "env", "lean", "Audit.lean"]),
    ):
        print(f"Running {' '.join(args)}", flush=True)
        result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
        output = result.stdout + result.stderr
        (logs / f"{name}.log").write_text(output)
        if result.returncode:
            print(output)
            raise SystemExit(f"{name} failed: {result.returncode}")

    output = (logs / "axioms.log").read_text()
    expected = re.findall(r"^#print axioms (\S+)", (ROOT / "Audit.lean").read_text(), re.M)
    found = re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", output)
    dependencies = {name: [s.strip() for s in axioms.split(",") if s.strip()]
                    for name, axioms in found}
    if set(dependencies) != set(expected):
        raise SystemExit(f"Incomplete axiom audit: expected {expected}, got {dependencies}")
    for name, axioms in dependencies.items():
        if extra := set(axioms) - ALLOWED:
            raise SystemExit(f"Unapproved axioms in {name}: {sorted(extra)}")

    sources = [ROOT / "LeanTlb.lean", ROOT / "Audit.lean", *sorted((ROOT / "LeanTlb").glob("*.lean"))]
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "toolchain": (ROOT / "lean-toolchain").read_text().strip(),
        "build_passed": True,
        "axiom_audit_passed": True,
        "axioms": dependencies,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
        "scope_note": "See README.md for theorem hypotheses and remaining model-specific integration.",
    }
    (logs / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: library built; {len(expected)} theorem axiom dependencies checked.")
    print("Only propext, Classical.choice and Quot.sound are permitted.")


if __name__ == "__main__":
    main()
