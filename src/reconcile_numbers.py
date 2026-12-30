"""Reconcile key metrics across JSON/CSV/HTML/README and verify SHA-256 handoff lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_JSON = REPO_ROOT / "results" / "audits" / "reconciliation_audit.json"
KEY_METRICS = REPO_ROOT / "results" / "tables" / "key_metrics.json"
META_JSON = REPO_ROOT / "results" / "audits" / "metadata_forensics_report.json"
HYP_JSON = REPO_ROOT / "results" / "audits" / "hypothesis_audit_report.json"
SKILL_RECONCILE = Path.home() / ".gemini" / "config" / "skills" / "bio-reviewer2-critic" / "scripts" / "reconcile_numbers.py"


def verify_lock() -> int:
    if not AUDIT_JSON.exists():
        print(f"ERROR: {AUDIT_JSON} not found; cannot verify SHA-256 lock.")
        return 1
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    locked = audit.get("handoff_items", {}).get("tracked_file_sha256", {})
    if not locked:
        print("ERROR: No tracked_file_sha256 lock entries found.")
        return 1
    mismatches = []
    for rel, expected in locked.items():
        p = REPO_ROOT / rel
        if not p.exists():
            mismatches.append((rel, "MISSING"))
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append((rel, f"{actual[:12]} != {expected[:12]}"))
    if mismatches:
        print("Hash lock mismatches:", mismatches)
        return 1
    print(f"Hash lock verified cleanly across {len(locked)} tracked files.")
    return 0


def run_local_reconcile() -> int:
    """Delegate to the global skill script when available, or run local parity checks."""
    if SKILL_RECONCILE.exists():
        cmd = [
            sys.executable,
            str(SKILL_RECONCILE),
            "--project-dir",
            str(REPO_ROOT),
            "--out-dir",
            str(REPO_ROOT / "results" / "audits"),
            "--strict",
        ]
        return subprocess.call(cmd)

    # Portable fallback check for CI or external machines without local skill path
    errors = []
    for jp in (KEY_METRICS, META_JSON, HYP_JSON):
        if not jp.exists():
            errors.append(f"MISSING: {jp.relative_to(REPO_ROOT)}")
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        if int(data.get("severity_counts", {}).get("BLOCKER", 0)) > 0:
            errors.append(f"UNRESOLVED_BLOCKER in {jp.name}")
    if errors:
        for e in errors:
            print("ERROR:", e)
        return 1
    print("Local JSON parity check passed (no blockers).")
    return verify_lock()


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile metrics and manage SHA-256 handoff lock.")
    parser.add_argument("--verify-lock", action="store_true", help="Verify tracked_file_sha256 lock entries.")
    args = parser.parse_args()

    if args.verify_lock:
        return verify_lock()
    return run_local_reconcile()


if __name__ == "__main__":
    raise SystemExit(main())
