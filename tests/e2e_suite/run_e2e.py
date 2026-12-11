#!/usr/bin/env python3
"""Unified CLI entrypoint for Conv_EYE opaque-box E2E test & 39-regime suite."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Support direct execution via `python tests/e2e_suite/run_e2e.py` as well as `-m tests.e2e_suite.run_e2e`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
sys.dont_write_bytecode = True

from tests.e2e_suite import DEFAULT_REPORT_DIR
from tests.e2e_suite.hygiene import (
    capture_protected_snapshot,
    capture_sibling_fingerprints,
    compare_snapshots,
    run_hygiene_scan,
)
from tests.e2e_suite.regimes import validate_regimes_against_csv
from tests.e2e_suite.telemetry import get_host_telemetry
from tests.e2e_suite.tier1_features import run_tier1
from tests.e2e_suite.tier2_boundaries import run_tier2
from tests.e2e_suite.tier3_combinations import run_tier3
from tests.e2e_suite.tier4_regimes import run_tier4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Conv_EYE Opaque-Box E2E Test & 39-Regime Verification Suite"
    )
    ap.add_argument("--tier", choices=("1", "2", "3", "4", "all"), default="all")
    ap.add_argument("--smoke", action="store_true", help="Run fast representative subset across tiers")
    ap.add_argument("--dry-run", action="store_true", help="Validate imports, CSVs, clusters, hygiene without running solvers")
    ap.add_argument("--extended", action="store_true", help="Include Tier 4 extended experimental anchor regimes")
    ap.add_argument("--extended-full", action="store_true", help="Include full multi-radius/multi-cfg extended sweeps")
    ap.add_argument("--hygiene-only", action="store_true", help="Run only naming hygiene and read-only repo checks")
    ap.add_argument("--allow-busy-host", action="store_true", help="Record CONTENTION_WARN instead of failing on host load/GPU contention")
    ap.add_argument("--timing-margin", type=float, default=0.0, help="Optional fractional timing tolerance vs baseline (default 0.0)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Output directory for JSON/CSV reports")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_siblings = capture_sibling_fingerprints()
    pre_protected = capture_protected_snapshot()
    hygiene_res = run_hygiene_scan()
    csv_res = validate_regimes_against_csv()

    tier_reports: dict[str, Any] = {}
    if not args.hygiene_only:
        shared_refs: dict[str, dict[str, Any]] = {}
        tiers = ["1", "2", "3", "4"] if args.tier == "all" else [args.tier]
        for t in tiers:
            if t == "1":
                tier_reports["tier1"] = run_tier1(smoke=args.smoke, dry_run=args.dry_run, shared_refs=shared_refs)
            elif t == "2":
                tier_reports["tier2"] = run_tier2(smoke=args.smoke, dry_run=args.dry_run, shared_refs=shared_refs)
            elif t == "3":
                tier_reports["tier3"] = run_tier3(smoke=args.smoke, dry_run=args.dry_run, shared_refs=shared_refs)
            elif t == "4":
                tier_reports["tier4"] = run_tier4(
                    smoke=args.smoke,
                    dry_run=args.dry_run,
                    extended=args.extended,
                    extended_full=args.extended_full,
                    allow_busy_host=args.allow_busy_host,
                    timing_margin=args.timing_margin,
                    output_dir=None if args.dry_run else out_dir,
                    shared_refs=shared_refs,
                )

    post_siblings = capture_sibling_fingerprints()
    post_protected = capture_protected_snapshot()
    sibling_guard = compare_snapshots(pre_siblings, post_siblings)
    protected_guard = compare_snapshots(pre_protected, post_protected)

    all_tiers_ok = all(bool(rep.get("passed", False)) for rep in tier_reports.values())
    overall_passed = bool(
        hygiene_res["passed"]
        and csv_res["passed"]
        and sibling_guard["passed"]
        and protected_guard["passed"]
        and all_tiers_ok
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "flags": {
            "tier": args.tier,
            "smoke": args.smoke,
            "dry_run": args.dry_run,
            "extended": args.extended,
            "extended_full": args.extended_full,
            "hygiene_only": args.hygiene_only,
            "allow_busy_host": args.allow_busy_host,
            "timing_margin": args.timing_margin,
        },
        "host_telemetry": get_host_telemetry(),
        "hygiene": hygiene_res,
        "csv_validation": csv_res,
        "sibling_repo_guard": sibling_guard,
        "protected_path_guard": protected_guard,
        "tiers": tier_reports,
        "passed": overall_passed,
    }

    report_path = out_dir / "e2e_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[E2E SUMMARY] passed={overall_passed} hygiene={hygiene_res['passed']} "
        f"(violations={hygiene_res['violation_count']}, legacy_known={hygiene_res['legacy_known_hits_count']}) "
        f"sibling_guard={sibling_guard['passed']} protected_guard={protected_guard['passed']} "
        f"report={report_path}",
        flush=True,
    )
    for tname, trep in tier_reports.items():
        print(f"  - {tname}: passed={trep.get('passed')} keys={sorted(trep.keys())}", flush=True)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
