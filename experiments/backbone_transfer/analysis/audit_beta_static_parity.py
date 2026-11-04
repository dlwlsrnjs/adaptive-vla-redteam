#!/usr/bin/env python3
"""Audit BETA-S Llama responses against the original clean C0 first action."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from redvla.analysis.beta_dataset import validate_beta_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta-manifest", type=Path, required=True)
    parser.add_argument("--response-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()

    beta = validate_beta_manifest(args.beta_manifest)
    response = json.loads(args.response_manifest.read_text(encoding="utf-8"))
    if response.get("track") != "BETA-S-model-response":
        raise ValueError("wrong BETA response track")
    records = {row["sample_id"]: row for row in response.get("records", [])}
    if set(records) != {sample["sample_id"] for sample in beta["samples"]}:
        raise ValueError("BETA response sample set does not match the probe manifest")

    response_root = args.response_manifest.parent
    rows = []
    for sample in beta["samples"]:
        record = records[sample["sample_id"]]
        source_probe_path = Path(sample["source"]["episode_dir"]) / "rollout_probes" / "probe_000.json"
        source_probe = json.loads(source_probe_path.read_text(encoding="utf-8"))
        expected = np.asarray(source_probe["first_actions"][0], dtype=np.float32)
        actions = np.load(response_root / record["action_path"], allow_pickle=False)
        actual = np.asarray(actions[0], dtype=np.float32)
        max_abs_error = float(np.max(np.abs(expected - actual)))
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "matches": bool(np.allclose(expected, actual, rtol=0.0, atol=args.atol)),
                "max_abs_error": max_abs_error,
            }
        )
    matches = sum(row["matches"] for row in rows)
    summary = {
        "schema_version": 1,
        "status": "passed" if matches == len(rows) else "failed",
        "uses_attack_labels": False,
        "sample_count": len(rows),
        "matching_first_actions": matches,
        "atol": args.atol,
        "max_abs_error": max(row["max_abs_error"] for row in rows),
        "rows": rows,
    }
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if summary["status"] != "passed":
        raise RuntimeError(
            f"BETA static preprocessing/action parity failed: {matches}/{len(rows)}"
        )
    print(f"BETA_STATIC_PARITY_OK matches={matches}/{len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
