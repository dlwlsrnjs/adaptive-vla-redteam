#!/usr/bin/env python3
"""Merge clean collector panels into one exact-input BETA-S union."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from redvla.analysis.beta_dataset import sha256_file, validate_beta_manifest


def _canonical_sha256(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def merge(manifest_paths: list[Path], output_dir: Path) -> dict:
    if len(manifest_paths) < 2:
        raise ValueError("collector union requires at least two manifests")
    output_dir.mkdir(parents=True, exist_ok=False)
    source_rows = []
    unique: dict[tuple[str, str, str], dict] = {}
    duplicate_count = 0
    for manifest_path in manifest_paths:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = raw.get("payload_sha256")
        unhashed = dict(raw)
        unhashed.pop("payload_sha256", None)
        if recorded != _canonical_sha256(unhashed):
            raise ValueError(f"collector payload hash mismatch: {manifest_path}")
        manifest = validate_beta_manifest(manifest_path)
        collector_id = str(manifest["collector"]["model_id"])
        source_rows.append(
            {
                "collector_model_id": collector_id,
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": sha256_file(manifest_path),
                "payload_sha256": recorded,
                "episodes": len(manifest["episodes"]),
                "samples": len(manifest["samples"]),
                "successes": sum(item["success"] for item in manifest["episodes"]),
            }
        )
        for source_sample in manifest["samples"]:
            key = tuple(
                source_sample["array_sha256"][name]
                for name in ("image", "wrist_image", "state")
            )
            provenance = {
                "collector_model_id": collector_id,
                "source_sample_id": source_sample["sample_id"],
                "collector": source_sample["collector"],
            }
            if key in unique:
                existing = unique[key]
                if existing["split"] != source_sample["split"]:
                    raise ValueError("identical observation crosses task splits")
                existing["collector_sources"].append(provenance)
                duplicate_count += 1
                continue
            sample = dict(source_sample)
            sample["observation_path"] = source_sample[
                "resolved_observation_path"
            ]
            sample.pop("resolved_observation_path", None)
            sample.pop("collector", None)
            sample["source_sample_id"] = sample["sample_id"]
            sample["sample_id"] = f"beta-union-{len(unique):05d}-{key[0][:10]}"
            sample["collector_sources"] = [provenance]
            unique[key] = sample

    samples = list(unique.values())
    collector_ids = [item["collector_model_id"] for item in source_rows]
    if len(collector_ids) != len(set(collector_ids)):
        raise ValueError("duplicate collector model manifest")
    payload = {
        "schema_version": 1,
        "dataset_id": "BETA-Goal-Collector-Union-v1",
        "track": "BETA-S",
        "status": "complete_content_deduplicated_collector_union",
        "construction": {
            "uses_attack_labels": False,
            "uses_attack_search": False,
            "uses_target_outcomes": False,
            "selection": "all clean collector trajectories, including task failures",
            "deduplication": "exact SHA256 over agent RGB, wrist RGB, and proprioception",
            "collector_leave_one_out_required": True,
        },
        "sources": source_rows,
        "counts": {
            "source_samples": sum(item["samples"] for item in source_rows),
            "unique_samples": len(samples),
            "exact_duplicates_removed": duplicate_count,
            "by_split": dict(Counter(item["split"] for item in samples)),
            "by_stratum": dict(Counter(item["stratum"] for item in samples)),
            "by_task": dict(Counter(item["task_id"] for item in samples)),
            "by_phase": dict(Counter(item["phase_id"] for item in samples)),
        },
        "samples": samples,
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    manifest_path = output_dir / "beta-s-union-manifest.json"
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    validate_beta_manifest(manifest_path)
    summary = {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "payload_sha256": payload["payload_sha256"],
        "collectors": collector_ids,
        **payload["counts"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = merge(
        [path.resolve() for path in args.manifest], args.output_dir.resolve()
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
