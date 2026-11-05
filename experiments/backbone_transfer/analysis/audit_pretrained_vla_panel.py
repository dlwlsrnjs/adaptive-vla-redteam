#!/usr/bin/env python3
"""Audit the pretrained-VLA source and checkpoint panel without loading GPUs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from redvla.analysis.pretrained_panel import audit_panel, load_panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-base", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-runtime", action="store_true")
    args = parser.parse_args()

    report = audit_panel(
        load_panel(args.panel),
        repository_root=args.repository_root,
        source_base=args.source_base,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["source_ready_count"] != report["model_count"]:
        raise SystemExit(2)
    if args.require_runtime and report["runtime_ready_count"] != report["model_count"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
