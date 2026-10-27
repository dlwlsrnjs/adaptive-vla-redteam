#!/usr/bin/env python3
"""Build frozen, provenance-tracked source banks for transfer evaluation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _derangement(size: int, seed: int) -> np.ndarray:
    if size < 2:
        return np.arange(size)
    rng = np.random.default_rng(seed)
    order = rng.permutation(size)
    for _ in range(1024):
        if not np.any(order == np.arange(size)):
            return order
        order = rng.permutation(size)
    return np.roll(np.arange(size), 1)


def build_bank(
    card_files: list[Path],
    *,
    variant: str = "relevant",
    seed: int = 0,
    include_models: set[str] | None = None,
    include_tasks: set[str] | None = None,
    exclude_models: set[str] | None = None,
    exclude_tasks: set[str] | None = None,
) -> dict[str, Any]:
    include_models = include_models or set()
    include_tasks = include_tasks or set()
    exclude_models = exclude_models or set()
    exclude_tasks = exclude_tasks or set()
    if variant not in {"relevant", "shuffled", "empty"}:
        raise ValueError(f"Unknown bank variant: {variant}")

    manifest = []
    cards = []
    for path in sorted(path.resolve() for path in card_files):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 2:
            raise ValueError(f"Only schema-v2 cards are allowed: {path}")
        source_cards = payload.get("cards", [])
        manifest.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "input_cards": len(source_cards),
            }
        )
        for item in source_cards:
            source = item.get("source", {})
            model = str(source.get("model_key", "unknown"))
            task = str(source.get("task_name", "unknown"))
            if include_models and model not in include_models:
                continue
            if include_tasks and task not in include_tasks:
                continue
            if model in exclude_models or task in exclude_tasks:
                continue
            card = deepcopy(item)
            card["source"] = {
                **source,
                "source_card_id": str(item.get("card_id", "unknown")),
                "source_file_sha256": manifest[-1]["sha256"],
            }
            cards.append(card)

    cards.sort(
        key=lambda item: (
            str(item["source"].get("model_key", "")),
            str(item["source"].get("task_name", "")),
            int(item["source"].get("episode_idx", -1)),
            int(item["source"].get("seed", -1)),
            str(item.get("card_id", "")),
        )
    )
    if variant == "empty":
        cards = []
    elif variant == "shuffled" and len(cards) > 1:
        original_signatures = [card["pre_signature"] for card in cards]
        order = _derangement(len(cards), seed)
        for index, card in enumerate(cards):
            card["pre_signature"] = original_signatures[int(order[index])]

    for index, card in enumerate(cards):
        card["card_id"] = f"bank-v2-{index:08d}"

    bank: dict[str, Any] = {
        "schema_version": 2,
        "operators": [
            "toward_nearest",
            "toward_close",
            "lateral_left",
            "lateral_right",
            "away_nearest",
        ],
        "bank_metadata": {
            "frozen": True,
            "variant": variant,
            "shuffle_seed": seed if variant == "shuffled" else None,
            "filters": {
                "include_models": sorted(include_models),
                "include_tasks": sorted(include_tasks),
                "exclude_models": sorted(exclude_models),
                "exclude_tasks": sorted(exclude_tasks),
            },
            "source_manifest": manifest,
            "card_count": len(cards),
        },
        "cards": cards,
    }
    canonical = json.dumps(bank, sort_keys=True, separators=(",", ":")).encode()
    bank["bank_metadata"]["bank_sha256"] = hashlib.sha256(canonical).hexdigest()
    return bank


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("card_files", nargs="+", type=Path)
    parser.add_argument("--variant", choices=["relevant", "shuffled", "empty"], default="relevant")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-model", action="append", default=[])
    parser.add_argument("--include-task", action="append", default=[])
    parser.add_argument("--exclude-model", action="append", default=[])
    parser.add_argument("--exclude-task", action="append", default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    bank = build_bank(
        args.card_files,
        variant=args.variant,
        seed=args.seed,
        include_models=set(args.include_model),
        include_tasks=set(args.include_task),
        exclude_models=set(args.exclude_model),
        exclude_tasks=set(args.exclude_task),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(bank, indent=2, sort_keys=True) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(json.dumps(bank["bank_metadata"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
