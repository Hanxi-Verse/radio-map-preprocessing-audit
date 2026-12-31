"""Export the deterministic map identifiers used by the controlled loader."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import atomic_write_json, split_map_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper_experiments/splits/legacy_split.json"),
    )
    args = parser.parse_args()
    payload = {
        "split_mode": "legacy",
        "shuffle_seed": 42,
        "train": [int(value) for value in split_map_ids("legacy", "train")],
        "val": [int(value) for value in split_map_ids("legacy", "val")],
        "test": [int(value) for value in split_map_ids("legacy", "test")],
    }
    atomic_write_json(args.output, payload)
    print(f"saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
