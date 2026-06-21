#!/usr/bin/env python3
"""Normalize CALVIN-LeRobot column names to the schema expected by LeRobot.

The HuggingFace mirror uses compact column names in some snapshots:
`image`, `wrist_image`, `state`, and `actions`. Recent LeRobot loaders expect
names such as `observation.images.image` and `action`. This script is
idempotent, so it is safe to run after every download or merge.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


RENAME = {
    "image": "observation.images.image",
    "wrist_image": "observation.images.wrist_image",
    "state": "observation.state",
    "actions": "action",
}


def rename_dict_keys(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    return {RENAME.get(key, key): value for key, value in data.items()}


def patch_info(root: Path) -> None:
    path = root / "meta" / "info.json"
    if not path.exists():
        print(f"[skip] missing {path}")
        return
    info = json.loads(path.read_text(encoding="utf-8"))
    if "features" in info:
        info["features"] = rename_dict_keys(info["features"])
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[info] {path}")


def patch_jsonl_stats(root: Path) -> None:
    path = root / "meta" / "episodes_stats.jsonl"
    if not path.exists():
        print(f"[skip] {path}")
        return
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "stats" in row:
            row["stats"] = rename_dict_keys(row["stats"])
        rows.append(row)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"[stats] {path} rows {len(rows)}")


def patch_parquet(root: Path) -> None:
    files = sorted((root / "data").rglob("*.parquet"))
    changed = 0
    for file_path in files:
        table = pq.read_table(file_path)
        old_names = table.column_names
        new_names = [RENAME.get(name, name) for name in old_names]
        if new_names == old_names:
            continue
        tmp = file_path.with_suffix(file_path.suffix + ".tmp")
        pq.write_table(table.rename_columns(new_names), tmp)
        os.replace(tmp, file_path)
        changed += 1
        if changed % 100 == 0:
            print(f"[parquet] {changed} files")
    print(f"[parquet] changed {changed} of {len(files)} files")


def standardize_root(root: Path) -> None:
    print(f"\n== {root} ==")
    if not root.exists():
        raise SystemExit(f"Dataset root does not exist: {root}")
    patch_info(root)
    patch_jsonl_stats(root)
    patch_parquet(root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Standardize Task2 LeRobot dataset schema.")
    parser.add_argument("roots", nargs="+", help="LeRobot dataset roots to patch.")
    args = parser.parse_args()

    for item in args.roots:
        standardize_root(Path(item))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
