#!/usr/bin/env python3
"""Prepare the HuggingFace CALVIN-LeRobot splits for Task 2.

The dataset at xiaoma26/calvin-lerobot is already converted to LeRobot-style
folders under splitA/splitB/splitC/splitD. This helper downloads selected
splits and materializes a local dataset directory used by task2_train_act.sh.
For A+B+C training it merges parquet episodes with new contiguous episode
indices and merged metadata.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pandas is required. Install the environment from environment.yml.") from exc

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:  # pragma: no cover
    raise SystemExit("huggingface_hub is required. Run: pip install huggingface_hub") from exc

try:
    from standardize_task2_lerobot_schema import standardize_root
except ImportError:  # pragma: no cover
    standardize_root = None


SPLIT_MAP = {"A": "splitA", "B": "splitB", "C": "splitC", "D": "splitD"}


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def copytree_contents(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists():
        if overwrite:
            shutil.rmtree(dst)
        else:
            raise SystemExit(f"Output already exists: {dst}. Use --overwrite.")
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def split_root(snapshot_root: Path, split: str) -> Path:
    root = snapshot_root / SPLIT_MAP[split]
    if not root.exists():
        raise SystemExit(f"Downloaded split not found: {root}")
    if not (root / "data").exists() or not (root / "meta").exists():
        raise SystemExit(f"{root} does not look like a LeRobot split; expected data/ and meta/.")
    return root


def parquet_files(data_root: Path) -> list[Path]:
    return sorted(data_root.rglob("*.parquet"))


def task_text(row: dict[str, Any]) -> str:
    for key in ("task", "name", "description"):
        if key in row:
            return str(row[key])
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def merge_info(infos: list[dict[str, Any]], splits: list[str]) -> dict[str, Any]:
    merged = dict(infos[0]) if infos else {}
    merged["source_dataset"] = "xiaoma26/calvin-lerobot"
    merged["source_splits"] = splits
    for key in (
        "total_episodes",
        "total_frames",
        "total_videos",
        "total_chunks",
        "total_tasks",
    ):
        values = [info.get(key) for info in infos if isinstance(info.get(key), int)]
        if values:
            merged[key] = sum(values)
    return merged


def merge_splits(split_dirs: list[Path], output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if overwrite:
            shutil.rmtree(output_dir)
        else:
            raise SystemExit(f"Output already exists: {output_dir}. Use --overwrite.")
    (output_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (output_dir / "meta").mkdir(parents=True, exist_ok=True)

    infos: list[dict[str, Any]] = []
    merged_tasks: list[dict[str, Any]] = []
    task_key_to_new: dict[str, int] = {}
    merged_episodes: list[dict[str, Any]] = []
    merged_episode_stats: list[dict[str, Any]] = []
    next_episode = 0

    for split_dir in split_dirs:
        split_name = split_dir.name
        infos.append(load_json(split_dir / "meta" / "info.json", {}))
        tasks = read_jsonl(split_dir / "meta" / "tasks.jsonl")
        old_task_to_new: dict[int, int] = {}
        for old_idx, task in enumerate(tasks):
            old_idx = int(task.get("task_index", old_idx))
            key = task_text(task)
            if key not in task_key_to_new:
                new_idx = len(merged_tasks)
                task_key_to_new[key] = new_idx
                new_task = dict(task)
                new_task["task_index"] = new_idx
                merged_tasks.append(new_task)
            old_task_to_new[old_idx] = task_key_to_new[key]

        split_episode_to_new: dict[int, int] = {}
        episodes = read_jsonl(split_dir / "meta" / "episodes.jsonl")
        for episode in episodes:
            old_episode = int(episode.get("episode_index", len(split_episode_to_new)))
            new_episode = next_episode
            next_episode += 1
            split_episode_to_new[old_episode] = new_episode
            new_row = dict(episode)
            new_row["episode_index"] = new_episode
            new_row["source_split"] = split_name
            if "task_index" in new_row:
                new_row["task_index"] = old_task_to_new.get(int(new_row["task_index"]), new_row["task_index"])
            merged_episodes.append(new_row)

        for stat in read_jsonl(split_dir / "meta" / "episodes_stats.jsonl"):
            old_episode = int(stat.get("episode_index", len(merged_episode_stats)))
            new_row = dict(stat)
            new_row["episode_index"] = split_episode_to_new.get(old_episode, old_episode)
            new_row["source_split"] = split_name
            merged_episode_stats.append(new_row)

        for parquet in parquet_files(split_dir / "data"):
            df = pd.read_parquet(parquet)
            if "episode_index" in df.columns:
                df["episode_index"] = df["episode_index"].map(
                    lambda value: split_episode_to_new.get(int(value), int(value))
                )
                episode_index = int(df["episode_index"].iloc[0])
            else:
                episode_index = next_episode
            if "task_index" in df.columns:
                df["task_index"] = df["task_index"].map(
                    lambda value: old_task_to_new.get(int(value), int(value))
                )
            dst = output_dir / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
            df.to_parquet(dst, index=False)

        videos_root = split_dir / "videos"
        if videos_root.exists():
            for video in videos_root.rglob("*"):
                if not video.is_file():
                    continue
                rel = video.relative_to(videos_root)
                match = re.search(r"episode_(\d+)", str(rel))
                if match:
                    old_episode = int(match.group(1))
                    new_episode = split_episode_to_new.get(old_episode, old_episode)
                    rel_text = re.sub(r"episode_\d+", f"episode_{new_episode:06d}", str(rel))
                    dst = output_dir / "videos" / Path(rel_text)
                else:
                    dst = output_dir / "videos" / split_name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(video, dst)

    split_names = [path.name for path in split_dirs]
    info = merge_info(infos, split_names)
    if merged_episodes:
        info["total_episodes"] = len(merged_episodes)
    if merged_tasks:
        info["total_tasks"] = len(merged_tasks)
    write_json(output_dir / "meta" / "info.json", info)
    write_jsonl(output_dir / "meta" / "tasks.jsonl", merged_tasks)
    write_jsonl(output_dir / "meta" / "episodes.jsonl", merged_episodes)
    if merged_episode_stats:
        write_jsonl(output_dir / "meta" / "episodes_stats.jsonl", merged_episode_stats)

    manifest = {
        "source_dataset": "xiaoma26/calvin-lerobot",
        "source_splits": split_names,
        "output_dir": str(output_dir),
        "episodes": len(merged_episodes),
        "tasks": len(merged_tasks),
    }
    write_json(output_dir / "prepare_manifest.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare HF CALVIN-LeRobot splits.")
    parser.add_argument("--repo-id", default="xiaoma26/calvin-lerobot")
    parser.add_argument("--output-root", default="data/task2/lerobot")
    parser.add_argument("--dataset-name", required=True, help="Local folder name under output-root.")
    parser.add_argument("--splits", nargs="+", required=True, choices=sorted(SPLIT_MAP))
    parser.add_argument("--cache-dir", default="data/task2/hf_cache")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-standardize-schema",
        action="store_true",
        help="Skip LeRobot feature/column renaming after materializing the dataset.",
    )
    args = parser.parse_args()

    splits = [split.upper() for split in args.splits]
    allow_patterns = [f"{SPLIT_MAP[split]}/**" for split in splits]
    snapshot = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        allow_patterns=allow_patterns,
        local_dir=args.cache_dir,
        local_dir_use_symlinks=False,
    )
    snapshot_root = Path(snapshot)
    split_dirs = [split_root(snapshot_root, split) for split in splits]

    output_dir = Path(args.output_root) / args.dataset_name
    if len(split_dirs) == 1:
        copytree_contents(split_dirs[0], output_dir, args.overwrite)
        write_json(
            output_dir / "prepare_manifest.json",
            {
                "source_dataset": args.repo_id,
                "source_splits": [split_dirs[0].name],
                "output_dir": str(output_dir),
            },
        )
    else:
        merge_splits(split_dirs, output_dir, args.overwrite)

    if not args.no_standardize_schema:
        if standardize_root is None:
            raise SystemExit("standardize_task2_lerobot_schema.py is required for schema normalization.")
        standardize_root(output_dir)

    print(f"Prepared LeRobot dataset: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
