#!/usr/bin/env python3
"""Select one CO3D sequence and prepare frames for Task 1 object A or C.

CO3D is usually stored as extracted image frames grouped by sequence, e.g.
data/co3d/apple/<sequence_name>/images/*.jpg. This script lists those
sequences and copies/symlinks frames from one selected sequence into the
layout expected by the COLMAP + 2DGS pipeline.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class SequenceInfo:
    category: str
    name: str
    root: Path
    image_dir: Path
    frame_count: int


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def discover_sequences(co3d_root: Path, category: str | None = None) -> list[SequenceInfo]:
    search_roots = [co3d_root / category] if category else [
        p for p in sorted(co3d_root.iterdir()) if p.is_dir()
    ]
    sequences: list[SequenceInfo] = []

    for category_root in search_roots:
        if not category_root.exists():
            continue
        category_name = category_root.name
        for candidate in sorted(category_root.iterdir()):
            if not candidate.is_dir():
                continue
            image_dir_candidates = [
                candidate / "images",
                candidate / "image",
                candidate / "rgb",
            ]
            image_dir = next((p for p in image_dir_candidates if image_files(p)), None)
            if image_dir is None and image_files(candidate):
                image_dir = candidate
            if image_dir is None:
                continue
            sequences.append(
                SequenceInfo(
                    category=category_name,
                    name=candidate.name,
                    root=candidate,
                    image_dir=image_dir,
                    frame_count=len(image_files(image_dir)),
                )
            )
    return sequences


def choose_sequence(
    sequences: list[SequenceInfo],
    sequence_name: str | None,
    index: int | None,
) -> SequenceInfo:
    if not sequences:
        raise SystemExit("No CO3D sequences found. Check --co3d-root and --category.")
    if sequence_name:
        matches = [seq for seq in sequences if seq.name == sequence_name]
        if not matches:
            raise SystemExit(f"Sequence not found: {sequence_name}")
        return matches[0]
    if index is not None:
        if index < 0 or index >= len(sequences):
            raise SystemExit(f"--index must be in [0, {len(sequences) - 1}]")
        return sequences[index]
    raise SystemExit("Choose a sequence with --sequence <name> or --index <n>. Use --list first.")


def sample_frames(frames: list[Path], max_frames: int | None, stride: int | None) -> list[Path]:
    if stride is not None and stride > 1:
        frames = frames[::stride]
    if max_frames is not None and max_frames > 0 and len(frames) > max_frames:
        if max_frames == 1:
            return [frames[len(frames) // 2]]
        step = (len(frames) - 1) / (max_frames - 1)
        indices = sorted({round(i * step) for i in range(max_frames)})
        frames = [frames[i] for i in indices]
    return frames


def copy_or_link(src: Path, dst: Path, symlink: bool, overwrite: bool) -> None:
    if dst.exists():
        if not overwrite:
            raise SystemExit(f"Output file already exists: {dst}. Use --overwrite or choose a new output dir.")
        dst.unlink()
    if symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_manifest(output_dir: Path, sequence: SequenceInfo, selected: list[Path], symlink: bool) -> None:
    manifest = output_dir / "co3d_selection_manifest.txt"
    with manifest.open("w", encoding="utf-8") as f:
        f.write(f"category={sequence.category}\n")
        f.write(f"sequence={sequence.name}\n")
        f.write(f"sequence_root={sequence.root}\n")
        f.write(f"image_dir={sequence.image_dir}\n")
        f.write(f"selected_frames={len(selected)}\n")
        f.write(f"mode={'symlink' if symlink else 'copy'}\n")
        f.write("frames=\n")
        for frame in selected:
            f.write(f"  {frame}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Select one CO3D sequence for HW3 Task 1.")
    parser.add_argument("--co3d-root", required=True, help="CO3D root directory, e.g. data/co3d.")
    parser.add_argument("--category", help="Optional CO3D category, e.g. apple, hydrant, toytruck.")
    parser.add_argument("--sequence", help="Exact sequence folder name to select.")
    parser.add_argument("--index", type=int, help="Sequence index from --list output.")
    parser.add_argument("--list", action="store_true", help="List discovered sequences and exit.")
    parser.add_argument("--limit", type=int, default=50, help="Max rows to print in --list mode.")
    parser.add_argument("--output-dir", default="data/task1/object_a/images")
    parser.add_argument("--max-frames", type=int, default=150, help="Evenly sample at most this many frames.")
    parser.add_argument("--stride", type=int, help="Keep every N-th frame before max-frame sampling.")
    parser.add_argument("--symlink", action="store_true", help="Symlink instead of copying frames.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite same output filenames.")
    parser.add_argument("--single-frame", help="Also export the middle selected frame to this path for object C.")
    args = parser.parse_args()

    co3d_root = Path(args.co3d_root)
    sequences = discover_sequences(co3d_root, args.category)

    if args.list:
        for i, seq in enumerate(sequences[: args.limit]):
            print(f"{i:04d}  {seq.category:20s}  {seq.name:35s}  frames={seq.frame_count:4d}  {seq.image_dir}")
        if len(sequences) > args.limit:
            print(f"... {len(sequences) - args.limit} more sequence(s). Increase --limit to show more.")
        return 0

    sequence = choose_sequence(sequences, args.sequence, args.index)
    frames = image_files(sequence.image_dir)
    selected = sample_frames(frames, args.max_frames, args.stride)
    if not selected:
        raise SystemExit(f"No image frames found in {sequence.image_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    width = max(6, len(str(len(selected))))
    for i, frame in enumerate(selected, 1):
        dst = output_dir / f"{i:0{width}d}{frame.suffix.lower()}"
        copy_or_link(frame, dst, args.symlink, args.overwrite)

    if args.single_frame:
        single_path = Path(args.single_frame)
        single_path.parent.mkdir(parents=True, exist_ok=True)
        copy_or_link(selected[len(selected) // 2], single_path, False, args.overwrite)

    write_manifest(output_dir, sequence, selected, args.symlink)
    print(f"Selected CO3D sequence: {sequence.category}/{sequence.name}")
    print(f"Frames written: {len(selected)} -> {output_dir}")
    print(f"Manifest: {output_dir / 'co3d_selection_manifest.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
