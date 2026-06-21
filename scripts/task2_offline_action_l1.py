#!/usr/bin/env python3
"""Offline Action L1 evaluation for Task 2 CALVIN-LeRobot checkpoints.

This script avoids interactive CALVIN rollout. It loads a trained LeRobot ACT
policy and a held-out LeRobot dataset, then reports action error on dataset
samples. Prefer the policy's training-style forward loss when available; fall
back to `select_action` if needed.
"""

from __future__ import annotations

import argparse
import csv
import io
import importlib
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


ACTION_KEY = "action"
IMAGE_KEYS = (
    "observation.images.image",
    "image",
)
WRIST_IMAGE_KEYS = (
    "observation.images.wrist_image",
    "wrist_image",
)
STATE_KEYS = (
    "observation.state",
    "state",
)
ACTION_KEYS = (
    "action",
    "actions",
)


def import_attr(module_name: str, attr_name: str) -> Any:
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def load_act_policy(policy_path: Path, device: torch.device) -> torch.nn.Module:
    errors: list[str] = []
    candidates = [
        ("lerobot.policies.act.modeling_act", "ACTPolicy"),
        ("lerobot.policies.act.policy", "ACTPolicy"),
        ("lerobot.common.policies.act.modeling_act", "ACTPolicy"),
        ("lerobot.common.policies.act.policy", "ACTPolicy"),
    ]
    for module_name, attr_name in candidates:
        try:
            policy_cls = import_attr(module_name, attr_name)
            policy = policy_cls.from_pretrained(str(policy_path))
            policy.to(device)
            policy.eval()
            return policy
        except Exception as exc:  # pragma: no cover - depends on server LeRobot version
            errors.append(f"{module_name}.{attr_name}: {exc}")

    message = [
        "Could not load ACT policy with known LeRobot APIs.",
        f"Policy path: {policy_path}",
        "Tried:",
        *[f"  - {item}" for item in errors],
    ]
    raise RuntimeError("\n".join(message))


def read_policy_config(policy_path: Path) -> dict[str, Any]:
    path = policy_path / "config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_dataset_info(dataset_root: Path) -> dict[str, Any]:
    path = dataset_root / "meta" / "info.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_nested(data: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def infer_chunk_size(policy: torch.nn.Module, policy_config: dict[str, Any], fallback: int) -> int:
    for obj in (getattr(policy, "config", None), getattr(policy, "cfg", None), policy_config):
        for name in ("chunk_size", "n_action_steps"):
            value = getattr(obj, name, None) if not isinstance(obj, dict) else obj.get(name)
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
    return fallback


def infer_delta_timestamps(
    policy: torch.nn.Module,
    policy_config: dict[str, Any],
    dataset_info: dict[str, Any],
    chunk_size: int,
) -> dict[str, list[float]] | None:
    for obj in (getattr(policy, "config", None), getattr(policy, "cfg", None)):
        fn = getattr(obj, "get_delta_timestamps", None)
        if callable(fn):
            value = fn()
            if value:
                return value

    fps = dataset_info.get("fps") or get_nested(dataset_info, ["video_info", "fps"])
    try:
        fps_float = float(fps)
    except (TypeError, ValueError):
        fps_float = 30.0

    if chunk_size <= 1:
        return None
    return {ACTION_KEY: [i / fps_float for i in range(chunk_size)]}


def load_lerobot_dataset(
    dataset_root: Path,
    dataset_repo_id: str,
    delta_timestamps: dict[str, list[float]] | None,
) -> Any:
    errors: list[str] = []
    dataset_cls = None
    for module_name in (
        "lerobot.datasets.lerobot_dataset",
        "lerobot.common.datasets.lerobot_dataset",
    ):
        try:
            dataset_cls = import_attr(module_name, "LeRobotDataset")
            break
        except Exception as exc:  # pragma: no cover - depends on server LeRobot version
            errors.append(f"{module_name}.LeRobotDataset: {exc}")

    if dataset_cls is None:
        raise RuntimeError("Could not import LeRobotDataset:\n" + "\n".join(errors))

    attempts = [
        dict(repo_id=dataset_repo_id, root=str(dataset_root), delta_timestamps=delta_timestamps),
        dict(repo_id=dataset_repo_id, root=str(dataset_root)),
    ]
    constructor_errors: list[str] = []
    for kwargs in attempts:
        try:
            clean_kwargs = {key: value for key, value in kwargs.items() if value is not None}
            return dataset_cls(**clean_kwargs)
        except Exception as exc:  # pragma: no cover - depends on server LeRobot version
            constructor_errors.append(f"{kwargs}: {exc}")

    raise RuntimeError("Could not construct LeRobotDataset:\n" + "\n".join(constructor_errors))


def move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def find_first_key(data: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        if key in data:
            return key
    return None


def to_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value
    return torch.as_tensor(value)


def normalize_image_tensor(value: Any, root: Path | None = None) -> torch.Tensor:
    if isinstance(value, dict):
        if "array" in value:
            value = value["array"]
        elif "bytes" in value and value["bytes"] is not None:
            if Image is None:
                raise RuntimeError("Pillow is required to decode image bytes from parquet.")
            with Image.open(io.BytesIO(value["bytes"])) as image:
                value = image.convert("RGB")
        elif "path" in value:
            path = Path(value["path"])
            if root is not None and not path.is_absolute():
                path = root / path
            if Image is None:
                raise RuntimeError("Pillow is required to decode image paths from parquet.")
            with Image.open(path) as image:
                value = image.convert("RGB")
        else:
            raise RuntimeError(f"Unsupported image dict keys: {sorted(value)}")

    if Image is not None and isinstance(value, Image.Image):
        image = value.convert("RGB")
        width, height = image.size
        tensor = torch.as_tensor(list(image.getdata()), dtype=torch.float32).reshape(height, width, 3)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        if Image is None:
            raise RuntimeError("Pillow is required to decode raw image bytes from parquet.")
        with Image.open(io.BytesIO(bytes(value))) as image:
            image = image.convert("RGB")
            width, height = image.size
            tensor = torch.as_tensor(list(image.getdata()), dtype=torch.float32).reshape(height, width, 3)
    else:
        tensor = to_tensor(value)

    if tensor.ndim == 1:
        side = int(math.sqrt(tensor.numel() / 3))
        if side > 0 and side * side * 3 == tensor.numel():
            tensor = tensor.reshape(side, side, 3)
    if tensor.ndim == 3 and tensor.shape[-1] in (1, 3, 4):
        tensor = tensor.permute(2, 0, 1)
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    if tensor.numel() and float(tensor.max()) > 2.0:
        tensor = tensor / 255.0
    return tensor


def normalize_vector_tensor(value: Any) -> torch.Tensor:
    tensor = to_tensor(value)
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    return tensor


class ParquetLeRobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: Path,
        max_frames: int | None,
        start_index: int,
        stride: int,
        chunk_size: int,
    ) -> None:
        self.root = root
        self.chunk_size = chunk_size
        files = sorted((root / "data").rglob("*.parquet"))
        if not files:
            raise RuntimeError(f"No parquet files found under {root / 'data'}")

        frames: list[dict[str, Any]] = []
        for file_path in files:
            df = pd.read_parquet(file_path)
            if df.empty:
                continue
            df = df.reset_index(drop=True)
            action_key = find_first_key(dict.fromkeys(df.columns), ACTION_KEYS)
            if action_key is None:
                raise RuntimeError(f"No action column found in {file_path}. Columns: {list(df.columns)}")
            for row_index, row in df.iterrows():
                frames.append({"file": file_path, "row": int(row_index), "data": row.to_dict()})
                if max_frames is not None and len(frames) >= start_index + max_frames * stride:
                    break
            if max_frames is not None and len(frames) >= start_index + max_frames * stride:
                break

        indices = build_subset_indices(len(frames), max_frames, start_index, stride)
        self.frames = [frames[index] for index in indices]
        if not self.frames:
            raise RuntimeError("No parquet samples selected for evaluation.")

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frames[index]["data"]
        batch: dict[str, Any] = {}

        image_key = find_first_key(row, IMAGE_KEYS)
        if image_key is not None:
            batch["observation.images.image"] = normalize_image_tensor(row[image_key], self.root)

        wrist_key = find_first_key(row, WRIST_IMAGE_KEYS)
        if wrist_key is not None:
            batch["observation.images.wrist_image"] = normalize_image_tensor(row[wrist_key], self.root)

        state_key = find_first_key(row, STATE_KEYS)
        if state_key is not None:
            batch["observation.state"] = normalize_vector_tensor(row[state_key])

        action_key = find_first_key(row, ACTION_KEYS)
        if action_key is None:
            raise RuntimeError("No action column found in parquet row.")
        action = normalize_vector_tensor(row[action_key])
        batch[ACTION_KEY] = action
        return batch


def first_tensor_batch_size(batch: Any) -> int:
    if torch.is_tensor(batch):
        return int(batch.shape[0]) if batch.ndim > 0 else 1
    if isinstance(batch, dict):
        for value in batch.values():
            size = first_tensor_batch_size(value)
            if size:
                return size
    if isinstance(batch, (list, tuple)):
        for value in batch:
            size = first_tensor_batch_size(value)
            if size:
                return size
    return 0


def as_scalar(value: Any) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        return float(value.detach().mean().cpu())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def forward_metric(policy: torch.nn.Module, batch: dict[str, Any]) -> tuple[float, str, dict[str, float]]:
    output = policy(batch)
    if not isinstance(output, dict):
        value = as_scalar(output)
        if value is None:
            raise RuntimeError(f"Policy forward returned unsupported value: {type(output)}")
        return value, "forward", {"loss": value}

    metrics: dict[str, float] = {}
    for key, value in output.items():
        scalar = as_scalar(value)
        if scalar is not None and math.isfinite(scalar):
            metrics[key] = scalar

    for key in ("l1_loss", "action_l1", "action_l1_loss", "loss"):
        if key in metrics:
            return metrics[key], f"forward:{key}", metrics

    raise RuntimeError(f"Policy forward did not return a recognizable loss. Keys: {sorted(output)}")


def select_action_metric(policy: torch.nn.Module, batch: dict[str, Any]) -> tuple[float, str, dict[str, float]]:
    if ACTION_KEY not in batch:
        raise RuntimeError(f"Batch does not contain `{ACTION_KEY}` for L1 comparison.")
    if hasattr(policy, "reset"):
        policy.reset()
    pred = policy.select_action(batch)
    target = batch[ACTION_KEY]

    if not torch.is_tensor(pred) or not torch.is_tensor(target):
        raise RuntimeError("select_action fallback requires tensor predictions and tensor action targets.")

    if pred.ndim == 2 and target.ndim == 3:
        target = target[:, 0, :]
    elif pred.ndim == 3 and target.ndim == 2:
        pred = pred[:, 0, :]
    elif pred.ndim == 3 and target.ndim == 3:
        steps = min(pred.shape[1], target.shape[1])
        pred = pred[:, :steps, :]
        target = target[:, :steps, :]

    value = float(F.l1_loss(pred, target, reduction="mean").detach().cpu())
    return value, "select_action", {"action_l1": value}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_subset_indices(dataset_len: int, max_frames: int | None, start_index: int, stride: int) -> list[int]:
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if stride <= 0:
        raise ValueError("--stride must be positive")
    indices = list(range(start_index, dataset_len, stride))
    if max_frames is not None:
        indices = indices[:max_frames]
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline zero-shot Action L1 evaluation on a LeRobot dataset.")
    parser.add_argument("--policy", required=True, help="Path to checkpoint pretrained_model directory.")
    parser.add_argument("--dataset", required=True, help="Path to held-out LeRobot dataset root, e.g. env D.")
    parser.add_argument("--output", required=True, help="Output directory for metrics.json and batch_metrics.csv.")
    parser.add_argument("--dataset-repo-id", default="local/calvin_env_d")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=5000, help="Limit evaluated frames. Use -1 for all.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--backend", choices=["parquet", "lerobot"], default="parquet")
    parser.add_argument("--chunk-size", type=int, default=100, help="Fallback action chunk size if policy config lacks it.")
    parser.add_argument("--no-delta-timestamps", action="store_true")
    parser.add_argument("--no-select-action-fallback", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    policy_path = Path(args.policy)
    dataset_root = Path(args.dataset)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_frames = None if args.max_frames is not None and args.max_frames < 0 else args.max_frames
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    log: dict[str, Any] = {
        "policy": str(policy_path),
        "dataset": str(dataset_root),
        "dataset_repo_id": args.dataset_repo_id,
        "device": str(device),
        "batch_size": args.batch_size,
        "max_frames": max_frames,
        "start_index": args.start_index,
        "stride": args.stride,
    }
    write_json(output_dir / "eval_config.json", log)

    try:
        policy = load_act_policy(policy_path, device)
        policy_config = read_policy_config(policy_path)
        dataset_info = read_dataset_info(dataset_root)
        chunk_size = infer_chunk_size(policy, policy_config, args.chunk_size)
        delta_timestamps = None
        if not args.no_delta_timestamps:
            delta_timestamps = infer_delta_timestamps(policy, policy_config, dataset_info, chunk_size)

        if args.backend == "lerobot":
            dataset = load_lerobot_dataset(dataset_root, args.dataset_repo_id, delta_timestamps)
            indices = build_subset_indices(len(dataset), max_frames, args.start_index, args.stride)
            if not indices:
                raise RuntimeError("No dataset samples selected for evaluation.")
            eval_dataset = Subset(dataset, indices)
            selected_samples = len(indices)
            dataset_size = len(dataset)
        else:
            eval_dataset = ParquetLeRobotDataset(
                dataset_root,
                max_frames=max_frames,
                start_index=args.start_index,
                stride=args.stride,
                chunk_size=chunk_size,
            )
            selected_samples = len(eval_dataset)
            dataset_size = selected_samples

        loader = DataLoader(
            eval_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        rows: list[dict[str, Any]] = []
        total_weighted_l1 = 0.0
        total_frames = 0
        metric_sources: dict[str, int] = {}
        first_forward_error: str | None = None

        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                batch = move_to_device(batch, device)
                batch_size = first_tensor_batch_size(batch)
                try:
                    action_l1, source, extra = forward_metric(policy, batch)
                except Exception as exc:
                    if first_forward_error is None:
                        first_forward_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                    if args.no_select_action_fallback:
                        raise
                    action_l1, source, extra = select_action_metric(policy, batch)

                total_weighted_l1 += action_l1 * batch_size
                total_frames += batch_size
                metric_sources[source] = metric_sources.get(source, 0) + 1
                row = {
                    "batch_index": batch_index,
                    "batch_size": batch_size,
                    "action_l1": action_l1,
                    "metric_source": source,
                }
                row.update({f"extra_{key}": value for key, value in extra.items()})
                rows.append(row)

        action_l1_mean = total_weighted_l1 / max(total_frames, 1)
        metrics = {
            "policy": str(policy_path),
            "dataset": str(dataset_root),
            "dataset_repo_id": args.dataset_repo_id,
            "num_frames": total_frames,
            "dataset_size": dataset_size,
            "selected_samples": selected_samples,
            "action_l1": action_l1_mean,
            "metric_sources": metric_sources,
            "chunk_size": chunk_size,
            "delta_timestamps": delta_timestamps,
            "backend": args.backend,
            "first_forward_error": first_forward_error,
        }
        write_json(output_dir / "metrics.json", metrics)

        csv_path = output_dir / "batch_metrics.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            fieldnames = sorted({key for row in rows for key in row.keys()})
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Wrote {output_dir / 'metrics.json'}")
        print(f"Wrote {csv_path}")
        return 0
    except Exception as exc:
        error = {
            **log,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        write_json(output_dir / "error.json", error)
        print(error["traceback"], file=sys.stderr)
        print(f"Wrote {output_dir / 'error.json'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
