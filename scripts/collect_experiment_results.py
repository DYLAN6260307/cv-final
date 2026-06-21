#!/usr/bin/env python3
"""Collect experiment logs and metrics into report-ready tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRIC_KEYS = {
    "psnr": "psnr",
    "ssim": "ssim",
    "lpips": "lpips",
    "loss": "loss",
    "train_loss": "train_loss",
    "eval_loss": "eval_loss",
    "action_l1": "action_l1",
    "action l1": "action_l1",
    "success_rate": "success_rate",
    "success rate": "success_rate",
    "episode_success": "success_rate",
    "rollout_length": "rollout_length",
    "rollout length": "rollout_length",
}
TEXT_PATTERNS = [
    re.compile(r"(?i)\b(PSNR|SSIM|LPIPS)\b\s*[:=]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)"),
    re.compile(r"(?i)\b(Action[ _-]?L1|Success[ _-]?Rate|train_loss|eval_loss|loss|rollout[ _-]?length)\b\s*[:=]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)"),
]


def as_project_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def flatten_experiments(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in ("task1", "task2"):
        for exp in (config.get(task, {}) or {}).get("experiments", []) or []:
            item = dict(exp)
            item["task"] = task
            item["tags"] = list(item.get("tags", []) or [])
            item["expected_outputs"] = list(item.get("expected_outputs", []) or [])
            rows.append(item)
    return rows


def latest_records(exp_root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    jsonl = exp_root / "run_records.jsonl"
    if jsonl.exists():
        with jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = record.get("name")
                if not name:
                    continue
                records[name] = record

    status_dir = exp_root / "status"
    if status_dir.exists():
        for path in status_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            name = record.get("name") or path.stem
            records[name] = record
    return records


def normalize_key(key: str) -> str | None:
    key = str(key).strip().lower().replace("-", "_")
    key = re.sub(r"[^a-z0-9_ ]+", "", key)
    key = key.replace("__", "_")
    if key in METRIC_KEYS:
        return METRIC_KEYS[key]
    compact = key.replace("_", " ")
    return METRIC_KEYS.get(compact)


def coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def add_metric(metrics: dict[str, float], key: str, value: Any) -> None:
    normalized = normalize_key(key)
    number = coerce_float(value)
    if normalized and number is not None:
        metrics[normalized] = number


def walk_json(obj: Any, metrics: dict[str, float], prefix: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            add_metric(metrics, key, value)
            walk_json(value, metrics, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, list):
        for value in obj[-5:]:
            walk_json(value, metrics, prefix)


def parse_json_file(path: Path) -> dict[str, float]:
    metrics: dict[str, float] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".jsonl":
        for line in text.splitlines()[-200:]:
            try:
                walk_json(json.loads(line), metrics)
            except json.JSONDecodeError:
                continue
    else:
        try:
            walk_json(json.loads(text), metrics)
        except json.JSONDecodeError:
            pass
    return metrics


def parse_csv_file(path: Path) -> dict[str, float]:
    metrics: dict[str, float] = {}
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return metrics
    for row in rows[-5:]:
        for key, value in row.items():
            add_metric(metrics, key or "", value)
    return metrics


def parse_text_file(path: Path) -> dict[str, float]:
    metrics: dict[str, float] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[-200000:]
    except OSError:
        return metrics
    for pattern in TEXT_PATTERNS:
        for key, value in pattern.findall(text):
            add_metric(metrics, key, value)
    return metrics


def merge_metrics(target: dict[str, float], source: dict[str, float]) -> None:
    for key, value in source.items():
        target[key] = value


def candidate_dirs(exp: dict[str, Any], record: dict[str, Any] | None) -> list[Path]:
    dirs: list[Path] = []
    for output in exp.get("expected_outputs", []) or []:
        path = as_project_path(output)
        dirs.append(path if path.is_dir() else path.parent)
        if path.parent.name.startswith("iteration_"):
            dirs.append(path.parent.parent.parent)

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in dirs:
        path = path.resolve()
        if path not in seen and path.exists():
            unique.append(path)
            seen.add(path)
    return unique


def scan_metrics(exp: dict[str, Any], record: dict[str, Any] | None) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if record and record.get("log_file"):
        log_path = as_project_path(record["log_file"])
        if log_path.exists():
            merge_metrics(metrics, parse_text_file(log_path))
    for directory in candidate_dirs(exp, record):
        files: list[Path] = []
        for pattern in ("*.json", "*.jsonl", "*.csv", "*.txt", "*.log"):
            files.extend(directory.glob(pattern))
        if len(files) > 80:
            files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:80]
        for path in files:
            if path.suffix in {".json", ".jsonl"}:
                merge_metrics(metrics, parse_json_file(path))
            elif path.suffix == ".csv":
                merge_metrics(metrics, parse_csv_file(path))
            else:
                merge_metrics(metrics, parse_text_file(path))
    return metrics


def output_state(exp: dict[str, Any]) -> tuple[str, bool | None]:
    checks = []
    for output in exp.get("expected_outputs", []) or []:
        checks.append(as_project_path(output).exists())
    if not checks:
        return "", None
    return "; ".join("yes" if ok else "no" for ok in checks), all(checks)


def format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return ",".join(str(v) for v in value)
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: format_cell(row.get(col)) for col in columns})


def write_markdown(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        cells = [format_cell(row.get(col)).replace("|", "/") for col in columns]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect HW3 experiment results.")
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--task", action="append", choices=["task1", "task2"], help="Task filter. Repeatable.")
    parser.add_argument("--output-csv", default="report/tables/experiment_results.csv")
    parser.add_argument("--output-md", default="report/tables/experiment_results.md")
    parser.add_argument("--summary-json", default="outputs/experiments/summary.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(as_project_path(args.config))
    project = config.get("project", {}) or {}
    exp_root = as_project_path(project.get("experiment_root", "outputs/experiments"))
    records = latest_records(exp_root)
    task_filter = set(args.task or [])

    rows: list[dict[str, Any]] = []
    for exp in flatten_experiments(config):
        if task_filter and exp["task"] not in task_filter:
            continue
        record = records.get(exp["name"], {})
        metrics = scan_metrics(exp, record)
        expected_text, expected_ready = output_state(exp)
        row = {
            "task": exp["task"],
            "name": exp["name"],
            "stage": exp.get("stage"),
            "tags": exp.get("tags", []),
            "status": record.get("status", "not_run"),
            "returncode": record.get("returncode"),
            "duration_h": record.get("duration_hours"),
            "peak_gpu_mem_mb": record.get("peak_gpu_memory_mb"),
            "expected_ready": expected_ready,
            "expected_outputs": expected_text,
            "psnr": metrics.get("psnr"),
            "ssim": metrics.get("ssim"),
            "lpips": metrics.get("lpips"),
            "loss": metrics.get("loss") or metrics.get("train_loss") or metrics.get("eval_loss"),
            "action_l1": metrics.get("action_l1"),
            "success_rate": metrics.get("success_rate"),
            "rollout_length": metrics.get("rollout_length"),
            "log_file": record.get("log_file"),
        }
        rows.append(row)

    columns = [
        "task",
        "name",
        "stage",
        "status",
        "duration_h",
        "peak_gpu_mem_mb",
        "expected_ready",
        "psnr",
        "ssim",
        "lpips",
        "loss",
        "action_l1",
        "success_rate",
        "rollout_length",
        "log_file",
    ]
    write_csv(as_project_path(args.output_csv), rows, columns)
    write_markdown(as_project_path(args.output_md), rows, columns)
    as_project_path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    as_project_path(args.summary_json).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {relpath(as_project_path(args.output_csv))}")
    print(f"Wrote {relpath(as_project_path(args.output_md))}")
    print(f"Wrote {relpath(as_project_path(args.summary_json))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())