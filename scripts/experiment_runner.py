#!/usr/bin/env python3
"""Run configured CV final experiments with logs, resume, and GPU monitoring."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUCCESS_STATUSES = {"success", "allowed_failure", "skipped_existing"}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def as_project_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def flatten_experiments(config: dict[str, Any]) -> list[dict[str, Any]]:
    experiments: list[dict[str, Any]] = []
    defaults = config.get("defaults", {}) or {}
    project = config.get("project", {}) or {}

    for task_name in ("task1", "task2"):
        task_cfg = config.get(task_name, {}) or {}
        for index, exp in enumerate(task_cfg.get("experiments", []) or []):
            item = dict(exp)
            item["task"] = task_name
            item["index"] = index
            item["shell"] = item.get("shell", defaults.get("shell", "bash"))
            item["timeout_hours"] = float(item.get("timeout_hours", defaults.get("timeout_hours", 72)))
            item["gpu_monitor_interval_seconds"] = float(
                item.get(
                    "gpu_monitor_interval_seconds",
                    defaults.get("gpu_monitor_interval_seconds", 30),
                )
            )
            item["env"] = {**(defaults.get("env", {}) or {}), **(item.get("env", {}) or {})}
            item["project"] = project
            item["task_description"] = task_cfg.get("description", "")
            item["tags"] = list(item.get("tags", []) or [])
            item["expected_outputs"] = list(item.get("expected_outputs", []) or [])
            experiments.append(item)
    return experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run configured HW3 experiments.")
    parser.add_argument("--config", default="configs/experiments.yaml", help="Experiment YAML path.")
    parser.add_argument("--task", action="append", choices=["task1", "task2"], help="Task filter. Repeatable.")
    parser.add_argument("--stage", action="append", help="Stage filter, e.g. prepare/train/eval/render.")
    parser.add_argument("--tag", action="append", help="Run experiments containing any of these tags. Repeatable.")
    parser.add_argument("--skip-tag", action="append", help="Skip experiments containing any of these tags.")
    parser.add_argument("--name", action="append", help="Run exact experiment name. Repeatable.")
    parser.add_argument("--start-at", help="Start at this experiment name after other filters.")
    parser.add_argument("--stop-after", help="Stop after this experiment name after other filters.")
    parser.add_argument("--max-experiments", type=int, help="Limit number of selected experiments.")
    parser.add_argument("--skip-optional", action="store_true", help="Skip experiments tagged improvement or allow_failure.")
    parser.add_argument("--dry-run", action="store_true", help="Print selected commands without executing them.")
    parser.add_argument("--list", action="store_true", help="List selected experiments and exit.")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True, help="Skip completed experiments.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Do not skip completed experiments.")
    parser.add_argument("--force", action="store_true", help="Run even if a previous successful status exists.")
    parser.add_argument("--continue-on-failure", action="store_true", help="Continue after a non-optional failure.")
    return parser.parse_args()


def selected_experiments(experiments: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    task_filter = set(args.task or [])
    stage_filter = set(args.stage or [])
    tag_filter = set(args.tag or [])
    skip_tags = set(args.skip_tag or [])
    name_filter = set(args.name or [])

    for exp in experiments:
        tags = set(exp.get("tags", []))
        if task_filter and exp["task"] not in task_filter:
            continue
        if stage_filter and exp.get("stage") not in stage_filter:
            continue
        if tag_filter and not (tags & tag_filter):
            continue
        if skip_tags and (tags & skip_tags):
            continue
        if name_filter and exp.get("name") not in name_filter:
            continue
        if args.skip_optional and (exp.get("allow_failure") or "improvement" in tags):
            continue
        selected.append(exp)

    if args.start_at:
        names = [exp["name"] for exp in selected]
        if args.start_at not in names:
            raise SystemExit(f"--start-at not found after filters: {args.start_at}")
        selected = selected[names.index(args.start_at) :]

    if args.stop_after:
        names = [exp["name"] for exp in selected]
        if args.stop_after not in names:
            raise SystemExit(f"--stop-after not found after filters: {args.stop_after}")
        selected = selected[: names.index(args.stop_after) + 1]

    if args.max_experiments is not None:
        selected = selected[: args.max_experiments]
    return selected


def project_dirs(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    project = config.get("project", {}) or {}
    exp_root = as_project_path(project.get("experiment_root", "outputs/experiments"))
    log_root = as_project_path(project.get("log_root", "outputs/experiments/logs"))
    status_root = exp_root / "status"
    ensure_dir(exp_root)
    ensure_dir(log_root)
    ensure_dir(status_root)
    return exp_root, log_root, status_root


def status_path(status_root: Path, name: str) -> Path:
    return status_root / f"{name}.json"


def read_status(status_root: Path, name: str) -> dict[str, Any] | None:
    path = status_path(status_root, name)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def expected_outputs_state(exp: dict[str, Any]) -> dict[str, bool]:
    state: dict[str, bool] = {}
    for output in exp.get("expected_outputs", []) or []:
        state[output] = as_project_path(output).exists()
    return state


def is_complete(exp: dict[str, Any], status_root: Path) -> bool:
    latest = read_status(status_root, exp["name"])
    if not latest or latest.get("status") not in SUCCESS_STATUSES:
        return False
    expected = expected_outputs_state(exp)
    return all(expected.values()) if expected else True


def write_json(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def append_record(exp_root: Path, record: dict[str, Any]) -> None:
    ensure_dir(exp_root)
    with (exp_root / "run_records.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def command_argv(command: str, shell_name: str) -> list[str]:
    shell_name = shell_name.lower()
    if shell_name == "bash":
        bash = shutil.which("bash") or shutil.which("sh")
        if not bash:
            raise RuntimeError("No bash/sh executable found. Use --dry-run locally or run on Linux.")
        return [bash, "-c", command]
    if shell_name == "sh":
        sh = shutil.which("sh")
        if not sh:
            raise RuntimeError("No sh executable found.")
        return [sh, "-c", command]
    if shell_name in {"powershell", "pwsh"}:
        exe = shutil.which(shell_name) or shutil.which("powershell") or shutil.which("pwsh")
        if not exe:
            raise RuntimeError("No PowerShell executable found.")
        return [exe, "-NoProfile", "-Command", command]
    return [command]


class GpuMonitor:
    def __init__(self, csv_path: Path, interval_seconds: float) -> None:
        self.csv_path = csv_path
        self.interval_seconds = max(interval_seconds, 1.0)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.peak_memory_mb: int | None = None
        self.enabled = shutil.which("nvidia-smi") is not None

    def start(self) -> None:
        if not self.enabled:
            return
        ensure_dir(self.csv_path.parent)
        with self.csv_path.open("w", encoding="utf-8") as f:
            f.write("time,gpu_index,gpu_name,memory_used_mb,memory_total_mb,utilization_gpu_percent\n")
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)

    def _loop(self) -> None:
        query = [
            "nvidia-smi",
            "--query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self.stop_event.is_set():
            try:
                result = subprocess.run(query, capture_output=True, text=True, timeout=10, check=False)
                if result.stdout.strip():
                    with self.csv_path.open("a", encoding="utf-8") as f:
                        for line in result.stdout.strip().splitlines():
                            f.write(line + "\n")
                            parts = [p.strip() for p in line.split(",")]
                            if len(parts) >= 4:
                                try:
                                    used = int(float(parts[3]))
                                    self.peak_memory_mb = max(self.peak_memory_mb or 0, used)
                                except ValueError:
                                    pass
            except Exception:
                pass
            self.stop_event.wait(self.interval_seconds)


def stream_output(proc: subprocess.Popen[str], log_path: Path, exp_name: str) -> threading.Thread:
    def _reader() -> None:
        with log_path.open("w", encoding="utf-8", newline="") as log:
            log.write(f"# Experiment: {exp_name}\n")
            log.write(f"# Started: {now_iso()}\n\n")
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                log.write(line)
                log.flush()
                sys.stdout.write(f"[{exp_name}] {line}")
                sys.stdout.flush()
    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return thread


def run_experiment(exp: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    name = exp["name"]
    command = " ".join(str(exp["command"]).split())
    project = config.get("project", {}) or {}
    exp_root = as_project_path(project.get("experiment_root", "outputs/experiments"))
    log_root = as_project_path(project.get("log_root", "outputs/experiments/logs"))
    status_root = exp_root / "status"

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_root / f"{name}_{run_id}.log"
    gpu_csv = log_root / f"{name}_{run_id}_gpu.csv"
    cwd = as_project_path(exp.get("cwd", "."))
    env = os.environ.copy()
    env.update({k: str(v) for k, v in (exp.get("env", {}) or {}).items()})

    record: dict[str, Any] = {
        "name": name,
        "task": exp["task"],
        "stage": exp.get("stage"),
        "tags": exp.get("tags", []),
        "description": exp.get("description", ""),
        "command": command,
        "cwd": relpath(cwd),
        "log_file": relpath(log_path),
        "gpu_log_file": relpath(gpu_csv),
        "allow_failure": bool(exp.get("allow_failure", False)),
        "expected_outputs": {},
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }

    if args.dry_run:
        record.update(
            status="dry_run",
            start_time=now_iso(),
            end_time=now_iso(),
            expected_outputs=expected_outputs_state(exp),
        )
        print(f"\n[dry-run] {name}\n  {command}\n")
        return record

    exp_root, log_root, status_root = project_dirs(config)
    log_path = log_root / f"{name}_{run_id}.log"
    gpu_csv = log_root / f"{name}_{run_id}_gpu.csv"
    record["log_file"] = relpath(log_path)
    record["gpu_log_file"] = relpath(gpu_csv)

    if args.resume and not args.force and is_complete(exp, status_root):
        record.update(
            status="skipped_existing",
            start_time=now_iso(),
            end_time=now_iso(),
            expected_outputs=expected_outputs_state(exp),
        )
        write_json(status_path(status_root, name), record)
        append_record(exp_root, record)
        print(f"[skip] {name}: previous successful run found")
        return record
    timeout_seconds = exp["timeout_hours"] * 3600
    monitor = GpuMonitor(gpu_csv, exp["gpu_monitor_interval_seconds"])
    start = time.time()
    record["start_time"] = now_iso()

    ensure_dir(log_path.parent)
    print(f"\n[run] {name}\n  log: {relpath(log_path)}\n  cmd: {command}")
    monitor.start()
    proc: subprocess.Popen[str] | None = None
    timed_out = False
    try:
        proc = subprocess.Popen(
            command_argv(command, exp["shell"]),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        reader = stream_output(proc, log_path, name)
        while proc.poll() is None:
            if time.time() - start > timeout_seconds:
                timed_out = True
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(1)
        reader.join(timeout=10)
        returncode = proc.returncode
    finally:
        monitor.stop()

    duration_seconds = time.time() - start
    expected = expected_outputs_state(exp)
    if timed_out:
        status = "timeout"
    elif returncode == 0:
        status = "success"
    elif exp.get("allow_failure"):
        status = "allowed_failure"
    else:
        status = "failed"

    record.update(
        status=status,
        returncode=returncode,
        end_time=now_iso(),
        duration_seconds=round(duration_seconds, 3),
        duration_hours=round(duration_seconds / 3600, 4),
        peak_gpu_memory_mb=monitor.peak_memory_mb,
        expected_outputs=expected,
        expected_outputs_ready=all(expected.values()) if expected else None,
    )
    write_json(status_path(status_root, name), record)
    append_record(exp_root, record)

    if status == "failed":
        print(f"[fail] {name}: return code {returncode}")
    elif status == "timeout":
        print(f"[timeout] {name}: exceeded {exp['timeout_hours']} hours")
    else:
        print(f"[done] {name}: {status}, {record['duration_hours']} h")
    return record


def print_list(experiments: list[dict[str, Any]]) -> None:
    for exp in experiments:
        tags = ",".join(exp.get("tags", []))
        print(f"{exp['task']:5s} {exp.get('stage', '-'):<8s} {exp['name']:<42s} [{tags}]")


def main() -> int:
    args = parse_args()
    config_path = as_project_path(args.config)
    config = load_config(config_path)
    experiments = selected_experiments(flatten_experiments(config), args)

    if not experiments:
        print("No experiments selected.")
        return 0
    if args.list:
        print_list(experiments)
        return 0

    failed = False
    for exp in experiments:
        record = run_experiment(exp, config, args)
        if record.get("status") in {"failed", "timeout"}:
            failed = True
            if not args.continue_on_failure:
                break
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())