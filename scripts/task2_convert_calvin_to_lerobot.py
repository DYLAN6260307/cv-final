import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image


def find_env_dir(calvin_root: Path, env: str) -> Path:
    candidates = [
        calvin_root / f"env_{env.lower()}",
        calvin_root / f"env_{env.upper()}",
        calvin_root / env.lower(),
        calvin_root / env.upper(),
        calvin_root / f"training_{env.upper()}",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find CALVIN environment {env} under {calvin_root}")


def load_step(path: Path):
    data = np.load(path, allow_pickle=True)
    rgb_static = data.get("rgb_static")
    rgb_gripper = data.get("rgb_gripper")
    robot_obs = data.get("robot_obs")
    action = data.get("actions")
    if action is None:
        action = data.get("rel_actions")
    if rgb_static is None or action is None:
        raise ValueError(f"Missing expected CALVIN keys in {path}")
    return rgb_static, rgb_gripper, robot_obs, action


def to_uint8_image(array):
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def iter_episode_files(env_dir: Path):
    files = sorted(env_dir.glob("episode_*.npz"))
    if not files:
        files = sorted(env_dir.glob("*.npz"))
    for file in files:
        yield file


def step_index(path: Path):
    match = re.search(r"(\d+)", path.stem)
    if match is None:
        return None
    return int(match.group(1))


def load_language_ranges(env_dir: Path, env: str, step_files):
    ann_candidates = [
        env_dir / "lang_annotations" / "auto_lang_ann.npy",
        env_dir / "auto_lang_ann.npy",
        env_dir.parent / "lang_annotations" / "auto_lang_ann.npy",
    ]
    file_by_index = {step_index(path): path for path in step_files if step_index(path) is not None}
    for ann_path in ann_candidates:
        if not ann_path.exists():
            continue
        annotations = np.load(ann_path, allow_pickle=True).item()
        indices = annotations.get("info", {}).get("indx", [])
        language = annotations.get("language", {}).get("ann", [])
        ranges = []
        for i, pair in enumerate(indices):
            start, end = int(pair[0]), int(pair[1])
            files = [file_by_index[idx] for idx in range(start, end + 1) if idx in file_by_index]
            if not files:
                continue
            task = str(language[i]) if i < len(language) else f"CALVIN environment {env}"
            ranges.append((files, task))
        if ranges:
            return ranges

    return [(step_files, f"CALVIN environment {env}")]


def main():
    parser = argparse.ArgumentParser(description="Convert CALVIN npz files into a LeRobot dataset skeleton.")
    parser.add_argument("--calvin-root", required=True)
    parser.add_argument("--envs", nargs="+", required=True, help="Environment names, e.g. B or A B C")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    calvin_root = Path(args.calvin_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    first_step = None
    env_dirs = [find_env_dir(calvin_root, env) for env in args.envs]
    for env_dir in env_dirs:
        first_step = next(iter_episode_files(env_dir), None)
        if first_step is not None:
            break
    if first_step is None:
        raise FileNotFoundError("No CALVIN npz files found.")

    rgb_static, rgb_gripper, robot_obs, action = load_step(first_step)
    features = {
        "observation.images.rgb_static": {
            "dtype": "image",
            "shape": tuple(rgb_static.shape),
            "names": ["height", "width", "channel"],
        },
        "action": {
            "dtype": "float32",
            "shape": tuple(np.asarray(action).shape),
            "names": ["action"],
        },
    }
    if rgb_gripper is not None:
        features["observation.images.rgb_gripper"] = {
            "dtype": "image",
            "shape": tuple(rgb_gripper.shape),
            "names": ["height", "width", "channel"],
        }
    if robot_obs is not None:
        features["observation.state"] = {
            "dtype": "float32",
            "shape": tuple(np.asarray(robot_obs).shape),
            "names": ["state"],
        }

    if args.dry_run:
        print("Detected features:")
        for key, value in features.items():
            print(key, value)
        return

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=output_root / args.repo_id.replace("/", "__"),
        robot_type="franka_panda",
        features=features,
        use_videos=True,
    )

    for env, env_dir in zip(args.envs, env_dirs):
        step_files = list(iter_episode_files(env_dir))
        for episode_files, task in load_language_ranges(env_dir, env, step_files):
            for step_file in episode_files:
                rgb_static, rgb_gripper, robot_obs, action = load_step(step_file)
                frame = {
                    "observation.images.rgb_static": to_uint8_image(rgb_static),
                    "action": np.asarray(action, dtype=np.float32),
                    "task": task,
                }
                if rgb_gripper is not None:
                    frame["observation.images.rgb_gripper"] = to_uint8_image(rgb_gripper)
                if robot_obs is not None:
                    frame["observation.state"] = np.asarray(robot_obs, dtype=np.float32)
                dataset.add_frame(frame)

            dataset.save_episode()

    dataset.consolidate()
    print(f"LeRobot dataset written to {dataset.root}")


if __name__ == "__main__":
    main()
