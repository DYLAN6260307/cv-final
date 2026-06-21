# Data Setup

This project uses three data sources:

1. User-captured object data for Task 1 object A and object C.
2. Mip-NeRF 360 scenes for Task 1 background reconstruction.
3. CALVIN environments A/B/C/D for Task 2 ACT training and zero-shot testing.

## Task 1: User-captured Object Data

These assets cannot be downloaded automatically because they are part of the assignment.

Recommended layout:

```text
data/task1/object_a/images/000001.jpg
data/task1/object_a/images/000002.jpg
...
data/task1/object_c/input.png
```

Object A capture advice:

- Use 80-180 images around one object, or extract frames from a stable orbit video.
- Keep the object still and move the camera around it.
- Avoid motion blur and reflective/transparent surfaces.
- Use diffuse lighting and a textured background so COLMAP can estimate poses.
- Prefer 4K/30fps video if the phone supports it; 1080p/30fps is acceptable for a first run.
- Lock focus, exposure, and white balance before recording.
- Do not use digital zoom, portrait mode, beauty filters, heavy HDR, or ultra-wide distortion if avoidable.
- Move slowly and smoothly. One full orbit should take about 30-60 seconds.
- Keep the object visible in every frame and leave margins around it.
- Shoot at least two camera heights: one slightly above the object and one near object height.
- Add a few close-up frames for texture detail, but keep enough overlap with the main orbit.
- A matte, textured object is much easier than a transparent, reflective, black glossy, or thin object.
- The background should have texture for COLMAP, but the object should still be easy to segment visually.

Recommended video capture plan for object A:

```text
Pass 1: horizontal orbit, 360 degrees, 30-60 seconds
Pass 2: slightly higher orbit, 360 degrees, 30-60 seconds
Pass 3: optional close detail orbit, 20-30 seconds
```

Recommended extracted frames:

```text
First smoke test: 50-80 frames
Final reconstruction: 120-180 frames
```

Object C advice:

- Use one clear image with the whole object visible.
- Remove the background before running Magic123.
- Keep the object centered with enough margin.

If you captured a video for object A:

```bash
bash scripts/task1_extract_frames.sh data/task1/raw/object_a.mp4 data/task1/object_a/images 3
```

The last argument is FPS for frame extraction.

## Task 1: Mip-NeRF 360 Background

The official Mip-NeRF 360 page provides dataset downloads. The standard package is:

```text
https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
```

Download and extract a scene:

```bash
bash scripts/download_datasets.sh mipnerf360 data/task1/background garden
```

You may replace `garden` with `counter`, `bicycle`, `kitchen`, `room`, `bonsai`, or `stump` if the extracted package contains that scene.

For a V100, `counter` or `room` is usually easier than large outdoor scenes. `garden` is visually impressive but heavier.

## Task 2: CALVIN

CALVIN provides an official dataset download script. The assignment needs A/B/C for training and D for zero-shot testing, so the full split is recommended:

```bash
bash scripts/download_datasets.sh calvin data/task2/calvin ABCD
```

For a fast environment check, use the debug split first:

```bash
bash scripts/download_datasets.sh calvin data/task2/calvin debug
```

After downloading the full split, convert the relevant data to LeRobot format:

```bash
python scripts/task2_convert_calvin_to_lerobot.py \
  --calvin-root data/task2/calvin \
  --envs B \
  --repo-id local/calvin_env_b \
  --output-root data/task2/lerobot

python scripts/task2_convert_calvin_to_lerobot.py \
  --calvin-root data/task2/calvin \
  --envs A B C \
  --repo-id local/calvin_env_abc \
  --output-root data/task2/lerobot
```

The converter may need a small path adjustment after the exact CALVIN directory layout is confirmed on the server. Run `--dry-run` first:

```bash
python scripts/task2_convert_calvin_to_lerobot.py \
  --calvin-root data/task2/calvin \
  --envs B \
  --repo-id local/calvin_env_b \
  --output-root data/task2/lerobot \
  --dry-run
```
