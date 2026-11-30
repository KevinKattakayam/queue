# Queue Abandonment Detection

Track people through configurable queue and service regions in prerecorded video. The standard pipeline writes an annotated video, visit events, state transitions, and a timeline chart. A strict cached replay is tuned for the single counter in `queue_video.MOV`.

## Quick start

Run these commands from the repository root. The project was verified on Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
python tools/generate_demo.py
python -m queue_abandonment.main
```

The synthetic demo checks that the pipeline runs and writes artifacts. Use labeled footage to measure detection accuracy. The first inference run can download `yolov8n.pt` through Ultralytics. For offline use, place the model weights at the `model_name` path in the configuration. The standard pipeline prefers H.264 when an encoder is available and can also write an `mp4v` video.

## Run a video

Private clips and model weights live outside Git. Place input video under `data/videos/` or pass its path with `--video`. The camera presets contain scene-specific polygons and output paths.

```bash
python -m queue_abandonment.main --config config/queue_video.yaml
python -m queue_abandonment.main --config config/queue_video1.yaml
```

For a new camera, copy the default configuration and edit its first ROI pair in an OpenCV window. Click at least three vertices each for the queue, service, and staff areas, then click the service anchor. Press Enter to confirm each selection. Membership is based on the bottom-center point of a person's bounding box.

```bash
cp config/config.yaml config/my_camera.yaml
python -m queue_abandonment.roi_selector --config config/my_camera.yaml --video data/videos/my_video.mp4
python -m queue_abandonment.main --config config/my_camera.yaml --video data/videos/my_video.mp4 --output-dir output/my_camera
```

Add `--preview-only` to the selector to save `output/roi_preview.png` without opening a window. Tune queue entry dwell and speed, exit debounce, stopped service dwell, the return grace period, and short-gap identity recovery in the YAML. Set `device: cuda` if the Python environment supports a compatible GPU.

## Replay and evaluate

Use `--save-tracks` with the standard pipeline to write `tracks_cache.json`. A later standard run with `--load-tracks` reuses those detections. Use the same source clip and output directory for both runs. Add `--no-video-output` for standard replay without rendering.

The strict preset reads `output/queue_video/tracks_cache.json` and uses `output/queue_video/events.csv` to seed visit identities when that file is present. Generate those inputs with the first command if you do not already have the matching run. The strict command writes `annotated_fixed.mp4`, `events_fixed.csv`, per-frame counter diagnostics, and debug images to its own output directory.

```bash
python -m queue_abandonment.main --config config/queue_video.yaml --save-tracks
python -m queue_abandonment.main --config config/queue_video_fixed.json --load-tracks --strict-service --output-dir output/queue_video_fixed
python -m queue_abandonment.evaluate --config config/queue_video_fixed.json --events output/queue_video_fixed/events_fixed.csv --ground-truth data/ground_truth.csv
```

The saved classroom run yielded seven served visits and two abandonments. The strict preset uses clip-specific track links and service geometry, so a new detector run may produce different IDs. Service-time accuracy requires manual timestamp labels. [Replay results and limitations](docs/RESULTS.md)

For the standard pipeline, review `annotated.mp4`, `events.csv`, `events.json`, `transitions.csv`, `summary_report.png`, and `diagnostics/` in the run output directory. Set `ground_truth_path` to a separate CSV for each new clip. The standard pipeline creates a label template there when the file is missing. `data/ground_truth.csv` contains the manual visit labels for `queue_video.MOV`.

## Project layout

- `config/` holds the synthetic defaults, the two classroom presets, an alternate calibration for `queue_video.MOV`, and the strict replay preset.
- `src/queue_abandonment/` contains tracking, visit state, rendering, replay, and evaluation code.
- `tests/` contains regression and scenario tests. Run `python -m pytest -q` from the repository root.
- `tools/generate_demo.py` generates the synthetic clip using the configured duration and frame rate.
- `docs/` contains the assignment, architecture, service logic, and extension notes. [Specification](docs/SPEC.md), [architecture](docs/ARCHITECTURE.md), [strict service](docs/EXPLANATION.md), [extensions](docs/EXTENDING.md), [audit](docs/SPEC_AUDIT.md)
