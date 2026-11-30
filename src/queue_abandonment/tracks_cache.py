"""Read the frame-indexed detections shared by both replay workflows."""

import json
from math import isfinite
from pathlib import Path
from typing import Any


def load_tracks_cache(path: str | Path) -> list[dict[str, Any]]:
    """Validate cached frames and report the location of invalid records."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Track cache not found: {source}. Run the matching video configuration with --save-tracks first.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in track cache {source}: {exc}") from exc

    frames = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Track cache {source} must contain a non-empty frames list.")
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or frame.get("frame_index") != index or not isinstance(frame.get("tracks"), list):
            raise ValueError(f"Invalid track cache frame at index {index} in {source}.")
        for position, track in enumerate(frame["tracks"]):
            if not _valid_track(track):
                raise ValueError(f"Invalid track {position} at frame {index} in {source}.")
    return frames


def _valid_track(track: Any) -> bool:
    if not isinstance(track, dict) or type(track.get("track_id")) is not int:
        return False
    box = track.get("box")
    if not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box):
        return False
    foot = track.get("foot")
    return "foot" not in track or (
        isinstance(foot, list) and len(foot) == 2
        and all(type(value) in (int, float) and isfinite(value) for value in foot)
    )
