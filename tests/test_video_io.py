"""Regression tests for configuration, detection, and replay inputs."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from queue_abandonment import roi_selector
from queue_abandonment import main as pipeline
from queue_abandonment.config_loader import load_config
from queue_abandonment.detector_tracker import DetectorTracker
from queue_abandonment.tracks_cache import load_tracks_cache


def test_detector_does_not_use_detection_index_as_track_id():
    tracker = DetectorTracker.__new__(DetectorTracker)
    boxes = SimpleNamespace(id=None)
    tracker.model = SimpleNamespace(track=Mock(return_value=[SimpleNamespace(boxes=boxes)]))
    tracker.tracker = "bytetrack.yaml"
    tracker.confidence = 0.5
    tracker.image_size = 256
    tracker.device = "cpu"

    assert tracker.track(np.zeros((1, 1, 3), dtype=np.uint8)) == []


def test_staff_roi_is_optional_for_the_standard_pipeline(tmp_path):
    path = tmp_path / "camera.yaml"
    data = yaml.safe_load(Path("config/config.yaml").read_text())
    del data["queue_rois"][0]["staff_zone"]
    path.write_text(yaml.safe_dump(data))

    assert "staff_roi" not in load_config(path, (640, 480))

    data["queue_rois"][0]["staff_zone"] = [[10, 10], [20, 10], [float("nan"), 20]]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=r"staff_zone.*finite"):
        load_config(path)


def test_track_cache_accepts_legacy_boxes_and_reports_invalid_records(tmp_path):
    path = tmp_path / "tracks_cache.json"
    with pytest.raises(ValueError, match="--save-tracks"):
        load_tracks_cache(path)

    track = {"track_id": 1, "box": [10, 10, 20, 20]}
    frames = [{"frame_index": 0, "tracks": [track]}]
    path.write_text(json.dumps({"frames": frames}))
    assert load_tracks_cache(path) == frames

    track["foot"] = [10, None]
    path.write_text(json.dumps({"frames": frames}))
    with pytest.raises(ValueError, match="Invalid track 0 at frame 0"):
        load_tracks_cache(path)


def test_replay_without_rendering_uses_frames_for_appearance(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    video.touch()
    (tmp_path / "tracks_cache.json").write_text(json.dumps({"frames": [
        {"frame_index": 0, "tracks": [{"track_id": 3, "box": [50, 100, 70, 150]}]},
    ]}))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    capture = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, frame), release=lambda: None)
    metadata = {pipeline.cv2.CAP_PROP_FPS: 10, pipeline.cv2.CAP_PROP_FRAME_WIDTH: 640,
                pipeline.cv2.CAP_PROP_FRAME_HEIGHT: 480, pipeline.cv2.CAP_PROP_FRAME_COUNT: 1}
    capture.get = metadata.get
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda _: capture)
    signature = Mock(return_value=None)
    monkeypatch.setattr(pipeline, "torso_signature", signature)

    pipeline.run("config/config.yaml", str(video), load_tracks=True,
                 config_overrides={"output_dir": str(tmp_path)}, render_video=False, write_artifacts=False)

    assert signature.call_args.args[0] is frame


def test_roi_selector_preserves_other_pairs_and_json_format(tmp_path, monkeypatch):
    polygon = [[1, 1], [4, 1], [4, 4]]
    second = {"name": "second", "queue": polygon, "service": polygon}
    config = {"queue_rois": [{"name": "first", "queue": polygon, "service": polygon}, second]}
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(config))

    cv2 = roi_selector.cv2
    frame = np.zeros((30, 30, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: SimpleNamespace(read=lambda: (True, frame), release=lambda: None))
    for operation in ("namedWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, operation, lambda *_: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: 13)

    def click_vertices(_window, callback):
        for x, y in ((10, 10), (20, 10), (20, 20)):
            callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

    monkeypatch.setattr(cv2, "setMouseCallback", click_vertices)
    preview = tmp_path / "preview.png"
    save_preview = roi_selector.save_roi_preview
    monkeypatch.setattr(roi_selector, "save_roi_preview", lambda video, config: save_preview(video, config, str(preview)))

    assert roi_selector.select_rois("input.mp4", str(path)) == preview
    saved = json.loads(path.read_text())
    assert saved["queue_rois"][0]["service_anchor"] == [20, 20]
    assert saved["queue_rois"][0]["staff_zone"] == [[10, 10], [20, 10], [20, 20]]
    assert saved["queue_rois"][1] == second
    assert preview.is_file()
