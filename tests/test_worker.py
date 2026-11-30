"""Tracking em segundo plano: entrega resultados novos, mede FPS e para sem travar."""
import time

import cv2
import numpy as np

from quiro.camera import Camera
from quiro.config import CameraConfig, TrackerConfig
from quiro.hand_tracker import HandTracker
from quiro.worker import TrackingWorker


def make_video(path, n=60):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for i in range(n):
        img = np.full((480, 640, 3), 40, np.uint8)
        cv2.circle(img, (100 + i * 7, 240), 40, (200, 200, 200), -1)
        out.write(img)
    out.release()


def test_worker_tracks_frames_in_background(tmp_path):
    video = tmp_path / "cam.mp4"
    make_video(video)
    camera = Camera(CameraConfig(file=str(video)))
    tracker = HandTracker(TrackerConfig())
    worker = TrackingWorker(camera, tracker)
    seen, seq = [], 0
    deadline = time.perf_counter() + 20
    while len(seen) < 20 and time.perf_counter() < deadline:
        result = worker.poll(seq)
        if result is None:
            time.sleep(0.005)
            continue
        seq, frame, obs = result
        seen.append(frame.index)
        assert obs is None                 # vídeo sem mão
    assert len(seen) >= 20
    assert seen == sorted(seen)            # sempre o quadro mais novo, em ordem
    assert worker.poll(seq) is None or worker.count > seq
    assert worker.fps > 0 and worker.mean_fps > 0
    worker.stop()
    assert not worker._thread.is_alive()
    tracker.close()
    camera.release()
