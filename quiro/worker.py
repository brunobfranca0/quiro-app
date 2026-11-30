"""Tracking em segundo plano.

Antes, o laço principal fazia tudo em sequência: ler a câmera, rodar o MediaPipe,
desenhar a tela. Em tela cheia o desenho custa ~20 ms e o MediaPipe ~12–15 ms, então
tela e tracking ficavam presos juntos em ~30 FPS.

Aqui o MediaPipe roda numa thread própria, no ritmo da câmera, sempre sobre o quadro
mais recente. A tela pega o último resultado pronto e é desenhada a até 60 FPS, sem
esperar o modelo. Os gestos continuam sendo calculados uma vez por quadro rastreado,
com o horário de captura de cada quadro.
"""
import threading
import time
from collections import deque

from .camera import Camera, Frame
from .hand_tracker import HandObservation, HandTracker


class TrackingWorker:
    def __init__(self, camera: Camera, tracker: HandTracker):
        self.camera = camera
        self.tracker = tracker
        self.count = 0
        self.error: BaseException | None = None
        self._lock = threading.Lock()
        self._latest: tuple[Frame, HandObservation | None] | None = None
        self._seq = 0
        self._times: deque[float] = deque()
        self._started = time.perf_counter()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="tracking", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            frame = self.camera.read(timeout=1.0)
            if frame is None:
                continue
            try:
                obs = self.tracker.process(frame.image, frame.t_media)
            except BaseException as e:   # repassado para o laço principal
                self.error = e
                return
            now = time.perf_counter()
            with self._lock:
                self._latest = (frame, obs)
                self._seq += 1
                self.count += 1
                self._times.append(now)
                while self._times and self._times[0] < now - 1.0:
                    self._times.popleft()

    def poll(self, last_seq: int) -> tuple[int, Frame, HandObservation | None] | None:
        """Último resultado, se for mais novo que `last_seq`; senão None."""
        if self.error is not None:
            raise RuntimeError("O tracking parou com erro") from self.error
        with self._lock:
            if self._latest is None or self._seq == last_seq:
                return None
            return self._seq, self._latest[0], self._latest[1]

    @property
    def fps(self) -> float:
        """Quadros rastreados no último segundo."""
        with self._lock:
            t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0

    @property
    def mean_fps(self) -> float:
        elapsed = time.perf_counter() - self._started
        return self.count / elapsed if elapsed > 0 else 0.0

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
