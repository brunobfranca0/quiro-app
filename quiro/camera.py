"""Módulo camera: captura e espelhamento do quadro (OpenCV).

Na webcam, a leitura roda numa thread que guarda apenas o quadro mais recente,
para que o laço principal nunca processe quadros atrasados no buffer do driver.
Cada quadro sai com dois tempos:
  - t_capture: perf_counter() logo após a captura (base da latência gesto → ação);
  - t_media:   tempo usado pelos gestos (igual a t_capture na webcam; índice/fps num arquivo).
"""
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import CameraConfig


@dataclass
class Frame:
    image: np.ndarray   # BGR, já espelhado se configurado
    t_capture: float
    t_media: float
    index: int


class Camera:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._from_file = cfg.file is not None
        if self._from_file:
            self.cap = cv2.VideoCapture(cfg.file)
            if not self.cap.isOpened():
                raise RuntimeError(f"Não foi possível abrir o vídeo de entrada: {cfg.file}")
            self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.mode = f"arquivo · {self.file_fps:.0f} fps"
            self._index = 0
        else:
            # MJPG costuma liberar 30–60 FPS em webcams USB (o modo YUY2 padrão cai para
            # 15 FPS ou menos com pouca luz, o que borra movimentos rápidos como o swipe).
            self.cap = self._open(cfg, mjpg=True)
            if self.cap is None:
                self.cap = self._open(cfg, mjpg=False)
            if self.cap is None:
                raise RuntimeError(
                    f"Não foi possível abrir a webcam {cfg.index}. "
                    "Verifique se ela está conectada e não está em uso por outro programa."
                )
            self.mode = (f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
                         f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} · "
                         f"{self.cap.get(cv2.CAP_PROP_FPS):.0f} fps")
            self._cond = threading.Condition()
            self._latest: Frame | None = None
            self._seq = 0
            self._read_seq = 0
            self._running = True
            self._times: deque[float] = deque()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    # --- webcam -----------------------------------------------------------------
    @staticmethod
    def _open(cfg: CameraConfig, mjpg: bool):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(cfg.index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cfg.index)
        if not cap.isOpened():
            return None
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(10):        # algumas câmeras demoram alguns quadros para entregar imagem
            ok, img = cap.read()
            if ok and img is not None and img.size:
                return cap
        cap.release()
        return None

    def _loop(self) -> None:
        idx = 0
        while self._running:
            ok, img = self.cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.01)
                continue
            if self.cfg.mirror:
                img = cv2.flip(img, 1)
            with self._cond:
                self._latest = Frame(img, t, t, idx)
                self._seq += 1
                self._times.append(t)
                while self._times and self._times[0] < t - 1.0:
                    self._times.popleft()
                self._cond.notify_all()
            idx += 1

    @property
    def fps(self) -> float:
        """Quadros por segundo que a câmera está entregando de fato."""
        if self._from_file:
            return self.file_fps
        with self._cond:
            t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0

    def read(self, timeout: float = 2.0) -> Frame | None:
        """Retorna o próximo quadro, ou None no fim do arquivo / falha da câmera."""
        if self._from_file:
            ok, img = self.cap.read()
            if not ok:
                return None
            t = time.perf_counter()
            if self.cfg.mirror:
                img = cv2.flip(img, 1)
            if img.shape[1] != self.cfg.width:
                img = cv2.resize(img, (self.cfg.width, int(img.shape[0] * self.cfg.width / img.shape[1])))
            f = Frame(img, t, self._index / self.file_fps, self._index)
            self._index += 1
            return f
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq, timeout=timeout):
                return None
            self._read_seq = self._seq
            return self._latest

    def release(self) -> None:
        if not self._from_file:
            self._running = False
            self._thread.join(timeout=1.0)
        self.cap.release()
