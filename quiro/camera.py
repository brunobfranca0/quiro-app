"""Módulo camera: captura e espelhamento do quadro (OpenCV).

Na webcam, a leitura roda numa thread que guarda apenas o quadro mais recente,
para que o laço principal nunca processe quadros atrasados no buffer do driver.
Cada quadro sai com dois tempos:
  - t_capture: perf_counter() logo após a captura (base da latência gesto → ação);
  - t_media:   tempo usado pelos gestos (igual a t_capture na webcam; índice/fps num arquivo).
"""
import json
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import ROOT, CameraConfig

CHOICE_FILE = ROOT / "camera.json"   # última câmera escolhida (tecla W)

try:   # sem avisos do OpenCV ao procurar câmeras que não existem
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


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
            self.index = cfg.index or 0
            opened = open_webcam(self.index, cfg)
            if opened is None:
                raise RuntimeError(
                    f"Não foi possível abrir a webcam {self.index}. "
                    "Verifique se ela está conectada e não está em uso por outro programa."
                )
            self.cap, self.backend, self.dark_at_start = opened
            self.name = f"Câmera {self.index + 1}"
            self._dark_since: float | None = time.perf_counter() if self.dark_at_start else None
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
    def _loop(self) -> None:
        idx = 0
        last_ok = time.perf_counter()
        while self._running:
            ok, img = self.cap.read()
            t = time.perf_counter()
            if not ok or img is None or not img.size:
                if t - last_ok > 3.0 and self._reopen():
                    last_ok = time.perf_counter()
                time.sleep(0.01)
                continue
            last_ok = t
            if idx % 10 == 0:    # quadro preto por muito tempo = câmera errada ou travada
                if is_dark(img):
                    if self._dark_since is None:
                        self._dark_since = t
                else:
                    self._dark_since = None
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

    def _reopen(self) -> bool:
        """A câmera parou de entregar quadros (driver travou, outro programa a pegou):
        fecha e abre de novo. Chamado só pela thread de leitura."""
        self.cap.release()
        opened = open_webcam(self.index, self.cfg) if self._running else None
        if opened is None:
            self.cap = cv2.VideoCapture()   # vazio: read() falha e tenta de novo depois
            return True
        self.cap, self.backend, dark = opened
        if not self._running:     # release() foi chamado enquanto reabria
            self.cap.release()
            return False
        self._dark_since = time.perf_counter() if dark else None
        return True

    @property
    def fps(self) -> float:
        """Quadros por segundo que a câmera está entregando de fato."""
        if self._from_file:
            return self.file_fps
        with self._cond:
            t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0

    @property
    def dark_for(self) -> float:
        """Há quantos segundos a webcam só entrega quadros pretos (0 se está com imagem)."""
        if self._from_file or self._dark_since is None:
            return 0.0
        return time.perf_counter() - self._dark_since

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


# --- abrir e listar webcams -----------------------------------------------------
def is_dark(img: np.ndarray) -> bool:
    """Quadro praticamente preto (tampa da lente, driver entregando lixo, formato errado)."""
    small = img[::8, ::8]
    return float(small.mean()) < 4.0 and int(small.max()) < 24


def _backends() -> list[tuple[str, int]]:
    if os.name == "nt":
        return [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF)]
    if sys.platform == "darwin":
        return [("AVFoundation", cv2.CAP_AVFOUNDATION)]
    return [("V4L2", cv2.CAP_ANY)]


def _try_open(index: int, backend: int, cfg: CameraConfig, mjpg: bool):
    """Abre a câmera e espera o primeiro quadro com imagem.

    Retorna (cap, escura) ou None. Muitas webcams entregam alguns quadros pretos
    enquanto ajustam a exposição; e algumas webcams externas entregam *só* quadros
    pretos quando recebem o pedido de MJPG, por isso quem chama tenta sem ele também.
    """
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    got_frame = False
    t_end = time.perf_counter() + 1.5
    while time.perf_counter() < t_end:
        ok, img = cap.read()
        if ok and img is not None and img.size:
            got_frame = True
            if not is_dark(img):
                return cap, False
        else:
            time.sleep(0.02)
    if got_frame:
        return cap, True
    cap.release()
    return None


def open_webcam(index: int, cfg: CameraConfig):
    """Tenta backend × formato até achar um que entregue imagem.

    Ordem: MJPG (30–60 FPS em webcams USB; o modo YUY2 padrão cai para 15 FPS ou
    menos com pouca luz e borra o swipe), depois o formato padrão do driver, depois
    o outro backend do sistema. Se nenhum mostrar imagem, reabre o primeiro que
    abriu (pode ser só a lente tampada). Retorna (cap, nome_do_backend, escura) ou None.

    Cada tentativa escura é fechada antes da próxima: abrir o mesmo dispositivo uma
    segunda vez "rouba" o stream do primeiro handle, que passa a entregar nada
    (tela preta a ~0 FPS). Por isso a reserva é reaberta no fim em vez de guardada.
    """
    fallback = None
    for name, backend in _backends():
        for mjpg in (True, False):
            r = _try_open(index, backend, cfg, mjpg)
            if r is None:
                continue
            cap, is_black = r
            if not is_black:
                return cap, name, False
            cap.release()
            if fallback is None:
                fallback = (name, backend, mjpg)
    if fallback is None:
        return None
    name, backend, mjpg = fallback
    r = _try_open(index, backend, cfg, mjpg)
    if r is None:
        return None
    cap, is_black = r
    return cap, name, is_black


def camera_names() -> list[str]:
    """Nomes das webcams na mesma ordem dos índices do OpenCV (Windows/DirectShow).

    Usa o pygrabber, se estiver instalado; sem ele (ou fora do Windows) retorna [] e
    o seletor mostra "Câmera 1", "Câmera 2"...
    """
    if os.name != "nt":
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return [str(n) for n in FilterGraph().get_input_devices()]
    except Exception:
        return []


def probe_cameras(max_index: int = 6, skip: set[int] = frozenset()) -> list[int]:
    """Índices que abrem (rápido: não espera imagem). Usado quando não há nomes."""
    found = []
    backend = _backends()[0][1]
    for i in range(max_index):
        if i in skip:
            found.append(i)
            continue
        cap = cv2.VideoCapture(i, backend)
        ok = cap.isOpened()
        cap.release()
        if ok:
            found.append(i)
    return found


def load_choice() -> dict | None:
    try:
        d = json.loads(CHOICE_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def save_choice(index: int, name: str) -> None:
    try:
        CHOICE_FILE.write_text(json.dumps({"index": index, "name": name}, ensure_ascii=False),
                               encoding="utf-8")
    except OSError:
        pass
