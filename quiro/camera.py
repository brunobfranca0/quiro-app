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
            self.open_log: list[str] = []
            opened = open_webcam(self.index, cfg, self.open_log)
            write_camera_log(self.open_log)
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
        log: list[str] = []
        opened = open_webcam(self.index, self.cfg, log) if self._running else None
        write_camera_log(log)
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


MIN_FPS = 10.0   # abaixo disso o driver está "segurando" quadros (preto a 0–1 FPS)


def _try_open(index: int, backend: int, cfg: CameraConfig, mjpg: bool, set_fps: bool,
              first_timeout: float):
    """Abre a câmera num formato e mede o que ela entrega de fato.

    Retorna (cap, escura, fps) ou None se não abriu / não deu nenhum quadro.
    Espera o primeiro quadro (Media Foundation pode levar segundos), depois conta
    quadros por ~1 s. Quadros pretos no começo são normais (exposição ajustando),
    então "escura" só vale se nenhum quadro da janela de medida tiver imagem.
    Atenção: no DirectShow, um formato que a câmera não aceita costuma "funcionar"
    devolvendo um quadro zerado a cada ~1 s; por isso o FPS também é medido.
    """
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    if set_fps:
        cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    t0 = time.perf_counter()
    while True:                                   # primeiro quadro
        ok, img = cap.read()
        if ok and img is not None and img.size:
            break
        if time.perf_counter() - t0 > first_timeout:
            cap.release()
            return None
        time.sleep(0.02)

    lit = not is_dark(img)
    t_start = time.perf_counter()
    t_end = t_start + (0.6 if lit else 2.0)      # escura: dá tempo para a exposição
    n, t_last = 0, t_start
    while True:
        ok, img = cap.read()
        now = time.perf_counter()
        if ok and img is not None and img.size:
            n += 1
            t_last = now
            if not lit and not is_dark(img):
                lit = True
                t_end = min(t_end, now + 0.6)
        if now >= t_end:
            break
        if not ok:
            time.sleep(0.01)
    fps = n / max(t_last - t_start, 1e-3) if n >= 2 else n / max(now - t_start, 1e-3)
    return cap, not lit, fps


def _attempts():
    """(backend, nome, mjpg, pedir_fps, espera_1º_quadro) na ordem de preferência.

    MJPG primeiro: 30–60 FPS em webcams USB (o YUY2 padrão cai para 15 FPS ou menos
    com pouca luz e borra o swipe). Depois o formato padrão do driver, e por fim sem
    pedir FPS: alguns drivers DirectShow param de entregar quadros quando recebem 60.
    """
    out = []
    for name, backend in _backends():
        slow = backend == getattr(cv2, "CAP_MSMF", -1)
        wait = 5.0 if slow else 2.5
        for mjpg, set_fps in ((True, True), (False, True), (False, False)):
            out.append((backend, name, mjpg, set_fps, wait))
    return out


def open_webcam(index: int, cfg: CameraConfig, log: list[str] | None = None):
    """Tenta backend × formato até achar um que entregue imagem a um FPS decente.

    Retorna (cap, nome_do_backend, escura) ou None. Se nenhum for bom, reabre o
    melhor que encontrou (com imagem antes de escuro; depois o de maior FPS).

    Cada tentativa é fechada antes da próxima: abrir o mesmo dispositivo uma
    segunda vez "rouba" o stream do primeiro handle, que passa a entregar nada
    (tela preta a ~0 FPS). Por isso a melhor é reaberta no fim em vez de guardada.
    """
    log = log if log is not None else []
    best, best_key = None, None
    stuck: set[int] = set()
    stuck_count: dict[int, int] = {}
    for backend, name, mjpg, set_fps, wait in _attempts():
        if backend in stuck:
            continue
        label = f"{name} {'MJPG' if mjpg else 'padrão'}{'' if set_fps else ' sem FPS'}"
        r = _try_open(index, backend, cfg, mjpg, set_fps, wait)
        if r is None:
            log.append(f"câmera {index} · {label}: não abriu / sem quadros")
            continue
        cap, dark, fps = r
        log.append(f"câmera {index} · {label}: {'PRETA' if dark else 'imagem'} · {fps:.1f} fps")
        if not dark and fps >= MIN_FPS:
            return cap, name, False
        cap.release()
        if dark and fps < 2.0:
            # Driver devolvendo o mesmo buffer zerado. Pode ser só o MJPG, então o
            # formato padrão ainda é tentado; travou de novo, pula o resto dele
            # (cada tentativa custa segundos).
            stuck_count[backend] = stuck_count.get(backend, 0) + 1
            if stuck_count[backend] >= 2:
                stuck.add(backend)
        key = (not dark, fps)
        if best_key is None or key > best_key:
            best, best_key = (backend, name, mjpg, set_fps, wait), key
    if best is None:
        return None
    backend, name, mjpg, set_fps, wait = best
    r = _try_open(index, backend, cfg, mjpg, set_fps, wait)
    if r is None:
        return None
    cap, dark, fps = r
    if dark:
        block = windows_camera_block()
        if block:
            log.append(f"Windows: {block}")
    log.append(f"câmera {index} · usando a melhor: {name} · {'PRETA' if dark else 'imagem'} · {fps:.1f} fps")
    return cap, name, dark


def windows_camera_block() -> str | None:
    """Se o Windows estiver bloqueando a câmera para programas como o Quiro, diz onde.

    Com o acesso negado, o Media Foundation nem abre a câmera e o DirectShow abre
    (ela aparece "em uso") mas só entrega quadros pretos a ~1 FPS. Comum em PCs de
    laboratório. Lê as chaves de privacidade do Windows 10/11; None se está liberada
    ou se não deu para saber.
    """
    if os.name != "nt":
        return None
    try:
        import winreg
    except ImportError:
        return None

    def value(root, path, name):
        try:
            with winreg.OpenKey(root, path) as k:
                return winreg.QueryValueEx(k, name)[0]
        except OSError:
            return None

    store = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
    hklm, hkcu = winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER
    if value(hklm, r"SOFTWARE\Policies\Microsoft\Windows\AppPrivacy", "LetAppsAccessCamera") == 2:
        return "bloqueada pela política da organização (fale com o TI)"
    if value(hklm, store, "Value") == "Deny":
        return "desligada neste PC · Configurações > Privacidade > Câmera"
    if value(hkcu, store, "Value") == "Deny":
        return "desligada · Configurações > Privacidade > Câmera"
    if value(hkcu, store + r"\NonPackaged", "Value") == "Deny" or \
            value(hklm, store + r"\NonPackaged", "Value") == "Deny":
        return ("Windows bloqueia apps da área de trabalho · "
                "Configurações > Privacidade > Câmera")
    return None


CAMERA_LOG = ROOT / "logs" / "camera.txt"


def write_camera_log(lines: list[str]) -> None:
    """Mostra no terminal e anexa em logs/camera.txt as tentativas de abrir a câmera
    (o que cada backend/formato entregou), para diagnosticar câmera preta em outro PC."""
    if not lines:
        return
    for line in lines:
        print(f"[camera] {line}")
    try:
        CAMERA_LOG.parent.mkdir(parents=True, exist_ok=True)
        with CAMERA_LOG.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.writelines(f"  {line}\n" for line in lines)
    except OSError:
        pass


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
