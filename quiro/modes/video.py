"""Modo Vídeo: pinça + Δx → instante do vídeo (scrub temporal).

    t = clamp(t0 + k · (x − x0) · D, 0, D)

Busca rápida: os quadros são decodificados numa thread e guardados em memória
como JPEG (compacto, ~3 ms para decodificar). Enquanto carrega, a linha do tempo
mostra a parte já disponível, como o buffer de um player de vídeo.
"""
import math
import random
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np

from ..gestures import GestureEvent
from ..theme import TUNGSTEN

FRAME_W, FRAME_H = 1280, 720   # resolução máxima guardada em memória


def fit_contain(img: np.ndarray, w: int, h: int, bg=(0, 0, 0)) -> np.ndarray:
    """Redimensiona mantendo o aspecto, com barras (letterbox)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * s)), max(1, round(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    if nw == w and nh == h:
        return resized
    out = np.empty((h, w, 3), np.uint8)
    out[:] = bg
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def _shrink(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(FRAME_W / w, FRAME_H / h, 1.0)
    return img if s >= 1.0 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


class FileVideoSource:
    def __init__(self, path: str, title: str | None = None, credit: str = "", preload_max_frames: int = 9000):
        self.path = path
        self.title = title or path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
        self.credit = credit
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir o vídeo: {path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._hint = max(n, 1)
        self._frames: list[bytes] = []
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._stop = False
        self.done = False
        self.preloaded = 0 < n <= preload_max_frames
        if self.preloaded:
            self._thread = threading.Thread(target=self._load, args=(cap,), daemon=True)
            self._thread.start()
        else:
            self.cap = cap
            self.done = True
            print(f"[video] {self.title}: {n} quadros; usando seek (reencode com 'ffmpeg -g 1' se ficar lento)")

    def _load(self, cap) -> None:
        while not self._stop:
            ok, img = cap.read()
            if not ok:
                break
            buf = cv2.imencode(".jpg", _shrink(img), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            self._frames.append(buf)
        cap.release()
        self.done = True

    def close(self) -> None:
        self._stop = True

    @property
    def frame_count(self) -> int:
        if self.preloaded and self.done:
            return max(len(self._frames), 1)
        return self._hint

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps

    @property
    def buffered(self) -> float:
        """Fração do vídeo já disponível para busca (0–1)."""
        if not self.preloaded or self.done:
            return 1.0
        return min(len(self._frames) / self._hint, 1.0)

    def get_frame(self, idx: int) -> np.ndarray:
        idx = int(np.clip(idx, 0, self.frame_count - 1))
        if self.preloaded:
            n = len(self._frames)
            if n == 0:
                return np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
            return cv2.imdecode(np.frombuffer(self._frames[min(idx, n - 1)], np.uint8), cv2.IMREAD_COLOR)
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = self.cap.read()
        img = _shrink(img) if ok else np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        self._cache[idx] = img
        if len(self._cache) > 120:
            self._cache.popitem(last=False)
        return img


def _sky(hour: float) -> tuple[np.ndarray, np.ndarray]:
    """Cores (topo, base) do céu para uma hora do dia, em BGR."""
    keys = [  # hora, topo (RGB), base (RGB)
        (0, (8, 12, 28), (18, 24, 48)),
        (5, (20, 26, 60), (70, 60, 90)),
        (6.5, (60, 90, 150), (240, 160, 110)),
        (9, (70, 140, 210), (170, 205, 235)),
        (15, (60, 130, 205), (160, 200, 235)),
        (18, (60, 70, 130), (245, 140, 80)),
        (19.5, (25, 30, 70), (90, 60, 90)),
        (24, (8, 12, 28), (18, 24, 48)),
    ]
    for (h0, t0, b0), (h1, t1, b1) in zip(keys, keys[1:]):
        if h0 <= hour <= h1:
            u = (hour - h0) / (h1 - h0)
            top = np.array(t0) * (1 - u) + np.array(t1) * u
            bot = np.array(b0) * (1 - u) + np.array(b1) * u
            return top[::-1], bot[::-1]
    return np.array(keys[0][1][::-1]), np.array(keys[0][2][::-1])


class ClockVideoSource:
    """Relógio procedural: um dia inteiro (24 h) em 1 minuto de vídeo.

    É o "controlar o tempo" mais literal possível: com a pinça, os ponteiros giram
    e o céu atrás passa da madrugada ao meio-dia e à noite.
    """

    title = "Relógio · 24 horas em 1 minuto"
    credit = "Gerado pelo programa"
    buffered = 1.0
    done = True

    def __init__(self, duration: float = 60.0, fps: float = 30.0, start_hour: float = 0.0):
        self.fps = fps
        self.frame_count = int(duration * fps)
        self.start_hour = start_hour
        self._grad = np.linspace(0, 1, FRAME_H, dtype=np.float32)[:, None, None]

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps

    def close(self) -> None:
        pass

    def clock_hour(self, idx: int) -> float:
        return (self.start_hour + 24.0 * idx / self.frame_count) % 24.0

    def get_frame(self, idx: int) -> np.ndarray:
        idx = int(np.clip(idx, 0, self.frame_count - 1))
        hour = self.clock_hour(idx)
        top, bot = _sky(hour)
        col = (top[None, :] * (1 - self._grad[:, :, 0]) + bot[None, :] * self._grad[:, :, 0]).astype(np.uint8)
        img = np.ascontiguousarray(np.broadcast_to(col[:, None, :], (FRAME_H, FRAME_W, 3)))

        # Sol / lua num arco de horizonte a horizonte.
        is_day = 6 <= hour < 18
        u = ((hour - 6) % 12) / 12.0
        cx = int(FRAME_W * (0.1 + 0.8 * u))
        cy = int(FRAME_H * (0.86 - 0.62 * math.sin(math.pi * u)))
        if is_day:
            cv2.circle(img, (cx, cy), 46, (120, 220, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (cx, cy), 32, (225, 230, 236), -1, cv2.LINE_AA)
            sky_here = img[min(max(cy - 8, 0), FRAME_H - 1), min(max(cx + 14, 0), FRAME_W - 1)]
            cv2.circle(img, (cx + 14, cy - 8), 30, tuple(int(v) for v in sky_here), -1, cv2.LINE_AA)

        # Mostrador.
        c, r = (FRAME_W // 2, FRAME_H // 2), 230
        cv2.circle(img, c, r + 4, (40, 36, 32), -1, cv2.LINE_AA)
        cv2.circle(img, c, r, (244, 242, 238), -1, cv2.LINE_AA)
        for i in range(60):
            a = 2 * math.pi * i / 60
            long = i % 5 == 0
            r0 = r - (36 if long else 16)
            p0 = (int(c[0] + r0 * math.sin(a)), int(c[1] - r0 * math.cos(a)))
            p1 = (int(c[0] + (r - 14) * math.sin(a)), int(c[1] - (r - 14) * math.cos(a)))
            cv2.line(img, p0, p1, (34, 30, 28), 10 if long else 3, cv2.LINE_AA)
        minutes = (hour % 1.0) * 60.0
        ah = 2 * math.pi * ((hour % 12) / 12.0)
        am = 2 * math.pi * (minutes / 60.0)

        def hand(angle, length, width, tail=34):
            p0 = (int(c[0] - tail * math.sin(angle)), int(c[1] + tail * math.cos(angle)))
            p1 = (int(c[0] + length * math.sin(angle)), int(c[1] - length * math.cos(angle)))
            cv2.line(img, p0, p1, (34, 30, 28), width, cv2.LINE_AA)

        hand(ah, 132, 18)
        hand(am, 198, 11)
        cv2.circle(img, c, 12, TUNGSTEN, -1, cv2.LINE_AA)
        return img


# Nome antigo, mantido para compatibilidade.
DemoVideoSource = ClockVideoSource


class VideoMode:
    name = "Vídeo"
    key = "video"

    def __init__(self, source, gain: float = 1.5, mode: str = "edge",
                 safe: tuple[float, float] = (0.12, 0.88), min_room: float = 0.15):
        self.source = source
        self.gain = gain
        self.mode = mode
        self.safe = safe
        self.min_room = min_room
        self.t = 0.0
        self.playing = False
        self.grabbed = False
        self.x0: float | None = None
        self.t0 = 0.0
        self.x: float | None = None
        # Tarefa de avaliação "leve o vídeo até o instante X" (tecla T).
        self.task_target: float | None = None
        self.task_start: float | None = None
        self.task_result: tuple[float, float] | None = None  # (erro s, duração s)
        self._render_key = None
        self._render_img = None

    @property
    def duration(self) -> float:
        return self.source.duration

    @property
    def frame_index(self) -> int:
        return min(int(self.t * self.source.fps), self.source.frame_count - 1)

    def rooms(self) -> tuple[float, float]:
        """Espaço (fração da largura) da âncora x0 até as bordas seguras: (esquerda, direita)."""
        lo, hi = self.safe
        return max(self.x0 - lo, self.min_room), max(hi - self.x0, self.min_room)

    def scrub_time(self, x: float) -> float:
        D = self.duration
        if self.mode == "linear":
            # Fórmula da proposta: t = clamp(t0 + k·(x − x0)·D, 0, D)
            t = float(np.clip(self.t0 + self.gain * (x - self.x0) * D, 0.0, D))
        else:
            # Até a borda: levar a mão da âncora até a borda segura percorre todo o
            # tempo restante naquele sentido. Assim o início e o fim do vídeo sempre
            # cabem dentro da câmera, de onde quer que a pinça comece.
            left, right = self.rooms()
            if x >= self.x0:
                t = self.t0 + min((x - self.x0) / right, 1.0) * (D - self.t0)
            else:
                t = self.t0 - min((self.x0 - x) / left, 1.0) * self.t0
        return min(t, self.source.buffered * D)   # não passa do que já carregou

    def handle(self, ev: GestureEvent, now: float | None = None) -> list[dict]:
        """Retorna comandos emitidos (para o log de latência)."""
        now = time.perf_counter() if now is None else now
        if ev.kind == "pinch_start":
            self.grabbed = True
            self.playing = False
            self.x0, self.t0, self.x = ev.x, self.t, ev.x
            return [{"command": "grab", "t_video": self.t}]
        if ev.kind == "pinch_move" and self.grabbed:
            self.x = ev.x
            new_t = self.scrub_time(ev.x)
            changed = abs(new_t - self.t) >= 0.5 / self.source.fps
            self.t = new_t
            return [{"command": "seek", "t_video": self.t}] if changed else []
        if ev.kind == "pinch_end" and self.grabbed:
            self.grabbed = False
            cmds = [{"command": "release", "t_video": self.t}]
            if self.task_target is not None:
                err = abs(self.t - self.task_target)
                dur = now - self.task_start
                self.task_result = (err, dur)
                cmds.append({"command": "scrub_task", "target": self.task_target,
                             "t_video": self.t, "error_s": err, "duration_s": dur})
                self.task_target = None
            return cmds
        return []

    def start_task(self) -> float:
        D = self.duration
        while True:
            target = random.uniform(0.1 * D, 0.9 * D)
            if abs(target - self.t) > 0.2 * D:
                break
        self.task_target = target
        self.task_start = time.perf_counter()
        self.task_result = None
        return target

    def toggle_play(self) -> None:
        if self.t >= self.duration - 1e-3:
            self.t = 0.0
        self.playing = not self.playing

    def step(self, seconds: float) -> None:
        self.t = float(np.clip(self.t + seconds, 0.0, self.duration * self.source.buffered))

    def tick(self, dt: float) -> None:
        if self.playing and not self.grabbed:
            self.t += dt
            limit = self.duration * self.source.buffered
            if self.t >= limit:
                self.t = limit
                if self.source.buffered >= 1.0:
                    self.playing = False

    def reset_gesture(self) -> None:
        self.grabbed = False

    def frame(self, w: int, h: int) -> np.ndarray:
        """Quadro atual ajustado a w × h; reaproveitado enquanto o quadro não muda."""
        key = (self.frame_index, w, h, self.source.buffered >= 1.0)
        if self._render_key != key:
            self._render_key = key
            self._render_img = fit_contain(self.source.get_frame(self.frame_index), w, h)
        return self._render_img
