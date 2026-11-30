"""Módulo gestures: landmarks → eventos (Seção 5.3 da proposta).

- Pinça com histerese: d = ||p4 - p8|| / ||p0 - p9||; ativa se d < on, solta se d > off.
- Swipe pelo traço do centro da palma: deslocamento e velocidade média mínimos,
  período refratário, bloqueio do movimento de volta e tolerância a perdas curtas
  do rastreamento.

As coordenadas x são multiplicadas pela razão de aspecto (largura/altura) para que
as distâncias sejam isotrópicas; as saídas de posição (x do evento, vx) continuam
em frações da largura do quadro.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import GestureConfig

THUMB_TIP, INDEX_TIP, WRIST, MIDDLE_MCP = 4, 8, 0, 9
PALM_POINTS = [0, 5, 9, 13, 17]


@dataclass
class GestureEvent:
    kind: str        # pinch_start | pinch_move | pinch_end | swipe_next | swipe_prev
    t: float
    x: float = 0.0   # fração da largura do quadro
    value: float = 0.0


def _iso(pts: np.ndarray, aspect: float) -> np.ndarray:
    p = pts[:, :2].copy()
    p[:, 0] *= aspect
    return p


def hand_scale(pts: np.ndarray, aspect: float = 1.0) -> float:
    p = _iso(pts, aspect)
    return float(np.linalg.norm(p[WRIST] - p[MIDDLE_MCP]))


def pinch_distance(pts: np.ndarray, aspect: float = 1.0) -> float:
    p = _iso(pts, aspect)
    s = float(np.linalg.norm(p[WRIST] - p[MIDDLE_MCP]))
    if s < 1e-6:
        return float("inf")
    return float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP])) / s


def pinch_point(pts: np.ndarray) -> tuple[float, float]:
    m = (pts[THUMB_TIP, :2] + pts[INDEX_TIP, :2]) / 2.0
    return float(m[0]), float(m[1])


def palm_center(pts: np.ndarray) -> tuple[float, float]:
    c = pts[PALM_POINTS, :2].mean(axis=0)
    return float(c[0]), float(c[1])


class PinchDetector:
    """Pinça com histerese e período de tolerância.

    Se o rastreamento perde a mão por um instante (borrão de movimento, mão na borda),
    a pinça continua ativa por `pinch_grace` segundos antes de soltar, para o scrub
    não "cair" sozinho.
    """

    def __init__(self, cfg: GestureConfig):
        self.on = cfg.pinch_on
        self.off = cfg.pinch_off
        self.grace = cfg.pinch_grace
        self.active = False
        self.d: float | None = None
        self.point: tuple[float, float] | None = None
        self._lost_since: float | None = None

    @property
    def holding_lost(self) -> bool:
        """Pinça ativa, mas sem mão visível (dentro do período de tolerância)."""
        return self.active and self._lost_since is not None

    def update(self, pts: np.ndarray, t: float, aspect: float = 1.0) -> list[GestureEvent]:
        self._lost_since = None
        self.d = pinch_distance(pts, aspect)
        self.point = pinch_point(pts)
        x = self.point[0]
        if not self.active and self.d < self.on:
            self.active = True
            return [GestureEvent("pinch_start", t, x, self.d)]
        if self.active and self.d > self.off:
            self.active = False
            return [GestureEvent("pinch_end", t, x, self.d)]
        if self.active:
            return [GestureEvent("pinch_move", t, x, self.d)]
        return []

    def lost(self, t: float) -> list[GestureEvent]:
        """Sem mão no quadro: solta a pinça só depois do período de tolerância."""
        self.d = None
        if not self.active:
            self.point = None
            return []
        if self._lost_since is None:
            self._lost_since = t
        if t - self._lost_since >= self.grace:
            self.active = False
            self._lost_since = None
            self.point = None
            return [GestureEvent("pinch_end", t)]
        return []

    def reset(self) -> None:
        self.active = False
        self.d = None
        self.point = None
        self._lost_since = None


class SwipeDetector:
    """Swipe detectado pelo traço inteiro, não por um pico de velocidade.

    A cada quadro olha a janela recente (swipe_window, ~0,35 s) e procura o ponto onde
    o traço atual começou (o extremo oposto ao sentido do movimento). Dispara quando:
      - o deslocamento desde esse ponto passa de swipe_min_displacement;
      - a velocidade média do traço passa de swipe_velocity;
      - a mão ainda está se movendo rápido (não dispara depois que o gesto acabou);
      - fora do período refratário.
    Robustez:
      - perdas curtas do rastreamento (< swipe_gap) não apagam o histórico, porque o
        borrão de um movimento rápido costuma fazer o MediaPipe perder a mão por 1–3 quadros;
      - o movimento de volta (sentido oposto ao último disparo) é ignorado por
        swipe_return_block segundos, a menos que a mão pare antes.
    Use landmarks crus (sem o filtro 1€), que não atrasam o pico do movimento.
    """

    def __init__(self, cfg: GestureConfig):
        self.cfg = cfg
        self.vx = 0.0
        self.trail: deque[tuple[float, float, float]] = deque()  # (t, x, y) para a UI
        self.last_fire_t = -1e9
        self.last_direction = 0
        self.reset()

    def reset(self) -> None:
        self._hist: deque[tuple[float, float]] = deque()
        self._lost_since: float | None = None
        self._paused = True
        self._slow_since: float | None = None
        self.vx = 0.0
        self.trail.clear()

    def in_cooldown(self, t: float) -> bool:
        return t - self.last_fire_t < self.cfg.swipe_cooldown

    def update(self, pts: np.ndarray, t: float, aspect: float = 1.0) -> list[GestureEvent]:
        cfg = self.cfg
        cx, cy = palm_center(pts)
        if self._lost_since is not None and t - self._lost_since > cfg.swipe_gap:
            self._hist.clear()
            self.trail.clear()
        self._lost_since = None
        self._hist.append((t, cx))
        while self._hist and self._hist[0][0] < t - cfg.swipe_window:
            self._hist.popleft()
        self.trail.append((t, cx, cy))
        while self.trail and self.trail[0][0] < t - 0.5:
            self.trail.popleft()

        # Velocidade instantânea (últimos ~100 ms).
        recent = [s for s in self._hist if s[0] >= t - 0.1]
        if len(recent) < 2 and len(self._hist) >= 2:
            recent = list(self._hist)[-2:]
        if len(recent) >= 2 and recent[-1][0] > recent[0][0]:
            self.vx = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])
        else:
            self.vx = 0.0

        speed = abs(self.vx)
        # "Parou" = ficou lenta por pelo menos 0,15 s. A virada de sentido no fim de um
        # swipe também passa por velocidade zero, mas dura bem menos que isso.
        if speed < cfg.swipe_rearm_velocity:
            if self._slow_since is None:
                self._slow_since = t
            if t - self._slow_since >= 0.15:
                self._paused = True
        else:
            self._slow_since = None
        if speed < 0.5 * cfg.swipe_velocity or len(self._hist) < 2:
            return []
        direction = 1 if self.vx > 0 else -1
        # Início do traço: o último ponto (mais recente) junto ao extremo oposto ao
        # movimento. Pegar o mais antigo incluiria o tempo com a mão parada antes do gesto.
        xs = np.array([s[1] for s in self._hist])
        extreme = xs.min() if direction > 0 else xs.max()
        near = np.nonzero(np.abs(xs - extreme) <= 0.01)[0]
        t_start, x_start = self._hist[int(near[-1])]
        dx, dt = cx - x_start, t - t_start
        if dt <= 0 or dx * direction < cfg.swipe_min_displacement or abs(dx) / dt < cfg.swipe_velocity:
            return []
        if self.in_cooldown(t):
            return []
        if (direction == -self.last_direction and not self._paused
                and t - self.last_fire_t < cfg.swipe_return_block):
            return []   # movimento de volta logo depois de um swipe
        self.last_fire_t = t
        self.last_direction = direction
        self._paused = False
        self._hist.clear()
        self._hist.append((t, cx))
        # Imagem espelhada: mão para a direita na tela => vx > 0 => próximo.
        kind = "swipe_next" if direction > 0 else "swipe_prev"
        return [GestureEvent(kind, t, cx, abs(dx) / dt * direction)]

    def lost(self, t: float) -> list[GestureEvent]:
        if self._lost_since is None:
            self._lost_since = t
        elif t - self._lost_since > self.cfg.swipe_gap:
            self.reset()
        self.vx = 0.0
        return []


FINGER_TIPS = [8, 12, 16, 20]


def curl_ratio(pts: np.ndarray, aspect: float = 1.0) -> float:
    """Distância média das pontas dos dedos ao punho, em unidades de escala da mão.

    Mão aberta fica perto de 1,8–2,0; punho fechado, abaixo de ~1,1.
    """
    p = _iso(pts, aspect)
    s = float(np.linalg.norm(p[WRIST] - p[MIDDLE_MCP]))
    if s < 1e-6:
        return float("inf")
    return float(np.mean(np.linalg.norm(p[FINGER_TIPS] - p[WRIST], axis=1))) / s


class FistDetector:
    """Punho fechado e mantido por `hold` segundos dispara um evento (voltar à biblioteca).

    É a extensão prevista na proposta (Seção 5.3): um gesto dedicado para trocar de tela.
    """

    def __init__(self, threshold: float = 1.15, release: float = 1.35, hold: float = 1.0):
        self.threshold = threshold
        self.release = release
        self.hold = hold
        self.reset()

    def reset(self) -> None:
        self.closed = False
        self._since: float | None = None
        self._fired = False
        self.ratio: float | None = None
        self.progress = 0.0

    def update(self, pts: np.ndarray, t: float, aspect: float = 1.0) -> list[GestureEvent]:
        self.ratio = curl_ratio(pts, aspect)
        if not self.closed and self.ratio < self.threshold:
            self.closed, self._since, self._fired = True, t, False
        elif self.closed and self.ratio > self.release:
            self.closed, self._since = False, None
        if not self.closed:
            self.progress = 0.0
            return []
        self.progress = min((t - self._since) / self.hold, 1.0)
        if self.progress >= 1.0 and not self._fired:
            self._fired = True
            return [GestureEvent("fist_hold", t, value=self.ratio)]
        return []

    def lost(self, t: float) -> list[GestureEvent]:
        self.reset()
        return []


class DwellSelector:
    """Pinça mantida por `hold` segundos confirma uma escolha (usado na biblioteca).

    Exigir a pinça parada por um instante evita abrir um item sem querer
    no meio de um swipe.
    """

    def __init__(self, hold: float = 0.6, max_drift: float = 0.06):
        self.hold = hold
        self.max_drift = max_drift
        self.reset()

    def reset(self) -> None:
        self._start: tuple[float, float] | None = None   # (t, x)
        self.progress = 0.0
        self._fired = False

    def update(self, pinch_active: bool, x: float | None, t: float) -> bool:
        if not pinch_active or x is None:
            self.reset()
            return False
        if self._start is None or abs(x - self._start[1]) > self.max_drift:
            self._start = (t, x)
            self._fired = False
        self.progress = min((t - self._start[0]) / self.hold, 1.0)
        if self.progress >= 1.0 and not self._fired:
            self._fired = True
            return True
        return False
