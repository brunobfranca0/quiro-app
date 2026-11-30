"""Módulo hand_tracker: inferência do MediaPipe Hand Landmarker + filtro 1€.

Entrada: quadro BGR. Saída: 21 landmarks (x, y, z) normalizados em [0, 1].
Usa o modo VIDEO: o detector de palma só roda de novo quando o rastreamento
perde a mão, o que reduz o custo por quadro.
"""
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .config import MODEL_URL, TrackerConfig
from .filters import OneEuroFilter

# Pares de landmarks ligados no esqueleto da mão (para desenhar).
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class HandObservation:
    landmarks: np.ndarray   # (21, 3) filtrados
    raw: np.ndarray         # (21, 3) como saíram do modelo
    handedness: str         # "Left" / "Right" (assume imagem espelhada)
    score: float


def ensure_model(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[hand_tracker] Baixando modelo para {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        model = ensure_model(cfg.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta, cfg.filter_d_cutoff)
        self._last_ts = -1
        self._last_center: np.ndarray | None = None
        self._last_seen = -1e9

    @staticmethod
    def _center(raw: np.ndarray) -> np.ndarray:
        return raw[[0, 5, 9, 13, 17], :2].mean(axis=0)

    def _choose(self, hands: list[np.ndarray], t: float) -> int:
        """Escolhe qual mão seguir quando há mais de uma no quadro.

        Continua com a mão mais próxima da que estava sendo seguida (evita saltar para
        outra pessoa ou para a outra mão no meio de um gesto); sem histórico recente,
        fica com a maior, que costuma ser a mais próxima da câmera.
        """
        if len(hands) == 1:
            return 0
        if self._last_center is not None and t - self._last_seen < 0.5:
            dists = [np.linalg.norm(self._center(h) - self._last_center) for h in hands]
            return int(np.argmin(dists))
        sizes = [np.linalg.norm(h[0, :2] - h[9, :2]) for h in hands]
        return int(np.argmax(sizes))

    def process(self, frame_bgr: np.ndarray, t: float) -> HandObservation | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(t * 1000), self._last_ts + 1)  # o modo VIDEO exige tempos crescentes
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            if t - self._last_seen > 0.3:   # perda curta não zera o filtro (evita salto ao voltar)
                self._filter.reset()
            return None
        hands = [np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64) for lms in result.hand_landmarks]
        k = self._choose(hands, t)
        raw = hands[k]
        center = self._center(raw)
        if self._last_center is not None and np.linalg.norm(center - self._last_center) > 0.35:
            self._filter.reset()            # outra mão: não arrasta o filtro até ela
        self._last_center, self._last_seen = center, t
        filtered = self._filter(raw, t) if self.cfg.use_filter else raw.copy()
        hand = result.handedness[k][0] if len(result.handedness) > k else None
        return HandObservation(
            landmarks=filtered,
            raw=raw,
            handedness=hand.category_name if hand else "?",
            score=float(hand.score) if hand else 0.0,
        )

    def close(self) -> None:
        self._landmarker.close()
