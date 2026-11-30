"""Modo Apresentação: swipe → próximo/anterior slide.

Fontes de slides:
  - pasta de imagens (com captions.json opcional: título, subtítulo e crédito por imagem);
  - PDF (via PyMuPDF), por exemplo uma apresentação exportada do PowerPoint;
  - "controle remoto": envia ← / → ao programa em foco (PyAutoGUI), para usar com
    PowerPoint, Google Slides ou um leitor de PDF em tela cheia.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from ..gestures import GestureEvent
from .video import fit_contain

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _ease_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


def _read_image(path: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def fit_with_backdrop(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Imagem inteira no centro sobre uma versão ampliada, desfocada e escurecida dela.

    Fotos quadradas ou verticais ocupam a tela sem barras pretas e sem cortar a imagem.
    """
    ih, iw = img.shape[:2]
    if abs(iw / ih - w / h) < 0.02:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    s = max(w / iw, h / ih)
    small = cv2.resize(img, (max(1, int(iw * s / 16)), max(1, int(ih * s / 16))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    back = cv2.resize(small, (int(iw * s) + 1, int(ih * s) + 1), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (back.shape[0] - h) // 2, (back.shape[1] - w) // 2
    back = (back[y0:y0 + h, x0:x0 + w] * 0.35).astype(np.uint8)
    s2 = min(w / iw, h / ih)
    nw, nh = int(iw * s2), int(ih * s2)
    fg = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s2 < 1 else cv2.INTER_LINEAR)
    x, y = (w - nw) // 2, (h - nh) // 2
    back[y:y + nh, x:x + nw] = fg
    return back


class SlideDeck:
    def __init__(self, slides: list[np.ndarray], title: str, captions: list[dict] | None = None,
                 photo: bool = False, path: str | None = None):
        if not slides:
            raise ValueError("Nenhum slide encontrado.")
        self.slides = slides
        self.title = title
        self.name = title
        self.captions = captions or [{} for _ in slides]
        self.photo = photo      # fotos: preenche a tela com fundo desfocado
        self.path = path

    def __len__(self) -> int:
        return len(self.slides)

    @classmethod
    def load(cls, path: str | Path) -> "SlideDeck":
        p = Path(path)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            p = p.parent   # uma imagem escolhida: abre a pasta inteira
        if p.is_dir():
            meta = {}
            if (p / "captions.json").exists():
                meta = json.loads((p / "captions.json").read_text(encoding="utf-8"))
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
            slides, caps = [], []
            for f in files:
                img = _read_image(f)
                if img is not None:
                    slides.append(img)
                    caps.append(meta.get("slides", {}).get(f.name, {}))
            return cls(slides, meta.get("title", p.name), caps, photo=True, path=str(p))
        if p.suffix.lower() == ".pdf":
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz  # versões antigas do PyMuPDF
            doc = fitz.open(str(p))
            slides = []
            for page in doc:
                zoom = 1920 / max(page.rect.width, 1)
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
                arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                slides.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR))
            return cls(slides, p.stem, photo=False, path=str(p))
        if p.suffix.lower() in (".pptx", ".ppt", ".key", ".odp"):
            raise ValueError("Arquivos de PowerPoint precisam ser exportados como PDF "
                             "(Arquivo → Exportar → PDF) ou controlados pelo modo remoto.")
        raise ValueError(f"Formato não suportado: {p.name}")

    def thumbnail(self, w: int, h: int) -> np.ndarray:
        img = self.slides[0]
        return fit_with_backdrop(img, w, h) if self.photo else fit_contain(img, w, h)


class PresentationMode:
    name = "Apresentação"
    key = "presentation"
    TRANSITION_S = 0.42
    BOUNCE_S = 0.30

    def __init__(self, deck: SlideDeck | None, send_keys: bool = False):
        self.deck = deck
        self.send_keys = send_keys or deck is None
        self.index = 0
        self.sent = 0                       # teclas enviadas no modo remoto
        self.last_sent: str | None = None
        self._from: int | None = None
        self._dir = 0
        self._t_start = 0.0
        self._bounce: tuple[int, float] | None = None   # (sentido, instante)
        self._cache: dict = {}
        self.sender = None
        self.target: str | None = None          # título da janela que recebe as teclas
        self.blocked_at: float | None = None    # última vez que o foco estava no próprio Quiro
        self.last_sent_at = -1e9
        if self.send_keys:
            from ..remote import KeySender
            self.sender = KeySender()

    @property
    def caption(self) -> dict:
        return self.deck.captions[self.index] if self.deck else {}

    def go(self, delta: int, now: float) -> bool:
        if self.send_keys:
            key = "right" if delta > 0 else "left"
            sent, self.target = self.sender.press(key)
            if not sent:                 # foco no próprio Quiro: a tecla voltaria para nós
                self.blocked_at = now
                return False
            self.sent += 1
            self.last_sent = key
            self.last_sent_at = now
            self.blocked_at = None
            return True
        new = self.index + delta
        if not 0 <= new < len(self.deck):
            self._bounce = (delta, now)
            return False
        self._from, self._dir, self._t_start = self.index, delta, now
        self.index = new
        return True

    def handle(self, ev: GestureEvent, now: float) -> list[dict]:
        if ev.kind in ("swipe_next", "swipe_prev"):
            delta = 1 if ev.kind == "swipe_next" else -1
            moved = self.go(delta, now)
            return [{"command": "next" if delta > 0 else "prev", "slide": self.index + 1, "moved": moved}]
        return []

    def tick(self, dt: float) -> None:
        pass

    def reset_gesture(self) -> None:
        pass

    def _slide(self, i: int, w: int, h: int) -> np.ndarray:
        key = (i, w, h)
        if key not in self._cache:
            if len(self._cache) > 12:
                self._cache.clear()
            img = self.deck.slides[i]
            self._cache[key] = fit_with_backdrop(img, w, h) if self.deck.photo else fit_contain(img, w, h)
        return self._cache[key]

    @property
    def animating(self) -> bool:
        return self._from is not None or self._bounce is not None

    def frame(self, w: int, h: int, now: float) -> np.ndarray:
        cur = self._slide(self.index, w, h)
        if self._bounce is not None:
            d, t0 = self._bounce
            u = (now - t0) / self.BOUNCE_S
            if u >= 1:
                self._bounce = None
                return cur
            off = int(-d * w * 0.035 * np.sin(np.pi * u))   # empurra e volta: "não há mais slides"
            if not off:
                return cur
            out = np.zeros_like(cur)
            if off > 0:
                out[:, off:] = cur[:, : w - off]
            else:
                out[:, :off] = cur[:, -off:]
            return out
        if self._from is None:
            return cur
        u = (now - self._t_start) / self.TRANSITION_S
        if u >= 1.0:
            self._from = None
            return cur
        e = _ease_out(u)
        prev = self._slide(self._from, w, h)
        off = int(w * e)
        out = np.empty_like(cur)
        if self._dir > 0:   # próximo: o novo entra pela direita
            out[:, : w - off] = prev[:, off:]
            out[:, w - off:] = cur[:, :off]
        else:               # anterior: entra pela esquerda
            out[:, off:] = prev[:, : w - off]
            out[:, :off] = cur[:, w - off:]
        return out
