"""Texto com acentos e tipografia de verdade sobre imagens OpenCV.

As fontes Hershey do OpenCV só têm ASCII. Aqui cada texto é rasterizado uma vez
pelo Pillow como máscara alfa, guardado em cache e misturado na imagem; como a
maioria dos textos se repete de um quadro para o outro, o custo por quadro é só
a mistura de pequenas regiões.
"""
import unicodedata
from functools import lru_cache

import cv2
import numpy as np

from .theme import STYLES

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = None

_FALLBACKS = ["DejaVuSans.ttf", "Helvetica.ttc", "LiberationSans-Regular.ttf", "arial.ttf"]


@lru_cache(maxsize=128)
def _font(size: int, style: str):
    if Image is None:
        return None
    file, variation = STYLES.get(style, STYLES["body"])
    for name in [file, *_FALLBACKS]:
        try:
            f = ImageFont.truetype(name, size)
        except OSError:
            continue
        if variation and name == file:
            try:
                f.set_variation_by_name(variation)
            except (OSError, ValueError):
                pass
        return f
    return None


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


@lru_cache(maxsize=2048)
def _sprite(text: str, size: int, style: str, anchor: str, tracking: float):
    """Máscara alfa (float32) e deslocamento em relação ao ponto de âncora."""
    f = _font(size, style)
    if tracking:
        # Espaçamento entre letras (rótulos em caixa alta): desenha letra a letra.
        widths = [f.getlength(ch) + tracking * size for ch in text]
        total = int(sum(widths)) + 2
        asc, desc = f.getmetrics()
        pad = int(size * 0.35)   # espaço para acentos em maiúsculas (Á, Ó, Ç)
        im = Image.new("L", (max(total, 1), pad + asc + desc), 0)
        d = ImageDraw.Draw(im)
        x = 0.0
        for ch, w in zip(text, widths):
            d.text((x, pad), ch, font=f, fill=255)
            x += w
        h = asc + desc
        ox = {"l": 0, "m": -total // 2, "r": -total}[anchor[0]]
        oy = {"a": 0, "t": 0, "m": -h // 2, "s": -asc, "b": -h, "d": -h}[anchor[1]] - pad
        return np.asarray(im, np.float32) / 255.0, (ox, oy)
    l, t, r, b = f.getbbox(text, anchor=anchor)
    w, h = max(r - l, 1), max(b - t, 1)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((-l, -t), text, font=f, fill=255, anchor=anchor)
    return np.asarray(im, np.float32) / 255.0, (l, t)


def text_width(text: str, size: int, style: str = "body", tracking: float = 0.0) -> int:
    f = _font(size, style)
    if f is None:
        (w, _), _ = cv2.getTextSize(_ascii(text), cv2.FONT_HERSHEY_SIMPLEX, size / 30, 1)
        return w
    return int(sum(f.getlength(ch) + tracking * size for ch in text)) if tracking else int(f.getlength(text))


class TextLayer:
    """Fila de textos; chame flush(img) depois de desenhar as formas do quadro."""

    def __init__(self):
        self._items = []

    def put(self, text: str, org, size: int = 18, color=(255, 255, 255), style: str = "body",
            anchor: str = "la", alpha: float = 1.0, tracking: float = 0.0, bold: bool = False) -> None:
        """org em pixels; color em BGR; anchor no padrão do Pillow (la, mm, rs...).

        tracking: espaçamento extra entre letras, em frações do tamanho da fonte.
        """
        if not text:
            return
        if bold and style == "body":
            style = "body-strong"
        self._items.append((text, (int(org[0]), int(org[1])), int(size), color, style, anchor, alpha, tracking))

    def flush(self, img: np.ndarray) -> np.ndarray:
        if not self._items:
            return img
        if _font(18, "body") is None:
            self._flush_hershey(img)
            return img
        H, W = img.shape[:2]
        for text, (x, y), size, color, style, anchor, alpha, tracking in self._items:
            mask, (ox, oy) = _sprite(text, size, style, anchor, tracking)
            x0, y0 = x + ox, y + oy
            x1, y1 = x0 + mask.shape[1], y0 + mask.shape[0]
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if cx0 >= cx1 or cy0 >= cy1:
                continue
            a = mask[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, None]
            if alpha < 1.0:
                a = a * alpha
            roi = img[cy0:cy1, cx0:cx1]
            roi[:] = (roi * (1.0 - a) + np.array(color, np.float32) * a).astype(np.uint8)
        self._items.clear()
        return img

    def _flush_hershey(self, img):
        for text, (x, y), size, color, style, anchor, alpha, tracking in self._items:
            s = _ascii(text)
            scale = size / 30
            (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x -= {"l": 0, "m": w // 2, "r": w}[anchor[0]]
            y += {"a": h, "t": h, "m": h // 2}.get(anchor[1], 0)
            cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        self._items.clear()
