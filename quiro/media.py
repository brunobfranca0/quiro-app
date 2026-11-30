"""Biblioteca de mídias: descobre vídeos e apresentações, gera miniaturas e abre arquivos.

Estrutura esperada:
  media/videos/        vídeos (+ library.json com título e crédito de cada um)
  media/slides/        pastas de imagens (com captions.json opcional) e PDFs
Arquivos abertos pelo seletor (tecla O) entram na biblioteca durante a sessão.
"""
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT
from .modes.presentation import IMAGE_EXTS, SlideDeck, fit_with_backdrop
from .modes.video import ClockVideoSource, FileVideoSource, fit_contain

MEDIA = ROOT / "media"
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"}
THUMB_W, THUMB_H = 384, 216


@dataclass
class MediaItem:
    kind: str                 # "video" | "clock" | "slides" | "remote"
    title: str
    subtitle: str = ""
    path: str | None = None
    meta: dict = field(default_factory=dict)
    thumb: np.ndarray | None = None
    duration: float | None = None
    count: int | None = None   # número de slides

    @property
    def section(self) -> str:
        return "Vídeos" if self.kind in ("video", "clock") else "Apresentações"


def _video_thumb(path: str) -> tuple[np.ndarray | None, float | None]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, None
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    img = None
    # Lê até ~40% do vídeo (seek em webm é impreciso; ler em sequência é confiável).
    target = int(n * 0.4) if n > 0 else 30
    for i in range(target + 1):
        ok = cap.grab()
        if not ok:
            break
    ok, frame = cap.retrieve()
    if ok:
        img = fit_contain(frame, THUMB_W, THUMB_H)
    cap.release()
    return img, (n / fps if n > 0 else None)


class Library:
    def __init__(self):
        self.items: list[MediaItem] = []
        self._decks: dict[str, SlideDeck] = {}
        self._scan()
        threading.Thread(target=self._make_thumbs, daemon=True).start()

    # --- descoberta -------------------------------------------------------------
    def _scan(self) -> None:
        vids = MEDIA / "videos"
        meta = {}
        if (vids / "library.json").exists():
            for v in json.loads((vids / "library.json").read_text(encoding="utf-8")).get("videos", []):
                meta[v["file"]] = v
        files = sorted(vids.iterdir(), key=lambda f: (list(meta).index(f.name) if f.name in meta else 999, f.name)) \
            if vids.exists() else []
        self.items.append(MediaItem("clock", ClockVideoSource.title.split(" · ")[0], "24 horas em 1 minuto",
                                    duration=60.0))
        for f in files:
            if f.suffix.lower() in VIDEO_EXTS:
                m = meta.get(f.name, {})
                self.items.append(MediaItem("video", m.get("title", f.stem), m.get("credit", ""), str(f), m))
        slides = MEDIA / "slides"
        if slides.exists():
            for f in sorted(slides.iterdir()):
                if f.is_dir() and any(x.suffix.lower() in IMAGE_EXTS for x in f.iterdir()):
                    self._add_slides(str(f))
                elif f.suffix.lower() == ".pdf":
                    self._add_slides(str(f))
        self.items.append(MediaItem("remote", "Controlar outro programa",
                                    "Google Slides (Apresentar), PowerPoint (F5) ou PDF"))

    def _add_slides(self, path: str) -> MediaItem:
        p = Path(path)
        title = p.stem if p.is_file() else p.name
        cap = p / "captions.json"
        if p.is_dir() and cap.exists():
            title = json.loads(cap.read_text(encoding="utf-8")).get("title", title)
        item = MediaItem("slides", title, "PDF" if p.suffix.lower() == ".pdf" else "Fotos", str(p))
        # Mantém "Controlar outro programa" como último cartão.
        pos = len(self.items) - 1 if self.items and self.items[-1].kind == "remote" else len(self.items)
        self.items.insert(pos, item)
        return item

    def find(self, path: str) -> MediaItem | None:
        target = Path(path).resolve()
        for it in self.items:
            if it.path and Path(it.path).resolve() == target:
                return it
        return None

    def add_file(self, path: str) -> MediaItem:
        """Adiciona um arquivo escolhido pelo usuário (ou devolve o item, se já existe).

        Levanta ValueError se o formato não for suportado.
        """
        p = Path(path)
        ext = p.suffix.lower()
        existing = self.find(str(p.parent if ext in IMAGE_EXTS else p))
        if existing:
            return existing
        if ext in VIDEO_EXTS:
            item = MediaItem("video", p.stem, "Arquivo local", str(p))
            pos = max(i for i, it in enumerate(self.items) if it.section == "Vídeos") + 1
            self.items.insert(pos, item)
        elif ext == ".pdf" or ext in IMAGE_EXTS or p.is_dir():
            item = self._add_slides(str(p.parent if ext in IMAGE_EXTS else p))
            self.deck(item)   # valida já
        elif ext in (".pptx", ".ppt", ".odp", ".key"):
            raise ValueError("Exporte a apresentação como PDF (Arquivo → Exportar → PDF) "
                             "ou use \"Controlar outro programa\".")
        else:
            raise ValueError(f"Formato não suportado: {p.name}")
        threading.Thread(target=self._thumb_for, args=(item,), daemon=True).start()
        return item

    # --- miniaturas -------------------------------------------------------------
    def _make_thumbs(self) -> None:
        for item in list(self.items):
            self._thumb_for(item)

    def _thumb_for(self, item: MediaItem) -> None:
        try:
            if item.kind == "clock":
                src = ClockVideoSource()
                item.thumb = fit_contain(src.get_frame(int(src.frame_count * 0.42)), THUMB_W, THUMB_H)
            elif item.kind == "video":
                cache = MEDIA / ".thumbs" / (Path(item.path).name + ".jpg")
                if cache.exists() and cache.stat().st_mtime >= Path(item.path).stat().st_mtime:
                    item.thumb = cv2.imdecode(np.fromfile(str(cache), np.uint8), cv2.IMREAD_COLOR)
                    cap = cv2.VideoCapture(item.path)
                    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
                    item.duration = n / fps if n > 0 else None
                    cap.release()
                else:
                    item.thumb, item.duration = _video_thumb(item.path)
                    if item.thumb is not None:
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imencode(".jpg", item.thumb)[1].tofile(str(cache))
            elif item.kind == "slides":
                deck = self.deck(item)
                item.count = len(deck)
                item.thumb = deck.thumbnail(THUMB_W, THUMB_H)
        except Exception as e:  # miniatura nunca derruba o app
            print(f"[media] miniatura de {item.title}: {e}")

    def deck(self, item: MediaItem) -> SlideDeck:
        if item.path not in self._decks:
            self._decks[item.path] = SlideDeck.load(item.path)
        return self._decks[item.path]

    def open_video(self, item: MediaItem):
        if item.kind == "clock":
            return ClockVideoSource()
        return FileVideoSource(item.path, item.title, item.subtitle)


def pick_file() -> str | None:
    """Seletor de arquivos nativo (tkinter). Bloqueia até o usuário escolher."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Abrir vídeo ou apresentação",
        initialdir=str(MEDIA),
        filetypes=[
            ("Vídeos e apresentações", "*.mp4 *.webm *.mov *.avi *.mkv *.m4v *.pdf *.png *.jpg *.jpeg *.pptx"),
            ("Vídeos", "*.mp4 *.webm *.mov *.avi *.mkv *.m4v"),
            ("PDF", "*.pdf"),
            ("Imagens (abre a pasta inteira)", "*.png *.jpg *.jpeg *.webp"),
            ("Todos os arquivos", "*.*"),
        ],
    )
    root.destroy()
    return path or None


def screen_size() -> tuple[int, int]:
    """Resolução do monitor principal em pixels físicos (Windows); 1920×1080 se não souber."""
    if os.name == "nt":
        try:
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
            u = ctypes.windll.user32
            return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
        except Exception:
            pass
    return 1920, 1080
