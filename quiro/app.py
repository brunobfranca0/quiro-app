"""Laço principal: captura → tracking → gestos → tela ativa → UI.

Telas:
  library       desliza para escolher, pinça e segura para abrir
  video         pinça + Δx = scrub
  presentation  swipe = próximo / anterior (visualizador interno ou teclas para outro programa)
Punho fechado por 1 s (ou Esc) volta à biblioteca.
"""
import argparse
import os
import threading
import time
from dataclasses import replace

import cv2

from .camera import (Camera, camera_names, load_choice, probe_cameras, save_choice,
                     windows_camera_block)
from .config import AppConfig
from .gestures import DwellSelector, FistDetector, PinchDetector, SwipeDetector
from .hand_tracker import HandTracker
from .media import Library, MediaItem, pick_file, screen_size
from .remote import OWN_TITLE, foreground_title
from .worker import TrackingWorker
from .metrics import Metrics
from .modes import PresentationMode, VideoMode
from .ui import UI, UIState

WINDOW = OWN_TITLE   # o modo remoto reconhece a própria janela por este título
WINDOWED = (1280, 720)
COMPACT = (400, 330)   # janela do modo remoto: câmera + barra de estado
MAX_RENDER_W = 1920
FRAME_BUDGET = 1 / 60   # a tela é desenhada a até 60 FPS

# Códigos de cv2.waitKeyEx (Windows / Linux GTK).
KEY_LEFT = {2424832, 65361}
KEY_RIGHT = {2555904, 65363}
KEY_UP = {2490368, 65362}
KEY_DOWN = {2621440, 65364}


def parse_args(argv=None) -> AppConfig:
    p = argparse.ArgumentParser(
        prog="python -m quiro",
        description="Controle de vídeo e de apresentações por gestos de mão (MediaPipe).",
    )
    p.add_argument("--video", help="abre direto este vídeo")
    p.add_argument("--slides", help="abre direto esta apresentação (PDF ou pasta de imagens)")
    p.add_argument("--keys", action="store_true", help="abre direto o controle remoto (teclas ←/→ para outro programa)")
    p.add_argument("--fullscreen", action="store_true", help="começa em tela cheia (tecla F alterna)")
    p.add_argument("--camera", type=int, default=None,
                   help="índice da webcam (padrão: a última escolhida com a tecla W)")
    p.add_argument("--camera-file", help="usar um vídeo gravado no lugar da webcam")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--no-mirror", action="store_true", help="não espelhar a câmera")
    p.add_argument("--no-filter", action="store_true", help="desativar o filtro 1€")
    p.add_argument("--pinch-on", type=float, help="limiar de ativação da pinça (0,25)")
    p.add_argument("--pinch-off", type=float, help="limiar de liberação da pinça (0,35)")
    p.add_argument("--gain", type=float, help="ganho k do scrub linear (1,5)")
    p.add_argument("--scrub", choices=["edge", "linear"], default="edge",
                   help="edge: borda da câmera = fim do vídeo (padrão); linear: fórmula da proposta")
    p.add_argument("--swipe-velocity", type=float, help="limiar de |vx| em larguras/s (1,2)")
    p.add_argument("--swipe-displacement", type=float, help="deslocamento mínimo do swipe (0,20)")
    p.add_argument("--cooldown", type=float, help="período refratário do swipe em s (0,6)")
    p.add_argument("--min-confidence", type=float, help="confiança mínima de detecção/rastreamento (0,5)")
    p.add_argument("--no-log", action="store_true", help="não gravar CSV em logs/")
    p.add_argument("--headless", action="store_true", help="sem janela (benchmark/teste)")
    p.add_argument("--max-frames", type=int, help="encerrar após N quadros")
    a = p.parse_args(argv)

    cfg = AppConfig()
    cfg.video_path, cfg.slides_path, cfg.send_keys = a.video, a.slides, a.keys
    cfg.start_mode = "video" if a.video else ("presentation" if (a.slides or a.keys) else "library")
    cfg.camera.index, cfg.camera.file = a.camera, a.camera_file
    cfg.camera.width, cfg.camera.height, cfg.camera.mirror = a.width, a.height, not a.no_mirror
    cfg.tracker.use_filter = not a.no_filter
    g = cfg.gestures
    for attr, val in (("pinch_on", a.pinch_on), ("pinch_off", a.pinch_off), ("scrub_gain", a.gain),
                      ("swipe_velocity", a.swipe_velocity), ("swipe_min_displacement", a.swipe_displacement),
                      ("swipe_cooldown", a.cooldown)):
        if val is not None:
            setattr(g, attr, val)
    g.scrub_mode = a.scrub
    if g.pinch_on >= g.pinch_off:
        p.error("--pinch-on deve ser menor que --pinch-off (histerese)")
    if a.min_confidence is not None:
        t = cfg.tracker
        t.min_detection_confidence = t.min_presence_confidence = t.min_tracking_confidence = a.min_confidence
    cfg.headless, cfg.max_frames, cfg.no_log = a.headless, a.max_frames, a.no_log
    cfg.fullscreen = a.fullscreen
    return cfg


class App:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.library = Library()
        self.pinch = PinchDetector(cfg.gestures)
        self.swipe = SwipeDetector(cfg.gestures)
        self.fist = FistDetector()
        self.dwell = DwellSelector()
        self.tracker = HandTracker(cfg.tracker)
        self.toast = None
        self.picker: dict | None = None        # seletor de câmera (tecla W)
        self._pending_camera = None            # (Camera, índice, nome) aberta em segundo plano
        self._dark_hint_at = 0.0
        self.camera = self._open_start_camera()
        self.metrics = Metrics(cfg.log_dir, enabled=not cfg.no_log)
        self.ui = UI()
        self.screen = "library"
        self.selected = 0
        self.video: VideoMode | None = None
        self.presentation: PresentationMode | None = None
        self.show_camera, self.show_diag, self.show_help = True, False, False
        self.fullscreen = False
        self.grabbed_once = False
        self.recent: list[str] = []
        self._screen_px = screen_size()
        self._need_release = False   # após abrir algo pela pinça, espera soltar
        self.compact = False          # janela pequena e sempre visível (modo remoto)
        self._window_ready = False
        self._was_fullscreen = False
        self._pending_focus_return = False
        self._target_checked = 0.0
        self.worker: TrackingWorker | None = None

        start = cfg.video_path or cfg.slides_path
        if start:
            self.open_item(self.library.add_file(start))
        elif cfg.send_keys:
            self.open_item(self.library.items[-1])

    # --- câmera ----------------------------------------------------------------
    def _camera_label(self, index: int, names: list[str]) -> str:
        return names[index] if 0 <= index < len(names) else f"Câmera {index + 1}"

    def _open_start_camera(self):
        """Abre a câmera pedida (--camera), senão a última escolhida, senão a 0.
        Se ela não abrir ou só mostrar preto, tenta as outras e avisa."""
        cfg = self.cfg.camera
        if cfg.file:
            return Camera(cfg)
        names = camera_names()
        order: list[int] = []
        if cfg.index is not None:
            order.append(cfg.index)
        else:
            saved = load_choice() or {}
            if names and saved.get("name") in names:      # o índice muda quando se pluga outra
                order.append(names.index(saved["name"]))
            elif isinstance(saved.get("index"), int):
                order.append(saved["index"])
        order += [i for i in range(max(len(names), 3)) if i not in order]
        first, dark, error = order[0], None, None
        for i in order:
            try:
                cam = Camera(replace(cfg, index=i))
            except RuntimeError as e:
                error = error or e
                continue
            cam.name = self._camera_label(i, names)
            if not getattr(cam, "dark_at_start", False):
                if dark is not None:
                    dark.release()
                if i != first:
                    self.notify(f"{self._camera_label(first, names)} sem imagem · usando {cam.name} (W troca)", extra=4.0)
                return cam
            if dark is None:
                dark = cam
            else:
                cam.release()
            if i != first and dark is not None:
                break     # não abre todas: a primeira escura já serve de reserva
        if dark is not None:
            self.notify(self._dark_message(), extra=6.0)
            return dark
        raise error or RuntimeError("Nenhuma webcam encontrada.")

    def _dark_message(self) -> str:
        """Aviso de câmera preta: diz se é o Windows bloqueando (comum em PCs de laboratório)."""
        block = windows_camera_block()
        if block:
            return f"Câmera preta: {block}"
        return "A câmera não está mostrando imagem · aperte W para escolher outra"

    def open_picker(self) -> None:
        if self.cfg.camera.file or self.compact:
            return
        cur = getattr(self.camera, "index", 0)
        names = camera_names()          # no thread principal: usa COM no Windows
        pk = {"items": None, "sel": 0, "current": cur, "busy": None, "failed": set()}
        self.picker = pk
        if names:
            self._set_picker_items(pk, list(range(len(names))), names)
        else:
            def probe():
                self._set_picker_items(pk, probe_cameras(skip={cur}), [])
            threading.Thread(target=probe, daemon=True).start()

    def _set_picker_items(self, pk: dict, indices: list[int], names: list[str]) -> None:
        if pk["current"] not in indices:
            indices = sorted(set(indices) | {pk["current"]})
        items = [(i, self._camera_label(i, names)) for i in indices]
        pk["sel"] = next((k for k, (i, _) in enumerate(items) if i == pk["current"]), 0)
        pk["items"] = items

    def picker_key(self, key: int, ch: str, k: int) -> None:
        pk = self.picker
        if k == 27 or ch == "w" or ch == "q":
            self.picker = None
            return
        items = pk["items"]
        if not items or pk["busy"] is not None:
            return
        if key in KEY_DOWN or key in KEY_RIGHT:
            pk["sel"] = (pk["sel"] + 1) % len(items)
        elif key in KEY_UP or key in KEY_LEFT:
            pk["sel"] = (pk["sel"] - 1) % len(items)
        elif k == 13 or ch == " ":
            index, name = items[pk["sel"]]
            if index == pk["current"]:
                self.picker = None
                return
            pk["busy"] = index

            def open_it():
                try:
                    cam = Camera(replace(self.cfg.camera, index=index))
                except Exception:
                    pk["busy"] = None
                    pk["failed"].add(index)
                    return
                cam.name = name
                self._pending_camera = (cam, index, name)
            threading.Thread(target=open_it, daemon=True).start()

    def _swap_camera(self) -> bool:
        """Troca para a câmera aberta em segundo plano. Retorna True se trocou."""
        pending, self._pending_camera = self._pending_camera, None
        if pending is None:
            return False
        cam, index, name = pending
        if self.worker is not None:
            self.worker.stop()
        self.camera.release()
        self.camera = cam
        if self.worker is not None:
            self.worker = TrackingWorker(cam, self.tracker)
        save_choice(index, name)
        self.picker = None
        msg = f"Câmera: {name}"
        if getattr(cam, "dark_at_start", False):
            msg += " · sem imagem (lente tampada?)"
        self.notify(msg)
        return True

    # --- navegação -------------------------------------------------------------
    def notify(self, text: str, extra: float = 0.0) -> None:
        """Aviso no rodapé por 3 s (+ extra, para avisos dados antes de a janela abrir)."""
        self.toast = (text, time.perf_counter() + extra)

    def open_item(self, item: MediaItem) -> None:
        try:
            if item.kind in ("video", "clock"):
                self.close_media()
                g = self.cfg.gestures
                self.video = VideoMode(self.library.open_video(item), g.scrub_gain, g.scrub_mode,
                                       (g.scrub_safe_left, g.scrub_safe_right), g.scrub_min_room)
                self.screen = "video"
                self.grabbed_once = False
            elif item.kind == "slides":
                self.close_media()
                self.presentation = PresentationMode(self.library.deck(item))
                self.screen = "presentation"
            elif item.kind == "remote":
                self.close_media()
                self.presentation = PresentationMode(None, send_keys=True)
                self.screen = "presentation"
                self.enter_compact()
        except Exception as e:
            self.notify(str(e))
            return
        self.selected = self.library.items.index(item)
        self.pinch.reset()
        self.swipe.reset()
        self.fist.reset()
        self.dwell.reset()
        self.metrics.log(self.screen, "open", title=item.title)
        self._need_release = True
        self.toast = None

    def close_media(self) -> None:
        if self.video is not None:
            self.video.source.close()
        self.video = None
        self.presentation = None

    def back_to_library(self) -> None:
        if self.screen == "library":
            return
        self.close_media()
        self.screen = "library"
        self.leave_compact()
        self.pinch.reset()
        self.swipe.reset()
        self.fist.reset()
        self.dwell.reset()
        self._need_release = True
        self.metrics.log("library", "back")

    def move_selection(self, delta: int) -> None:
        n = len(self.library.items)
        self.selected = (self.selected + delta) % n
        self.dwell.reset()

    def move_row(self, delta: int) -> None:
        items = self.library.items
        cur = items[self.selected].section
        target = "Apresentações" if delta > 0 else "Vídeos"
        if cur == target:
            return
        self.selected = next(i for i, it in enumerate(items) if it.section == target)

    def open_file_dialog(self) -> None:
        path = pick_file()
        if not path:
            return
        try:
            item = self.library.add_file(path)
        except Exception as e:
            self.notify(str(e))
            return
        self.open_item(item)

    # --- janela compacta (modo remoto) ------------------------------------------
    def enter_compact(self) -> None:
        """Vira uma janela pequena, sempre visível, no canto da tela, e devolve o foco
        ao programa anterior (onde está a apresentação)."""
        if self.cfg.headless or self.compact or not self._window_ready:
            return
        self.compact = True
        self._was_fullscreen = self.fullscreen
        if self.fullscreen:
            self.toggle_fullscreen()
        w, h = COMPACT
        sw, sh = self._screen_px
        cv2.resizeWindow(WINDOW, w, h)
        cv2.moveWindow(WINDOW, sw - w - 24, sh - h - 96)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
        self._pending_focus_return = True   # depois do primeiro quadro desenhado

    def leave_compact(self) -> None:
        if not self.compact:
            return
        self.compact = False
        self._pending_focus_return = False
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 0)
        cv2.resizeWindow(WINDOW, *WINDOWED)
        sw, sh = self._screen_px
        cv2.moveWindow(WINDOW, max((sw - WINDOWED[0]) // 2, 0), max((sh - WINDOWED[1]) // 2, 0))
        if self._was_fullscreen:
            self.toggle_fullscreen()

    def toggle_fullscreen(self) -> None:
        if self.compact:
            return
        self.fullscreen = not self.fullscreen
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        if not self.fullscreen:
            cv2.resizeWindow(WINDOW, *WINDOWED)

    def render_size(self) -> tuple[int, int]:
        if self.compact:
            return COMPACT
        if not self.fullscreen:
            return WINDOWED
        w, h = self._screen_px
        if w > MAX_RENDER_W:   # renderiza no máximo em 1080p; o OpenCV amplia
            h, w = int(h * MAX_RENDER_W / w), MAX_RENDER_W
        return w, h

    # --- gestos ----------------------------------------------------------------
    def process_gestures(self, obs, t, aspect, frame_t_capture) -> None:
        now = time.perf_counter()
        events = []
        if obs is None:
            for det in (self.pinch, self.swipe, self.fist):
                events += det.lost(t)
            self.dwell.reset()
            self._need_release = False
        else:
            pts = obs.landmarks
            if self.screen in ("video", "library"):
                events += self.pinch.update(pts, t, aspect)
            if self.screen in ("presentation", "library"):
                # Swipe usa os landmarks crus: o filtro 1€ atrasa o pico do movimento.
                events += self.swipe.update(getattr(obs, "raw", pts), t, aspect)
            if self.screen != "library":
                events += self.fist.update(pts, t, aspect)

        if self.screen == "library":
            if self._need_release:
                if not self.pinch.active:
                    self._need_release = False
            else:
                x = self.pinch.point[0] if self.pinch.point else None
                if self.dwell.update(self.pinch.active, x, t):
                    self.metrics.log("library", "dwell_open", now - frame_t_capture)
                    self.open_item(self.library.items[self.selected])
                    return

        for ev in events:
            if ev.kind != "pinch_move":
                self.recent.append(ev.kind)
                self.metrics.log(self.screen, ev.kind, value=round(ev.value, 3))
            if ev.kind == "fist_hold":
                self.metrics.log(self.screen, "back", time.perf_counter() - frame_t_capture)
                self.back_to_library()
                return
            if self.screen == "library":
                if ev.kind in ("swipe_next", "swipe_prev"):
                    self.move_selection(1 if ev.kind == "swipe_next" else -1)
                    self.metrics.log("library", "select", time.perf_counter() - frame_t_capture,
                                     index=self.selected)
                continue
            mode = self.video if self.screen == "video" else self.presentation
            if mode is None:
                continue
            if ev.kind == "pinch_start":
                self.grabbed_once = True
            for c in mode.handle(ev, now):
                latency = time.perf_counter() - frame_t_capture
                kind = c.pop("command")
                self.metrics.log(self.screen, kind, latency, **c)
                if kind == "scrub_task":
                    self.notify(f"Tarefa: erro de {c['error_s']:.2f} s em {c['duration_s']:.1f} s")
        self.recent = self.recent[-20:]

    # --- teclado ---------------------------------------------------------------
    def handle_key(self, key: int, now: float) -> bool:
        """Retorna False para sair."""
        if key == -1:
            return True
        k = key & 0xFF if key < 256 else -1
        ch = chr(k).lower() if 0 <= k < 256 else ""
        if self.picker is not None:
            self.picker_key(key, ch, k)
            return True
        if ch == "q":
            return False
        if ch == "w":
            self.open_picker()
        elif ch == "h":
            self.show_help = not self.show_help
        elif ch == "f":
            self.toggle_fullscreen()
        elif ch == "c":
            self.show_camera = not self.show_camera
        elif ch == "d":
            self.show_diag = not self.show_diag
        elif ch == "k":
            self.cfg.tracker.use_filter = not self.cfg.tracker.use_filter
            self.notify(f"Filtro 1€ {'ligado' if self.cfg.tracker.use_filter else 'desligado'}")
        elif ch == "o":
            self.open_file_dialog()
        elif k == 27 or k == 8:   # Esc / Backspace
            if self.show_help:
                self.show_help = False
            elif self.screen != "library":
                self.back_to_library()
            elif self.fullscreen:
                self.toggle_fullscreen()
        elif self.screen == "library":
            if key in KEY_RIGHT:
                self.move_selection(1)
            elif key in KEY_LEFT:
                self.move_selection(-1)
            elif key in KEY_DOWN:
                self.move_row(1)
            elif key in KEY_UP:
                self.move_row(-1)
            elif k == 13:
                self.open_item(self.library.items[self.selected])
        elif self.screen == "video" and self.video:
            if ch == " ":
                self.video.toggle_play()
            elif key in KEY_RIGHT:
                self.video.step(1.0)
            elif key in KEY_LEFT:
                self.video.step(-1.0)
            elif ch == "t":
                target = self.video.start_task()
                self.metrics.log("video", "task_start", target=round(target, 3))
                self.notify("Leve o vídeo até a marca vermelha e solte a pinça")
        elif self.screen == "presentation" and self.presentation and not self.presentation.send_keys:
            if key in KEY_RIGHT or ch == " ":
                self.presentation.go(1, now)
            elif key in KEY_LEFT:
                self.presentation.go(-1, now)
        return True

    # --- laço ------------------------------------------------------------------
    def run(self) -> int:
        with _FineTimer():
            return self._run()

    def _run(self) -> int:
        cfg = self.cfg
        if not cfg.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, *WINDOWED)
            self._window_ready = True
            if cfg.fullscreen:
                self.toggle_fullscreen()
            if self.presentation is not None and self.presentation.send_keys:
                self.enter_compact()   # aberto direto com --keys
        last_tick = time.perf_counter()
        obs = None
        frame = None
        seq = 0
        # Com webcam e janela, o MediaPipe roda numa thread própria (worker.py). Com
        # vídeo de entrada ou sem janela, tudo segue em sequência, quadro a quadro,
        # para os testes serem reprodutíveis.
        self.worker = None if (cfg.headless or cfg.camera.file) else TrackingWorker(self.camera, self.tracker)
        try:
            while True:
                if self._pending_camera is not None and self._swap_camera():
                    seq = 0
                if self.worker is None:
                    frame = self.camera.read()
                    if frame is None:
                        if cfg.camera.file:
                            break
                        print("[app] Sem quadros da câmera; tentando de novo...")
                        continue
                    obs = self.tracker.process(frame.image, frame.t_media)
                    self._on_tracked(frame, obs)
                else:
                    result = self.worker.poll(seq)
                    if result is not None:
                        seq, frame, obs = result
                        self._on_tracked(frame, obs)
                    elif frame is None:          # ainda sem o primeiro quadro
                        cv2.waitKey(10)
                        continue
                    dark = getattr(self.camera, "dark_for", 0.0)
                    if dark > 3.0 and self.picker is None and time.perf_counter() - self._dark_hint_at > 8.0:
                        self._dark_hint_at = time.perf_counter()
                        self.notify(self._dark_message())

                now = time.perf_counter()
                dt, last_tick = now - last_tick, now
                if self.video:
                    self.video.tick(dt)
                self.metrics.frame(now)
                if cfg.headless:
                    if cfg.max_frames and self.metrics.frames >= cfg.max_frames:
                        break
                    continue

                pm = self.presentation
                if pm is not None and pm.send_keys and now - self._target_checked > 0.4:
                    pm.target = foreground_title()   # mostra quem vai receber as teclas
                    self._target_checked = now
                canvas = self.ui.render(self.state(frame.image, obs, now), self.render_size())
                cv2.imshow(WINDOW, canvas)
                if self._pending_focus_return:
                    self._pending_focus_return = False
                    cv2.waitKey(1)
                    pm.sender.switch_to_previous_window()
                # Ritmo da tela: espera o resto do orçamento do quadro (lendo o teclado).
                wait_ms = max(1, int((FRAME_BUDGET - (time.perf_counter() - now)) * 1000))
                if not self.handle_key(cv2.waitKeyEx(wait_ms), now):
                    break
                if cfg.max_frames and self.metrics.frames >= cfg.max_frames:
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if self.worker is not None:
                self.worker.stop()
            self.close_media()
            self.camera.release()
            self.tracker.close()
            self.metrics.close()
            if not cfg.headless:
                cv2.destroyAllWindows()
            print(self.metrics.summary())
            if self.worker is not None:
                print(f"Tracking: {self.worker.mean_fps:.1f} FPS médio · câmera: {self.camera.fps:.0f} FPS")
        return 0

    def _on_tracked(self, frame, obs) -> None:
        """Um quadro novo foi rastreado: atualiza os gestos com o horário dele."""
        h, w = frame.image.shape[:2]
        self.process_gestures(obs, frame.t_media, w / h, frame.t_capture)

    def state(self, camera_img, obs, now) -> UIState:
        return UIState(
            screen=self.screen, camera=camera_img, obs=obs, pinch=self.pinch, swipe=self.swipe,
            fist=self.fist, dwell=self.dwell, gcfg=self.cfg.gestures, now=now, fps=self.metrics.fps,
            latency_ms=self.metrics.last_latency_ms, library=self.library, selected=self.selected,
            video=self.video, presentation=self.presentation, show_camera=self.show_camera,
            show_diag=self.show_diag and not self.compact, show_help=self.show_help and not self.compact,
            filter_on=self.cfg.tracker.use_filter, compact=self.compact,
            toast=self.toast, grabbed_once=self.grabbed_once,
            camera_label=getattr(self.camera, "mode", ""), recent=self.recent,
            camera_name=getattr(self.camera, "name", ""), picker=self.picker,
            track_fps=self.worker.fps if self.worker is not None else self.metrics.fps,
            cam_fps=self.camera.fps,
        )


class _FineTimer:
    """No Windows, o relógio do sistema só acorda o programa a cada ~15,6 ms, então cada
    cv2.waitKey(1) custava quase 16 ms e prendia a tela em ~35 FPS. timeBeginPeriod(1)
    pede resolução de 1 ms enquanto o app está aberto (e é desfeito ao sair)."""

    def __enter__(self):
        self._on = False
        if os.name == "nt":
            try:
                import ctypes
                self._on = ctypes.windll.winmm.timeBeginPeriod(1) == 0
            except Exception:
                pass
        return self

    def __exit__(self, *exc):
        if self._on:
            import ctypes
            ctypes.windll.winmm.timeEndPeriod(1)
        return False


def run(cfg: AppConfig) -> int:
    return App(cfg).run()


def main(argv=None) -> int:
    return run(parse_args(argv))
