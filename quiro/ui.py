"""Módulo ui: composição da janela.

Três telas, todas com o conteúdo ocupando a janela inteira:
  - biblioteca: fileiras de vídeos e apresentações; desliza para escolher, pinça para abrir;
  - vídeo: quadro em tela cheia, linha do tempo e timecode sobre um degradê no rodapé;
  - apresentação: slide em tela cheia, legenda e contador.
Por cima, camadas opcionais: câmera com landmarks (C), diagnóstico com os limiares (D),
ajuda (H) e avisos curtos.

O layout é descrito para 1280 px de largura e escalado (fator s) para tela cheia.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import GestureConfig
from .gestures import INDEX_TIP, THUMB_TIP, WRIST, DwellSelector, FistDetector, PinchDetector, SwipeDetector
from .hand_tracker import HAND_CONNECTIONS, HandObservation
from .theme import BASE_W, FG, FG_2, FG_3, INK, INK_2, LINE, OK, SIGNAL, TUNGSTEN
from .text import TextLayer, text_width

TRACK_DARK = (52, 47, 43)


@dataclass
class UIState:
    screen: str                     # library | video | presentation
    camera: np.ndarray | None
    obs: HandObservation | None
    pinch: PinchDetector
    swipe: SwipeDetector
    fist: FistDetector
    dwell: DwellSelector
    gcfg: GestureConfig
    now: float
    fps: float = 0.0                # quadros desenhados por segundo (tela)
    track_fps: float = 0.0          # quadros rastreados pelo MediaPipe por segundo
    cam_fps: float = 0.0            # quadros entregues pela câmera por segundo
    latency_ms: float | None = None
    library: object = None
    selected: int = 0
    video: object = None
    presentation: object = None
    show_camera: bool = True
    show_diag: bool = False
    show_help: bool = False
    filter_on: bool = True
    toast: tuple[str, float] | None = None
    grabbed_once: bool = False
    compact: bool = False           # janela pequena do modo remoto
    camera_label: str = ""
    camera_name: str = ""
    picker: dict | None = None      # seletor de câmera (tecla W)
    recent: list[str] = field(default_factory=list)


def fmt_timecode(t: float, fps: float) -> str:
    """Timecode SMPTE (HH:MM:SS:FF), a notação de tempo de edição de vídeo."""
    t = max(t, 0.0)
    total_frames = int(round(t * fps))
    f = total_frames % max(int(round(fps)), 1)
    s = int(t)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{f:02d}"


def br(v, digits: int = 2, sign: bool = False) -> str:
    """Número com vírgula decimal (pt-BR); travessão quando não há valor."""
    if v is None or not np.isfinite(v):
        return "–"
    s = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return s.replace("-", "−").replace(".", ",")


def ellipsize(text: str, max_w: int, size: int, style: str = "body") -> str:
    """Corta o texto com reticências para caber em max_w pixels."""
    if text_width(text, size, style) <= max_w:
        return text
    while text and text_width(text + "…", size, style) > max_w:
        text = text[:-1]
    return text.rstrip(" ·") + "…"


def fmt_duration(t: float | None) -> str:
    if not t:
        return ""
    s = int(round(t))
    return f"{s // 60}:{s % 60:02d}"


class UI:
    def __init__(self):
        self.txt = TextLayer()
        self._scrim_cache: dict = {}
        self._thumb_cache: dict = {}
        self._row_off = [0.0, 0.0]
        self._last_screen = None
        self.W, self.H, self.s = 1280, 720, 1.0

    # ------------------------------------------------------------------ helpers
    def S(self, v: float) -> int:
        return int(round(v * self.s))

    def _scrim(self, img, y0: int, y1: int, a0: float, a1: float):
        """Escurece uma faixa horizontal com degradê vertical de a0 (topo) a a1 (base)."""
        y0, y1 = max(y0, 0), min(y1, img.shape[0])
        if y1 <= y0:
            return
        key = (y1 - y0, img.shape[1], a0, a1)
        m = self._scrim_cache.get(key)
        if m is None:
            ramp = np.linspace(a0, a1, y1 - y0, dtype=np.float32)
            ramp = ramp * ramp * (3 - 2 * ramp) if a1 > a0 else ramp   # suaviza o degradê
            m = ((1.0 - ramp) * 256).astype(np.uint16)[:, None, None]
            self._scrim_cache[key] = m
        roi = img[y0:y1]
        roi[:] = ((roi.astype(np.uint16) * m) >> 8).astype(np.uint8)

    def _panel(self, img, x, y, w, h, alpha=0.86, color=INK_2):
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        block = np.empty_like(roi)
        block[:] = color
        cv2.addWeighted(block, alpha, roi, 1 - alpha, 0, dst=roi)

    def _thumb(self, item, w, h, dim: float):
        key = (id(item), id(item.thumb), w, h, round(dim, 2))
        img = self._thumb_cache.get(key)
        if img is None:
            if item.thumb is None:
                img = np.empty((h, w, 3), np.uint8)
                img[:] = INK_2
            else:
                img = cv2.resize(item.thumb, (w, h), interpolation=cv2.INTER_AREA)
            if dim < 1.0:
                img = cv2.convertScaleAbs(img, alpha=dim)
            if len(self._thumb_cache) > 200:
                self._thumb_cache.clear()
            self._thumb_cache[key] = img
        return img

    # ------------------------------------------------------------------ câmera
    def _camera(self, img, st: UIState, x, y, w, h, label=True):
        if st.camera is None:
            return
        cam = cv2.resize(st.camera, (w, h), interpolation=cv2.INTER_AREA)
        cam = cv2.convertScaleAbs(cam, alpha=0.86, beta=-6)

        def px(p):
            return int(p[0] * w), int(p[1] * h)

        lw = max(1, self.S(1.6))
        vm = st.video if st.screen == "video" else None
        if vm is not None and vm.grabbed and vm.mode == "edge" and vm.x0 is not None:
            lo, hi = vm.safe
            for xv in (lo, hi):
                xx = int(xv * w)
                for yy in range(0, h, self.S(10)):
                    cv2.line(cam, (xx, yy), (xx, min(yy + self.S(5), h)), TUNGSTEN, 1)
            xa = int(vm.x0 * w)
            cv2.line(cam, (xa, 0), (xa, h), FG_2, 1)
        if st.obs is not None:
            pts = st.obs.landmarks
            for a, b in HAND_CONNECTIONS:
                cv2.line(cam, px(pts[a]), px(pts[b]), FG_2, lw, cv2.LINE_AA)
            for p in pts:
                cv2.circle(cam, px(p), max(2, self.S(2.4)), FG, -1, cv2.LINE_AA)
            if st.screen in ("video", "library"):
                active = st.pinch.active
                col = TUNGSTEN if active else FG
                cv2.line(cam, px(pts[THUMB_TIP]), px(pts[INDEX_TIP]), col, max(1, self.S(2)), cv2.LINE_AA)
                for i in (THUMB_TIP, INDEX_TIP):
                    cv2.circle(cam, px(pts[i]), self.S(6), col, max(1, self.S(2)), cv2.LINE_AA)
                    tx, ty = px(pts[i])
                    self.txt.put(str(i), (x + tx + self.S(9), y + ty - self.S(9)), self.S(12), col, "numeric")
            if st.screen in ("presentation", "library"):
                trail = list(st.swipe.trail)
                for i in range(1, len(trail)):
                    k = i / len(trail)
                    c = tuple(int(v * k) for v in FG)
                    cv2.line(cam, px(trail[i - 1][1:]), px(trail[i][1:]), c, max(1, self.S(3)), cv2.LINE_AA)
            if st.fist.progress > 0 and st.screen != "library":
                c = px(pts[WRIST])
                r = self.S(16)
                cv2.ellipse(cam, c, (r, r), -90, 0, 360 * st.fist.progress, TUNGSTEN, max(2, self.S(3)), cv2.LINE_AA)
        img[y:y + h, x:x + w] = cam
        near_edge = st.obs is not None and (
            st.obs.landmarks[:, 0].min() < 0.04 or st.obs.landmarks[:, 0].max() > 0.96)
        cv2.rectangle(img, (x - 1, y - 1), (x + w, y + h), SIGNAL if near_edge else LINE, 2 if near_edge else 1)
        if near_edge:
            self.txt.put("mão na borda da câmera", (x + w // 2, y + h - self.S(10)), self.S(13), SIGNAL,
                         "body-strong", anchor="ms")
        elif st.obs is None:
            # Status dentro da imagem, numa etiqueta própria: não disputa espaço com o rótulo.
            msg = "Procurando mão…"
            size = max(11, self.S(13))
            tw = text_width(msg, size) + self.S(20)
            th = size + self.S(12)
            self._panel(img, x + (w - tw) // 2, y + h - th - self.S(8), tw, th, 0.78, INK)
            self.txt.put(msg, (x + w // 2, y + h - self.S(8) - th // 2), size, FG_2, anchor="mm")
        if label:
            ly = y + h + self.S(8)
            size = max(10, self.S(11))
            right = f"{st.track_fps:.0f} fps"
            left = "CAMERA TRACKING"
            if text_width(left, size, "label", 0.14) + text_width(right, size, "numeric") + self.S(12) > w:
                left = "TRACKING"
            self.txt.put(left, (x, ly), size, FG_3, "label", tracking=0.14)
            self.txt.put(right, (x + w, ly), size, FG_2 if st.track_fps >= 25 else SIGNAL, "numeric", anchor="ra")

    # ------------------------------------------------------------------ biblioteca
    def _library(self, img, st: UIState):
        S, W, H = self.S, self.W, self.H
        img[:] = INK
        mx = S(56)
        self.txt.put("Quiro", (mx, S(44)), S(44), FG, "display")
        self.txt.put("Controle vídeos e apresentações com a mão", (mx, S(100)), S(16), FG_2)

        cw, ch = S(272), S(153)
        if st.show_camera:
            pw, ph = S(168), S(126)
            self._camera(img, st, W - mx - pw, S(20), pw, ph)

        items = st.library.items
        rows = [[i for i, it in enumerate(items) if it.section == sec] for sec in ("Vídeos", "Apresentações")]
        y = S(162)
        gap = S(20)
        for r, idxs in enumerate(rows):
            if not idxs:
                continue
            sec = items[idxs[0]].section
            self.txt.put(sec.upper(), (mx, y), S(13), FG_3, "label", tracking=0.16)
            self.txt.put(str(len(idxs)), (mx + text_width(sec.upper(), S(13), "label", 0.16) + S(10), y),
                         S(13), FG_3, "numeric")
            ry = y + S(28)
            # Rolagem horizontal suave para manter o cartão escolhido visível.
            if st.selected in idxs:
                col = idxs.index(st.selected)
                right = mx + (col + 1) * (cw + gap) - gap
                target = max(0.0, right - (W - mx))
                left = mx + col * (cw + gap)
                if left - self._row_off[r] < mx:
                    target = max(0.0, left - mx)
                if self._last_screen != "library":
                    self._row_off[r] = target   # ao entrar na biblioteca, já mostra o item escolhido
                self._row_off[r] += (max(target, 0) - self._row_off[r]) * 0.3
            off = int(self._row_off[r])
            for col, i in enumerate(idxs):
                it = items[i]
                x = mx + col * (cw + gap) - off
                if x > W or x + cw < 0:
                    continue
                sel = i == st.selected
                self._card(img, st, it, x, ry, cw, ch, sel)
            y = ry + ch + S(80)

        # Rodapé: como usar, sem ícones.
        fy = H - S(26)
        x = mx
        for key, desc in (("Deslize", "para escolher"), ("Pinça e segure", "para abrir"),
                          ("O", "abrir arquivo"), ("W", "câmera"), ("F", "tela cheia"), ("H", "ajuda"), ("Q", "sair")):
            self.txt.put(key, (x, fy), S(14), FG_2, "label", anchor="ls")
            x += text_width(key, S(14), "label") + S(7)
            self.txt.put(desc, (x, fy), S(14), FG_3, anchor="ls")
            x += text_width(desc, S(14), "body") + S(26)

    def _card(self, img, st, it, x, y, w, h, sel):
        S = self.S
        H, W = img.shape[:2]
        if it.kind == "remote":
            thumb = np.empty((h, w, 3), np.uint8)
            thumb[:] = INK_2
            cv2.rectangle(thumb, (S(1), S(1)), (w - S(2), h - S(2)), LINE, 1)
            self.txt.put("←   →", (x + w // 2, y + h // 2), S(40), FG if sel else FG_3, "body", anchor="mm")
        else:
            thumb = self._thumb(it, w, h, 1.0 if sel else 0.62)
            if it.thumb is None:
                self.txt.put("carregando", (x + w // 2, y + h // 2), S(13), FG_3, anchor="mm")
        # Recorte se o cartão sai da janela.
        x0, x1 = max(x, 0), min(x + w, W)
        y1 = min(y + h, H)
        if x1 > x0 and y1 > y:
            img[y:y1, x0:x1] = thumb[:y1 - y, x0 - x:x1 - x]
        badge = fmt_duration(it.duration) if it.kind in ("video", "clock") else (
            f"{it.count} slides" if it.count else "")
        if badge:
            bw = text_width(badge, S(12), "numeric") + S(14)
            self._panel(img, x + w - bw - S(8), y + h - S(28), bw, S(20), 0.75, INK)
            self.txt.put(badge, (x + w - S(8) - bw // 2, y + h - S(18)), S(12), FG, "numeric", anchor="mm")
        if sel:
            t = max(2, S(3))
            cv2.rectangle(img, (x - t, y - t), (x + w + t - 1, y + h + t - 1), TUNGSTEN, t)
            if st.dwell.progress > 0:
                bx = x + int(w * st.dwell.progress)
                cv2.rectangle(img, (x, y + h - S(5)), (bx, y + h), TUNGSTEN, -1)
        style = "body-strong" if sel else "body"
        self.txt.put(ellipsize(it.title, w, S(16), style), (x, y + h + S(14)), S(16), FG if sel else FG_2, style)
        if it.subtitle:
            self.txt.put(ellipsize(it.subtitle, w, S(13)), (x, y + h + S(38)), S(13), FG_3)

    # ------------------------------------------------------------------ vídeo
    def _video(self, img, st: UIState):
        S, W, H = self.S, self.W, self.H
        vm = st.video
        img[:] = vm.frame(W, H)
        src = vm.source
        self._scrim(img, 0, S(170), 0.78, 0.0)
        self._scrim(img, H - S(190), H, 0.0, 0.78)
        mx = S(40)
        self.txt.put(src.title, (mx, S(34)), S(26), FG, "title")
        if src.credit:
            self.txt.put(src.credit, (mx, S(70)), S(14), FG)

        D = max(vm.duration, 1e-6)
        x0, x1 = mx, W - mx
        ty = H - S(72)
        tw = x1 - x0
        thick = S(6) if vm.grabbed else S(3)
        cv2.rectangle(img, (x0, ty - thick // 2), (x1, ty + thick // 2), TRACK_DARK, -1)
        xb = x0 + int(tw * src.buffered)
        cv2.rectangle(img, (x0, ty - thick // 2), (xb, ty + thick // 2), FG_3, -1)
        xp = x0 + int(tw * min(vm.t / D, 1.0))
        played = TUNGSTEN if vm.grabbed else FG
        cv2.rectangle(img, (x0, ty - thick // 2), (xp, ty + thick // 2), played, -1)
        if vm.grabbed:
            xt0 = x0 + int(tw * vm.t0 / D)
            cv2.line(img, (xt0, ty - S(12)), (xt0, ty + S(12)), FG_2, max(1, S(1.5)), cv2.LINE_AA)
            self.txt.put("t₀", (xt0, ty - S(16)), S(14), FG_2, "body", anchor="ms")
        cv2.circle(img, (xp, ty), S(10) if vm.grabbed else S(7), played, -1, cv2.LINE_AA)
        if vm.task_target is not None:
            xt = x0 + int(tw * vm.task_target / D)
            cv2.rectangle(img, (xt - S(2), ty - S(16)), (xt + S(2), ty + S(16)), SIGNAL, -1)
            self.txt.put("ALVO", (xt, ty - S(22)), S(12), SIGNAL, "label", anchor="ms", tracking=0.12)

        by = H - S(30)
        tc = fmt_timecode(vm.t, src.fps)
        self.txt.put(tc, (x0, by), S(22), FG, "numeric", anchor="ls")
        xx = x0 + text_width(tc, S(22), "numeric") + S(10)
        self.txt.put("/ " + fmt_timecode(D, src.fps), (xx, by), S(16), FG_3, "numeric", anchor="ls")
        if hasattr(src, "clock_hour"):
            hr = src.clock_hour(vm.frame_index)
            label = f"{int(hr):02d}:{int(hr % 1 * 60):02d}"
            xx += text_width("/ " + fmt_timecode(D, src.fps), S(16), "numeric") + S(28)
            self.txt.put("HORA", (xx, by), S(12), FG_3, "label", anchor="ls", tracking=0.14)
            self.txt.put(label, (xx + S(44), by), S(22), FG, "numeric", anchor="ls")

        if vm.grabbed and st.pinch.holding_lost:
            state, col = "MÃO PERDIDA · SEGURANDO", SIGNAL
        elif vm.grabbed:
            state, col = "SEGURANDO", TUNGSTEN
        elif vm.playing:
            state, col = "REPRODUZINDO", FG_2
        elif src.buffered < 1.0:
            state, col = f"CARREGANDO {src.buffered:.0%}", FG_3
        else:
            state, col = "PAUSADO", FG_3
        self.txt.put(state, (x1, by), S(13), col, "label", anchor="rs", tracking=0.14)
        if vm.task_result is not None:
            err, dur = vm.task_result
            msg = f"Erro {err:.2f} s em {dur:.1f} s"
            self.txt.put(msg, (x1, by - S(28)), S(14), OK if err < 0.5 else SIGNAL, "numeric", anchor="rs")

        if not st.grabbed_once and not vm.grabbed:
            self.txt.put("Junte polegar e indicador e arraste para os lados", (W // 2, ty - S(52)),
                         S(17), FG_2, anchor="ms")
            self.txt.put("Até a borda da câmera = até o fim do vídeo", (W // 2, ty - S(28)),
                         S(14), FG_3, anchor="ms")

        if st.show_camera:
            pw, ph = S(240), S(180)
            self._camera(img, st, W - mx - pw, S(28), pw, ph)

    # ------------------------------------------------------------------ apresentação
    def _presentation(self, img, st: UIState):
        S, W, H = self.S, self.W, self.H
        pm = st.presentation
        mx = S(48)
        if pm.send_keys:
            img[:] = INK
            self.txt.put("CONTROLE REMOTO", (mx, S(64)), S(13), FG_3, "label", tracking=0.16)
            self.txt.put("Deslize a mão para", (mx, S(92)), S(46), FG, "display")
            self.txt.put("trocar de slide", (mx, S(146)), S(46), FG, "display")
            body = [
                "Deixe a apresentação em modo de exibição (no Google Slides,",
                "botão Apresentar; no PowerPoint, F5) e clique nela. O Quiro",
                "fica num canto da tela e envia ← e → ao programa em foco.",
            ]
            for i, line in enumerate(body):
                self.txt.put(line, (mx, S(226) + i * S(28)), S(18), FG_2)
            self.txt.put(str(pm.sent), (mx, S(420)), S(96), FG, "numeric-light", anchor="ls")
            self.txt.put("teclas enviadas", (mx + text_width(str(pm.sent), S(96), "numeric-light") + S(14), S(420)),
                         S(18), FG_3, anchor="ls")
            if pm.last_sent and st.now - pm.last_sent_at < 0.6:
                arrow = "→" if pm.last_sent == "right" else "←"
                self.txt.put(arrow, (mx, S(530)), S(72), TUNGSTEN, "body", anchor="ls")
            from .remote import describe_target, is_own_window
            if is_own_window(pm.target) or pm.blocked_at is not None:
                self.txt.put("Clique na janela da apresentação: com o Quiro em foco, as teclas não são enviadas.",
                             (mx, S(600)), S(16), SIGNAL)
            elif pm.target is not None:
                self.txt.put("Enviando para: " + describe_target(pm.target), (mx, S(600)), S(16), FG_2)
            pw, ph = S(480), S(360)
            self._camera(img, st, W - mx - pw, S(64), pw, ph)
            return

        img[:] = pm.frame(W, H, st.now)
        n, i = len(pm.deck), pm.index
        cap = pm.caption
        if cap:
            self._scrim(img, H - S(240), H, 0.0, 0.85)
            self.txt.put(cap.get("title", ""), (mx, H - S(96)), S(38), FG, "display", anchor="ls")
            sub = cap.get("subtitle", "")
            if sub:
                self.txt.put(sub, (mx, H - S(62)), S(18), FG_2, anchor="ls")
            if cap.get("credit"):
                self.txt.put(cap["credit"], (mx, H - S(36)), S(13), FG_3, anchor="ls")
        else:
            self._scrim(img, H - S(90), H, 0.0, 0.55)
        num = f"{i + 1:02d}"
        tot = f" / {n:02d}"
        tw = text_width(tot, S(18), "numeric")
        self.txt.put(tot, (W - mx, H - S(36)), S(18), FG_3, "numeric", anchor="rs")
        self.txt.put(num, (W - mx - tw, H - S(36)), S(28), FG, "numeric", anchor="rs")
        # Posição no deck: filete no rodapé.
        cv2.rectangle(img, (0, H - S(3)), (int(W * (i + 1) / n), H), FG_2, -1)
        if st.show_camera:
            pw, ph = S(200), S(150)
            self._camera(img, st, W - mx - pw, S(28), pw, ph)

    # ------------------------------------------------------------------ camadas
    def _fist_overlay(self, img, st: UIState):
        if st.fist.progress <= 0 or st.screen == "library":
            return
        S, W = self.S, self.W
        label = "Mantenha o punho fechado para voltar"
        w = text_width(label, S(15)) + S(64)
        x, y = (W - w) // 2, S(24)
        self._panel(img, x, y, w, S(44), 0.88)
        c = (x + S(24), y + S(22))
        cv2.circle(img, c, S(11), LINE, max(2, S(3)), cv2.LINE_AA)
        cv2.ellipse(img, c, (S(11), S(11)), -90, 0, 360 * st.fist.progress, TUNGSTEN, max(2, S(3)), cv2.LINE_AA)
        self.txt.put(label, (x + S(46), y + S(22)), S(15), FG, anchor="lm")

    def _toast(self, img, st: UIState):
        if not st.toast:
            return
        text, t0 = st.toast
        age = st.now - t0
        if age > 3.0:
            return
        alpha = 1.0 if age < 2.5 else (3.0 - age) / 0.5
        S, W, H = self.S, self.W, self.H
        w = text_width(text, S(15)) + S(36)
        x, y = (W - w) // 2, H - S(150)
        self._panel(img, x, y, w, S(40), 0.9 * alpha)
        self.txt.put(text, (W // 2, y + S(20)), S(15), FG, anchor="mm", alpha=alpha)

    def _meter(self, img, x, y, w, value, lo, hi, marks, color, band=None):
        S = self.S
        h = S(6)
        cv2.rectangle(img, (x, y), (x + w, y + h), TRACK_DARK, -1)

        def X(v):
            return x + int((np.clip(v, lo, hi) - lo) / (hi - lo) * w)

        if band:
            cv2.rectangle(img, (X(band[0]), y), (X(band[1]), y + h), LINE, -1)
        if value is not None and np.isfinite(value):
            base = X(0) if lo < 0 < hi else x
            xv = X(value)
            cv2.rectangle(img, (min(base, xv), y), (max(base, xv), y + h), color, -1)
        for v, label, anchor in marks:
            xm = X(v)
            cv2.line(img, (xm, y - S(4)), (xm, y + h + S(4)), FG_2, 1)
            dx = {"r": -S(4), "l": S(4)}.get(anchor[0], 0)
            self.txt.put(label, (xm + dx, y + h + S(8)), S(12), FG_3, "body", anchor=anchor)

    def _diag(self, img, st: UIState):
        S = self.S
        g = st.gcfg
        x, y, w = S(24), S(110), S(340)
        h = S(452)
        self._panel(img, x, y, w, h, 0.9)
        cv2.rectangle(img, (x, y), (x + w, y + h), LINE, 1)
        ix, iw = x + S(20), w - S(40)
        cy = y + S(20)
        self.txt.put("DIAGNÓSTICO", (ix, cy), S(12), FG_3, "label", tracking=0.16)
        self.txt.put("D fecha", (ix + iw, cy), S(12), FG_3, anchor="ra")

        def row(title, value_txt, value_col, top):
            self.txt.put(title, (ix, top), S(14), FG_2, "label")
            self.txt.put(value_txt, (ix + iw, top - S(4)), S(22), value_col, "numeric", anchor="ra")

        d = st.pinch.d
        cy += S(40)
        row("Pinça · d", br(d) if d is not None and np.isfinite(d) else "–",
            TUNGSTEN if st.pinch.active else FG, cy)
        self.txt.put("‖p4 − p8‖ / ‖p0 − p9‖", (ix, cy + S(20)), S(13), FG_3, "body")
        self._meter(img, ix, cy + S(44), iw, d, 0, 0.8,
                    [(g.pinch_on, f"ativa {br(g.pinch_on)}", "ra"), (g.pinch_off, f"{br(g.pinch_off)} solta", "la")],
                    TUNGSTEN if st.pinch.active else FG_2, band=(g.pinch_on, g.pinch_off))

        cy += S(104)
        vx = st.swipe.vx if st.obs is not None else 0.0
        cooldown = st.swipe.in_cooldown(st.now)
        row("Swipe · vx", br(vx, sign=True), FG_3 if cooldown else FG, cy)
        sub = (f"período refratário {max(g.swipe_cooldown - (st.now - st.swipe.last_fire_t), 0) * 1000:.0f} ms"
               if cooldown else "larguras de quadro por segundo")
        self.txt.put(sub, (ix, cy + S(20)), S(12), FG_3)
        self._meter(img, ix, cy + S(44), iw, vx, -3, 3,
                    [(-g.swipe_velocity, "−" + br(g.swipe_velocity, 1), "ma"), (g.swipe_velocity, "+" + br(g.swipe_velocity, 1), "ma")],
                    FG_3 if cooldown else (TUNGSTEN if abs(vx) > g.swipe_velocity else FG_2))

        cy += S(104)
        r = st.fist.ratio
        row("Punho · curvatura", br(r) if r is not None and np.isfinite(r) else "–",
            TUNGSTEN if st.fist.closed else FG, cy)
        self.txt.put("pontas dos dedos ao punho / escala da mão", (ix, cy + S(20)), S(12), FG_3)
        self._meter(img, ix, cy + S(44), iw, r, 0.6, 2.2, [(st.fist.threshold, br(st.fist.threshold), "ma")],
                    TUNGSTEN if st.fist.closed else FG_2)

        cy += S(100)
        cv2.line(img, (ix, cy - S(14)), (ix + iw, cy - S(14)), LINE, 1)
        resolution = st.camera_label.split(" · ")[0] if st.camera_label else "–"
        stats = [
            ("Câmera", f"{st.cam_fps:.0f} fps", FG),
            ("Tracking", f"{st.track_fps:.0f} fps", OK if st.track_fps >= 25 else SIGNAL),
            ("Tela", f"{st.fps:.0f} fps", FG),
            ("Latência", f"{st.latency_ms:.0f} ms" if st.latency_ms is not None else "–",
             OK if (st.latency_ms or 0) < 150 else SIGNAL),
            ("Filtro 1€", "ligado" if st.filter_on else "desligado", FG),
            ("Imagem", resolution, FG),
        ]
        colw = iw // 3
        for k, (label, val, col) in enumerate(stats):
            sx, sy = ix + (k % 3) * colw, cy + (k // 3) * S(46)
            self.txt.put(label.upper(), (sx, sy), S(11), FG_3, "label", tracking=0.12)
            self.txt.put(val, (sx, sy + S(16)), S(17), col, "numeric")

    def _help(self, img, st: UIState):
        S, W, H = self.S, self.W, self.H
        self._panel(img, 0, 0, W, H, 0.96, INK)
        mx = S(96)
        self.txt.put("Gestos", (mx, S(80)), S(40), FG, "display")
        rows = [
            ("Pinça e arraste", "No vídeo: junte polegar e indicador e mova a mão. Direita avança, esquerda volta."),
            ("Abrir a pinça", "Solta a linha do tempo. O vídeo fica onde você deixou."),
            ("Swipe rápido", "Na apresentação: para a direita, próximo slide; para a esquerda, anterior."),
            ("Pinça e segure", "Na biblioteca: abre o item escolhido."),
            ("Punho fechado", "Segure por 1 segundo para voltar à biblioteca."),
        ]
        y = S(170)
        for name, desc in rows:
            self.txt.put(name, (mx, y), S(18), TUNGSTEN, "label", anchor="ls")
            self.txt.put(desc, (mx + S(210), y), S(17), FG_2, anchor="ls")
            y += S(44)
        self.txt.put("Teclado", (mx, y + S(26)), S(28), FG, "display")
        keys = [("Setas", "escolher, voltar e avançar"), ("Enter", "abrir"), ("Esc", "voltar à biblioteca"),
                ("Espaço", "reproduzir ou pausar"), ("O", "abrir arquivo"), ("F", "tela cheia"),
                ("C", "mostrar câmera"), ("W", "trocar de câmera"), ("D", "diagnóstico"),
                ("T", "tarefa de scrub"), ("K", "filtro 1€"), ("Q", "sair")]
        y += S(102)
        for k, (key, desc) in enumerate(keys):
            cx = mx + (k % 3) * S(340)
            cy = y + (k // 3) * S(34)
            self.txt.put(key, (cx, cy), S(16), FG, "label", anchor="ls")
            self.txt.put(desc, (cx + S(78), cy), S(16), FG_3, anchor="ls")
        self.txt.put("H fecha esta ajuda", (mx, H - S(48)), S(14), FG_3)

    def _picker(self, img, st: UIState):
        """Lista de webcams: setas escolhem, Enter troca, Esc fecha."""
        pk = st.picker
        S, W, H = self.S, self.W, self.H
        items = pk.get("items")
        rows = max(len(items), 1) if items is not None else 1
        row_h = S(50)
        pw, ph = S(600), S(170) + rows * row_h
        x, y = (W - pw) // 2, (H - ph) // 2
        self._panel(img, 0, 0, W, H, 0.6, INK)
        self._panel(img, x, y, pw, ph, 0.97, INK_2)
        cv2.rectangle(img, (x, y), (x + pw, y + ph), LINE, 1)
        self.txt.put("Câmera", (x + S(32), y + S(56)), S(30), FG, "display", anchor="ls")
        top = y + S(84)
        if items is None:
            self.txt.put("Procurando câmeras…", (x + S(32), top + row_h // 2), S(17), FG_2, anchor="lm")
        elif not items:
            self.txt.put("Nenhuma câmera encontrada", (x + S(32), top + row_h // 2), S(17), FG_2, anchor="lm")
        else:
            for k, (index, name) in enumerate(items):
                ry = top + k * row_h
                sel = k == pk["sel"]
                if sel:
                    self._panel(img, x + S(16), ry + S(3), pw - S(32), row_h - S(6), 0.9, LINE)
                    cv2.rectangle(img, (x + S(16), ry + S(3)), (x + S(20), ry + row_h - S(4)), TUNGSTEN, -1)
                if pk.get("busy") == index:
                    tag, tag_col = "abrindo…", TUNGSTEN
                elif index in pk.get("failed", ()):
                    tag, tag_col = "não abriu", SIGNAL
                elif index == pk["current"]:
                    tag, tag_col = "em uso", OK
                else:
                    tag, tag_col = "", FG_3
                self.txt.put(ellipsize(name, pw - S(220), S(18)), (x + S(38), ry + row_h // 2), S(18),
                             TUNGSTEN if sel else FG, anchor="lm")
                self.txt.put(tag, (x + pw - S(36), ry + row_h // 2), S(14), tag_col, anchor="rm")
        self.txt.put("↑ ↓ escolher   ·   Enter usar   ·   Esc fechar", (x + S(32), y + ph - S(34)),
                     S(14), FG_3, anchor="lm")

    # ------------------------------------------------------------------ remoto compacto
    def _compact(self, img, st: UIState):
        """Janela pequena do modo remoto: câmera e uma barra dizendo para onde vão as teclas."""
        from .remote import describe_target, is_own_window
        W, H = self.W, self.H
        pm = st.presentation
        img[:] = INK
        bar = 62
        cw, ch = W, H - bar
        self._camera(img, st, 0, 0, cw, ch, label=False)
        flash = pm.last_sent and st.now - pm.last_sent_at < 0.5
        if flash:
            arrow = "→" if pm.last_sent == "right" else "←"
            self._panel(img, W // 2 - 44, ch // 2 - 40, 88, 80, 0.75, INK)
            self.txt.put(arrow, (W // 2, ch // 2), 56, TUNGSTEN, "body", anchor="mm")
        own = is_own_window(pm.target)
        blocked = pm.blocked_at is not None and st.now - pm.blocked_at < 2.5
        y = ch
        cv2.line(img, (0, y), (W, y), SIGNAL if (own or blocked) else LINE, 2 if (own or blocked) else 1)
        if own or blocked:
            self.txt.put("Clique na apresentação", (14, y + 20), 16, SIGNAL, "body-strong", anchor="lm")
            self.txt.put("as teclas iriam para o próprio Quiro", (14, y + 43), 12, FG_3, anchor="lm")
        else:
            self.txt.put("ENVIANDO PARA", (14, y + 18), 10, FG_3, "label", anchor="lm", tracking=0.14)
            self.txt.put(ellipsize(describe_target(pm.target), W - 110, 15), (14, y + 42), 15, FG, anchor="lm")
        self.txt.put(str(pm.sent), (W - 14, y + 30), 30, FG, "numeric-light", anchor="rm")
        self.txt.put("teclas", (W - 14, y + 52), 10, FG_3, anchor="rm")
        if st.fist.progress > 0:
            c = (W - 24, 24)
            cv2.circle(img, c, 12, LINE, 3, cv2.LINE_AA)
            cv2.ellipse(img, c, (12, 12), -90, 0, 360 * st.fist.progress, TUNGSTEN, 3, cv2.LINE_AA)
        self.txt.put("Esc ou punho: voltar", (10, 10), 11, FG_2, anchor="la")

    # ------------------------------------------------------------------ quadro
    def render(self, st: UIState, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
        self.W, self.H = size
        self.s = self.W / BASE_W
        img = np.empty((self.H, self.W, 3), np.uint8)
        if st.compact and st.presentation is not None and st.presentation.send_keys:
            self.s = 1.0
            self._compact(img, st)
            return self.txt.flush(img)
        if st.screen == "library":
            self._library(img, st)
        elif st.screen == "video":
            self._video(img, st)
        else:
            self._presentation(img, st)
        self._last_screen = st.screen
        self._fist_overlay(img, st)
        if st.show_diag:
            self._diag(img, st)
        self._toast(img, st)
        if st.picker is not None:
            self.txt.flush(img)
            self._picker(img, st)
        elif st.show_help:
            self.txt.flush(img)
            self._help(img, st)
        return self.txt.flush(img)
