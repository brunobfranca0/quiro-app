"""Controle remoto: envia ← / → ao programa em primeiro plano (PowerPoint, Google Slides, PDF).

As teclas vão para a janela que está em foco no sistema. Por isso:
  - nunca enviamos tecla quando a janela em foco é o próprio Quiro (a tecla voltaria
    para nós e seria lida como um novo comando);
  - mostramos o título da janela que vai receber as teclas, para o usuário conferir;
  - ao entrar no modo remoto, o Quiro vira uma janela pequena, sempre visível,
    e devolve o foco para o programa anterior (Alt+Tab).
"""
import os

OWN_TITLE = "Quiro"


def foreground_title() -> str | None:
    """Título da janela em primeiro plano (Windows); None em outros sistemas."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value
    except Exception:
        return None


def is_own_window(title: str | None) -> bool:
    return title is not None and title.strip() == OWN_TITLE


def describe_target(title: str | None) -> str:
    """Nome curto do programa em foco, para a interface."""
    if title is None:
        return "programa em foco"
    if not title.strip():
        return "área de trabalho"
    t = title
    for app in ("Google Chrome", "Microsoft Edge", "Mozilla Firefox", "Opera", "Brave"):
        if t.endswith(app):
            t = t[: -len(app)].rstrip(" -—")
            if "Google Slides" in t or "Apresentações Google" in t:
                return f"Google Slides ({app.split()[-1]})"
            return f"{t[:40]} ({app.split()[-1]})" if t else app
    if "PowerPoint" in t:
        return "PowerPoint"
    return t[:48]


class KeySender:
    def __init__(self):
        import pyautogui  # dependência opcional, só para o modo remoto
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        self._pg = pyautogui

    def press(self, key: str) -> tuple[bool, str | None]:
        """Envia a tecla se a janela em foco não for o Quiro. Retorna (enviou, título do alvo)."""
        title = foreground_title()
        if is_own_window(title):
            return False, title
        self._pg.press(key)
        return True, title

    def switch_to_previous_window(self) -> None:
        """Alt+Tab: volta para o programa que estava em uso antes do Quiro."""
        self._pg.hotkey("alt", "tab")
