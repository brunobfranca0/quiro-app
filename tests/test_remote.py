"""Modo remoto: teclas só vão para outro programa, nunca de volta para o Quiro."""
import pytest

import quiro.app as app_mod
import quiro.remote as remote
from quiro.config import AppConfig
from quiro.gestures import GestureEvent
from quiro.modes.presentation import PresentationMode
from test_app import _FakeCamera, _FakeTracker


class FakePyAutoGUI:
    FAILSAFE = True
    PAUSE = 0.1

    def __init__(self):
        self.pressed = []

    def press(self, key):
        self.pressed.append(key)

    def hotkey(self, *keys):
        self.pressed.append("+".join(keys))


@pytest.fixture
def fake_keys(monkeypatch):
    fake = FakePyAutoGUI()
    monkeypatch.setitem(__import__("sys").modules, "pyautogui", fake)
    return fake


def test_describe_target():
    assert remote.describe_target("Minha aula - Google Slides - Google Chrome") == "Google Slides (Chrome)"
    assert remote.describe_target("Aula.pptx - PowerPoint") == "PowerPoint"
    assert remote.describe_target("") == "área de trabalho"


def test_keys_go_to_other_program(monkeypatch, fake_keys):
    monkeypatch.setattr(remote, "foreground_title", lambda: "Aula - Google Slides - Google Chrome")
    pm = PresentationMode(None, send_keys=True)
    pm.handle(GestureEvent("swipe_next", 1.0), 1.0)
    pm.handle(GestureEvent("swipe_prev", 2.0), 2.0)
    assert fake_keys.pressed == ["right", "left"] and pm.sent == 2


def test_no_keys_when_quiro_has_focus(monkeypatch, fake_keys):
    monkeypatch.setattr(remote, "foreground_title", lambda: remote.OWN_TITLE)
    pm = PresentationMode(None, send_keys=True)
    cmds = pm.handle(GestureEvent("swipe_next", 1.0), 1.0)
    assert fake_keys.pressed == [] and pm.sent == 0
    assert cmds[0]["moved"] is False and pm.blocked_at == 1.0


def test_arrow_keys_in_own_window_do_not_resend(monkeypatch, fake_keys, tmp_path):
    """Antes: a seta enviada voltava para a janela do Quiro e era reenviada em laço."""
    monkeypatch.setattr(app_mod, "Camera", _FakeCamera)
    monkeypatch.setattr(app_mod, "HandTracker", _FakeTracker)
    monkeypatch.setattr(remote, "foreground_title", lambda: "Aula - Google Slides - Google Chrome")
    cfg = AppConfig()
    cfg.no_log = True
    app = app_mod.App(cfg)
    app.open_item(app.library.items[-1])
    assert app.screen == "presentation" and app.presentation.send_keys
    for key in (2555904, 2424832, ord(" ")):        # →, ←, espaço vindos da própria janela
        assert app.handle_key(key, 1.0)
    assert fake_keys.pressed == []
