"""Testes das telas novas: punho, pinça mantida, biblioteca e navegação por gestos."""
from pathlib import Path

import numpy as np
import pytest

import quiro.app as app_mod
from quiro.config import AppConfig
from quiro.gestures import DwellSelector, FistDetector, curl_ratio
from quiro.media import Library
from quiro.modes.presentation import SlideDeck
from quiro.modes.video import ClockVideoSource
from quiro.ui import br, fmt_timecode
from test_gestures import make_hand

ROOT = Path(__file__).resolve().parent.parent


def make_fist(cx=0.5, cy=0.5, scale=0.2):
    pts = make_hand(cx, cy, scale)
    wrist = pts[0, :2]
    for tip in (8, 12, 16, 20):           # pontas dobradas perto da palma
        pts[tip, :2] = wrist + np.array([0.0, -scale * 0.8])
    return pts


def make_open(cx=0.5, cy=0.5, scale=0.2):
    pts = make_hand(cx, cy, scale)
    wrist = pts[0, :2]
    for k, tip in enumerate((8, 12, 16, 20)):
        pts[tip, :2] = wrist + np.array([(k - 1.5) * scale * 0.3, -scale * 1.9])
    return pts


def test_curl_ratio_separates_fist_from_open_hand():
    assert curl_ratio(make_fist()) < 1.0
    assert curl_ratio(make_open()) > 1.7


def test_fist_must_be_held():
    f = FistDetector(hold=1.0)
    assert f.update(make_fist(), 0.0) == []
    assert f.update(make_fist(), 0.5) == [] and 0.4 < f.progress < 0.6
    assert [e.kind for e in f.update(make_fist(), 1.05)] == ["fist_hold"]
    assert f.update(make_fist(), 1.5) == []          # dispara uma vez só


def test_fist_released_early_does_nothing():
    f = FistDetector(hold=1.0)
    f.update(make_fist(), 0.0)
    f.update(make_open(), 0.6)
    assert f.update(make_fist(), 0.9) == []
    assert f.progress == 0.0


def test_dwell_needs_still_pinch():
    d = DwellSelector(hold=0.6, max_drift=0.06)
    assert not d.update(True, 0.50, 0.0)
    assert not d.update(True, 0.62, 0.4)            # mexeu demais: recomeça
    assert not d.update(True, 0.62, 0.9)
    assert d.update(True, 0.63, 1.05)
    assert not d.update(False, None, 1.1) and d.progress == 0


def test_timecode_and_decimal_comma():
    assert fmt_timecode(75.5, 30) == "00:01:15:15"
    assert br(0.25) == "0,25" and br(-1.2, 1, sign=True) == "−1,2"


def test_clock_covers_a_whole_day():
    c = ClockVideoSource(duration=60, fps=30)
    assert c.clock_hour(0) == 0.0
    assert c.clock_hour(c.frame_count // 2) == pytest.approx(12.0)
    assert c.get_frame(900).shape == (720, 1280, 3)


def test_library_lists_bundled_media():
    lib = Library()
    kinds = [it.kind for it in lib.items]
    assert kinds[0] == "clock" and kinds[-1] == "remote"
    assert sum(k == "video" for k in kinds) >= 6
    assert any(it.title == "Galeria NASA" for it in lib.items)


def test_library_dedupes_and_rejects_pptx():
    lib = Library()
    n = len(lib.items)
    item = lib.add_file(str(ROOT / "media" / "videos" / "flor.webm"))
    assert item.title == "Flor desabrochando" and len(lib.items) == n
    with pytest.raises(ValueError, match="PDF"):
        lib.add_file(str(ROOT / "docs" / "proposta" / "Slides-Proposta-Interface-Gestual-MediaPipe.pptx"))


def test_gallery_deck_has_captions():
    deck = SlideDeck.load(ROOT / "media" / "slides" / "Galeria NASA")
    assert len(deck) == 8 and deck.photo
    assert deck.captions[0]["title"] == "Nascer da Terra"


class _FakeCamera:
    def __init__(self, cfg):
        pass

    def read(self):
        return None

    def release(self):
        pass


class _FakeTracker:
    def __init__(self, cfg):
        pass

    def close(self):
        pass


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(app_mod, "Camera", _FakeCamera)
    monkeypatch.setattr(app_mod, "HandTracker", _FakeTracker)
    cfg = AppConfig()
    cfg.no_log = True
    return app_mod.App(cfg)


class _Obs:
    def __init__(self, pts):
        self.landmarks = pts


def feed(app, frames, t0=0.0, fps=30):
    t = t0
    for pts in frames:
        app.process_gestures(_Obs(pts) if pts is not None else None, t, 1.0, 0.0)
        t += 1 / fps
    return t


def test_gesture_navigation_library_to_video_and_back(app):
    assert app.screen == "library" and app.selected == 0
    # Swipe para a direita: escolhe o próximo item.
    xs = [0.3] * 3 + list(np.linspace(0.3, 0.8, 6)) + [0.8] * 25
    t = feed(app, [make_open(cx=x) for x in xs])
    assert app.selected == 1
    # Pinça parada por 0,6 s: abre o vídeo escolhido.
    t = feed(app, [make_hand(cx=0.8, pinch_d=0.1)] * 25, t)   # pinça onde a mão parou
    assert app.screen == "video" and app.video.source.title == "Flor desabrochando"
    # Punho mantido por 1 s: volta à biblioteca.
    feed(app, [make_open(cx=0.8)] * 3 + [make_fist(cx=0.8)] * 35, t)
    assert app.screen == "library"


def test_tracker_keeps_following_the_same_hand():
    from quiro.hand_tracker import HandTracker
    tr = HandTracker.__new__(HandTracker)
    tr._last_center, tr._last_seen = np.array([0.3, 0.5]), 1.0
    left = make_hand(cx=0.3, scale=0.15)
    right = make_hand(cx=0.75, scale=0.3)       # maior, mas é a outra mão
    assert tr._choose([right, left], 1.1) == 1
    tr._last_center = None                       # sem histórico: fica com a maior
    assert tr._choose([left, right], 5.0) == 1
