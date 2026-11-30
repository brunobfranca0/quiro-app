"""Testes da camada de gestos com landmarks sintéticos (não precisam de câmera)."""
import numpy as np
import pytest

from quiro.config import GestureConfig
from quiro.filters import OneEuroFilter
from quiro.gestures import PinchDetector, SwipeDetector, palm_center, pinch_distance
from quiro.modes.video import DemoVideoSource, VideoMode


def make_hand(cx=0.5, cy=0.5, scale=0.2, pinch_d=0.6):
    """Mão sintética: punho abaixo do centro, ‖p0 − p9‖ = scale, ‖p4 − p8‖ = pinch_d · scale."""
    pts = np.zeros((21, 3))
    pts[:, 0], pts[:, 1] = cx, cy
    pts[0, :2] = (cx, cy + scale / 2)            # punho
    pts[9, :2] = (cx, cy - scale / 2)            # base do dedo médio
    pts[5, :2] = (cx - scale * 0.3, cy - scale * 0.4)
    pts[13, :2] = (cx + scale * 0.3, cy - scale * 0.4)
    pts[17, :2] = (cx + scale * 0.5, cy - scale * 0.2)
    gap = pinch_d * scale
    pts[4, :2] = (cx - scale * 0.6 - gap / 2, cy - scale)
    pts[8, :2] = (cx - scale * 0.6 + gap / 2, cy - scale)
    return pts


def test_pinch_distance_is_scale_invariant():
    near = pinch_distance(make_hand(scale=0.3, pinch_d=0.3))
    far = pinch_distance(make_hand(scale=0.1, pinch_d=0.3))
    assert near == pytest.approx(0.3)
    assert far == pytest.approx(0.3)


def test_pinch_hysteresis():
    det = PinchDetector(GestureConfig())
    seq = [0.6, 0.30, 0.24, 0.30, 0.34, 0.30, 0.36, 0.30, 0.24]
    kinds = []
    for i, d in enumerate(seq):
        kinds.append([e.kind for e in det.update(make_hand(pinch_d=d), i / 30)])
    # 0.30 está na faixa de histerese: não ativa sozinho, nem solta quando ativo.
    assert kinds == [[], [], ["pinch_start"], ["pinch_move"], ["pinch_move"], ["pinch_move"],
                     ["pinch_end"], [], ["pinch_start"]]


def test_pinch_survives_short_tracking_loss():
    det = PinchDetector(GestureConfig())          # pinch_grace = 0,30 s
    det.update(make_hand(pinch_d=0.1), 0.0)
    assert det.lost(0.05) == [] and det.lost(0.2) == []
    assert det.active and det.holding_lost
    # A mão volta: a pinça continua, sem novo pinch_start.
    assert [e.kind for e in det.update(make_hand(pinch_d=0.1), 0.25)] == ["pinch_move"]


def test_pinch_released_after_grace():
    det = PinchDetector(GestureConfig())
    det.update(make_hand(pinch_d=0.1), 0.0)
    assert det.lost(0.1) == []
    assert [e.kind for e in det.lost(0.45)] == ["pinch_end"]
    assert det.lost(0.5) == []


def run_swipe(det, xs, fps=30, t0=0.0):
    events = []
    for i, x in enumerate(xs):
        events += det.update(make_hand(cx=x), t0 + i / fps)
    return events


def test_fast_swipe_right_fires_next_once():
    det = SwipeDetector(GestureConfig())
    xs = [0.3] * 5 + list(np.linspace(0.3, 0.8, 8)) + [0.8] * 10   # 0.5 larg. em ~0.23 s
    ev = run_swipe(det, xs)
    assert [e.kind for e in ev] == ["swipe_next"]


def test_fast_swipe_left_fires_prev():
    det = SwipeDetector(GestureConfig())
    xs = [0.8] * 5 + list(np.linspace(0.8, 0.3, 8)) + [0.3] * 10
    assert [e.kind for e in run_swipe(det, xs)] == ["swipe_prev"]


def test_slow_movement_is_ignored():
    det = SwipeDetector(GestureConfig())
    xs = list(np.linspace(0.2, 0.8, 90))   # 0.6 larg. em 3 s = 0.2 larg./s
    assert run_swipe(det, xs) == []


def test_short_fast_flick_below_min_displacement_is_ignored():
    det = SwipeDetector(GestureConfig())
    xs = [0.5] * 5 + list(np.linspace(0.5, 0.62, 3)) + [0.62] * 10   # rápido, mas só 12%
    assert run_swipe(det, xs) == []


def test_cooldown_blocks_immediate_return():
    det = SwipeDetector(GestureConfig())
    # Swipe para a direita e retorno rápido logo em seguida (dentro de 600 ms).
    xs = [0.3] * 3 + list(np.linspace(0.3, 0.8, 6)) + list(np.linspace(0.8, 0.3, 6))
    assert [e.kind for e in run_swipe(det, xs)] == ["swipe_next"]


def test_two_separate_swipes_both_fire():
    det = SwipeDetector(GestureConfig())
    xs = [0.3] * 3 + list(np.linspace(0.3, 0.8, 6)) + [0.8] * 30 + list(np.linspace(0.8, 0.3, 6)) + [0.3] * 5
    assert [e.kind for e in run_swipe(det, xs)] == ["swipe_next", "swipe_prev"]


def test_palm_center():
    pts = make_hand(cx=0.4, cy=0.6)
    cx, _ = palm_center(pts)
    assert 0.35 < cx < 0.5


def test_scrub_formula_and_clamp():
    src = DemoVideoSource(duration=20.0)
    vm = VideoMode(src, gain=1.5, mode="linear")
    from quiro.gestures import GestureEvent as E
    vm.t = 5.0
    vm.handle(E("pinch_start", 0.0, x=0.5))
    vm.handle(E("pinch_move", 0.1, x=0.6))
    assert vm.t == pytest.approx(5.0 + 1.5 * 0.1 * 20.0)       # 8 s
    vm.handle(E("pinch_move", 0.2, x=0.0))
    assert vm.t == 0.0                                          # clamp em 0
    vm.handle(E("pinch_move", 0.3, x=1.0))
    assert vm.t == pytest.approx(20.0)                          # clamp em D
    vm.handle(E("pinch_end", 0.4))
    assert not vm.grabbed and vm.t == pytest.approx(20.0)       # solta e mantém


def test_regrab_continues_from_current_time():
    vm = VideoMode(DemoVideoSource(duration=20.0), gain=1.5, mode="linear")
    from quiro.gestures import GestureEvent as E
    vm.handle(E("pinch_start", 0, x=0.2)); vm.handle(E("pinch_move", 0, x=0.4)); vm.handle(E("pinch_end", 0))
    assert vm.t == pytest.approx(6.0)
    vm.handle(E("pinch_start", 0, x=0.2)); vm.handle(E("pinch_move", 0, x=0.3)); vm.handle(E("pinch_end", 0))
    assert vm.t == pytest.approx(9.0)


def test_scrub_task_records_error():
    vm = VideoMode(DemoVideoSource(duration=20.0), gain=1.5)
    from quiro.gestures import GestureEvent as E
    target = vm.start_task()
    vm.handle(E("pinch_start", 0, x=0.5))
    vm.t = target + 0.3
    cmds = vm.handle(E("pinch_end", 0))
    task = [c for c in cmds if c["command"] == "scrub_task"][0]
    assert task["error_s"] == pytest.approx(0.3)


def test_one_euro_reduces_jitter_and_tracks_motion():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.2, beta=8.0)
    noisy = 0.5 + rng.normal(0, 0.005, 300)
    out = np.array([f(v, i / 30) for i, v in enumerate(noisy)])
    assert out[30:].std() < noisy[30:].std() / 2          # parado: suaviza
    f.reset()
    ramp = np.linspace(0.2, 0.8, 10)                       # rápido: acompanha
    out = [f(v, i / 30) for i, v in enumerate(ramp)]
    assert abs(out[-1] - 0.8) < 0.05


# --- robustez do swipe ------------------------------------------------------------

def run_swipe_with_gaps(det, xs, gaps, fps=30):
    """Como run_swipe, mas sem mão (rastreamento perdido) nos índices em `gaps`."""
    events = []
    for i, x in enumerate(xs):
        t = i / fps
        events += det.lost(t) if i in gaps else det.update(make_hand(cx=x), t)
    return events


def test_swipe_survives_tracking_loss_mid_stroke():
    det = SwipeDetector(GestureConfig())
    xs = [0.3] * 5 + list(np.linspace(0.3, 0.8, 9)) + [0.8] * 10
    # O borrão do movimento faz o MediaPipe perder a mão em 3 quadros no meio do traço.
    ev = run_swipe_with_gaps(det, xs, gaps={7, 8, 9})
    assert [e.kind for e in ev] == ["swipe_next"]


def test_long_tracking_loss_resets_stroke():
    det = SwipeDetector(GestureConfig())
    xs = [0.3] * 3 + [0.35] * 15 + [0.8] * 5     # some e reaparece longe, depois de 0,5 s
    ev = run_swipe_with_gaps(det, xs, gaps=set(range(3, 18)))
    assert ev == []


def test_moderate_swipe_is_recognized():
    det = SwipeDetector(GestureConfig())
    # 0,30 da largura em 0,27 s (~1,1 larg./s): um swipe "normal", sem exagero.
    xs = [0.4] * 5 + list(np.linspace(0.4, 0.7, 9)) + [0.7] * 10
    assert [e.kind for e in run_swipe(det, xs)] == ["swipe_next"]


def test_consecutive_swipes_same_direction():
    det = SwipeDetector(GestureConfig())
    stroke = list(np.linspace(0.3, 0.8, 7))
    back = list(np.linspace(0.8, 0.3, 30))       # volta devagar (1 s): não dispara
    xs = [0.3] * 3 + stroke + back + stroke + [0.8] * 5
    assert [e.kind for e in run_swipe(det, xs)] == ["swipe_next", "swipe_next"]


def test_swipe_with_jittery_resting_hand():
    det = SwipeDetector(GestureConfig())
    rng = np.random.default_rng(3)
    rest = list(0.4 + rng.normal(0, 0.004, 20))       # mão parada, com tremor do tracking
    xs = rest + list(np.linspace(0.4, 0.7, 9)) + [0.7] * 10
    assert [e.kind for e in run_swipe(det, xs)] == ["swipe_next"]


def test_jitter_alone_never_fires():
    det = SwipeDetector(GestureConfig())
    rng = np.random.default_rng(4)
    xs = list(0.5 + rng.normal(0, 0.006, 300))         # 10 s de mão parada com tremor
    assert run_swipe(det, xs) == []


# --- scrub até a borda -------------------------------------------------------------

def test_edge_scrub_reaches_both_ends_inside_safe_zone():
    from quiro.gestures import GestureEvent as E
    vm = VideoMode(DemoVideoSource(duration=20.0), mode="edge", safe=(0.12, 0.88))
    vm.t = 5.0
    vm.handle(E("pinch_start", 0, x=0.7))          # começa perto da direita
    vm.handle(E("pinch_move", 0, x=0.88))
    assert vm.t == pytest.approx(20.0)             # borda direita = fim, mesmo com pouco espaço
    vm.handle(E("pinch_move", 0, x=0.12))
    assert vm.t == pytest.approx(0.0)              # borda esquerda = início
    vm.handle(E("pinch_move", 0, x=0.7))
    assert vm.t == pytest.approx(5.0)              # de volta à âncora = instante original


def test_edge_scrub_is_monotonic_and_clamped():
    from quiro.gestures import GestureEvent as E
    vm = VideoMode(DemoVideoSource(duration=20.0), mode="edge")
    vm.t = 10.0
    vm.handle(E("pinch_start", 0, x=0.5))
    ts = []
    for x in np.linspace(0.0, 1.0, 50):
        vm.handle(E("pinch_move", 0, x=float(x)))
        ts.append(vm.t)
    assert all(b >= a for a, b in zip(ts, ts[1:]))
    assert ts[0] == 0.0 and ts[-1] == pytest.approx(20.0)


def test_edge_scrub_min_room_at_the_border():
    from quiro.gestures import GestureEvent as E
    vm = VideoMode(DemoVideoSource(duration=20.0), mode="edge", safe=(0.12, 0.88), min_room=0.15)
    vm.handle(E("pinch_start", 0, x=0.87))         # quase sem espaço à direita
    vm.handle(E("pinch_move", 0, x=0.87 + 0.075))  # metade do espaço mínimo
    assert vm.t == pytest.approx(10.0)
