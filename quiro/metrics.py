"""Métricas de avaliação (Seção 6): FPS, latência gesto → ação e log de eventos.

Cada sessão grava logs/session_AAAAMMDD_HHMMSS.csv com uma linha por evento de
gesto/comando, e imprime um resumo ao sair. Use tools/summarize_logs.py para
consolidar várias sessões.
"""
import csv
import json
import statistics
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path


class Metrics:
    def __init__(self, log_dir: Path, enabled: bool = True):
        self.enabled = enabled
        self._frame_times: deque[float] = deque()   # janela de 60 s
        self.fps = 0.0
        self.frames = 0
        self.t_begin = time.perf_counter()
        self.latencies_ms: list[float] = []
        self.counts: Counter[str] = Counter()
        self.last_latency_ms: float | None = None
        self.path = None
        if enabled:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            self.path = log_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._fh = open(self.path, "w", newline="", encoding="utf-8")
            self._csv = csv.writer(self._fh)
            self._csv.writerow(["t_s", "mode", "kind", "latency_ms", "fps", "details"])
            self.log("-", "session_start")

    def frame(self, now: float) -> None:
        self.frames += 1
        self._frame_times.append(now)
        while self._frame_times and self._frame_times[0] < now - 60.0:
            self._frame_times.popleft()
        # FPS instantâneo suavizado pelo último ~1 s.
        recent = [t for t in self._frame_times if t >= now - 1.0]
        if len(recent) >= 2:
            self.fps = (len(recent) - 1) / (recent[-1] - recent[0])

    @property
    def fps_60s(self) -> float:
        ft = self._frame_times
        return (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) >= 2 and ft[-1] > ft[0] else 0.0

    def log(self, mode: str, kind: str, latency_s: float | None = None, **details) -> None:
        if not kind.startswith("session_"):
            self.counts[f"{mode}:{kind}"] += 1
        lat_ms = None
        if latency_s is not None:
            lat_ms = latency_s * 1000.0
            self.latencies_ms.append(lat_ms)
            self.last_latency_ms = lat_ms
        if self.enabled:
            self._csv.writerow([
                f"{time.perf_counter() - self.t_begin:.3f}", mode, kind,
                f"{lat_ms:.1f}" if lat_ms is not None else "",
                f"{self.fps:.1f}", json.dumps(details, ensure_ascii=False) if details else "",
            ])
            self._fh.flush()

    def summary(self) -> str:
        elapsed = time.perf_counter() - self.t_begin
        lines = [
            f"Duração: {elapsed:.1f} s · quadros: {self.frames} · FPS médio: "
            f"{self.frames / elapsed if elapsed > 0 else 0:.1f} (últimos 60 s: {self.fps_60s:.1f})",
        ]
        if self.latencies_ms:
            lines.append(
                f"Latência gesto→ação: mediana {statistics.median(self.latencies_ms):.1f} ms · "
                f"p95 {sorted(self.latencies_ms)[int(0.95 * (len(self.latencies_ms) - 1))]:.1f} ms "
                f"({len(self.latencies_ms)} comandos)"
            )
        if self.counts:
            lines.append("Eventos: " + ", ".join(f"{k}={v}" for k, v in sorted(self.counts.items())))
        if self.path:
            lines.append(f"Log: {self.path}")
        return "\n".join(lines)

    def close(self) -> None:
        if self.enabled:
            self.log("-", "session_end", frames=self.frames, fps_60s=round(self.fps_60s, 1))
            self._fh.close()
