"""Consolida os CSVs de logs/ nas métricas do Quadro 6 da proposta.

Uso:
    python tools/summarize_logs.py                 # todas as sessões em logs/
    python tools/summarize_logs.py logs/session_*.csv
    python tools/summarize_logs.py --free-move logs/session_X.csv   # teste de falsos disparos

--free-move: trata a sessão como "movimentação livre sem intenção" e reporta
comandos emitidos por minuto (meta: <= 1/min).
"""
import argparse
import csv
import glob
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRIGGERS = {"pinch_start", "swipe_next", "swipe_prev"}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--free-move", action="store_true")
    a = ap.parse_args()
    files = a.files or sorted(glob.glob(str(ROOT / "logs" / "session_*.csv")))
    if not files:
        print("Nenhum log encontrado em logs/.")
        return

    lat_by_kind: dict[str, list[float]] = {}
    counts = Counter()
    fps = []
    tasks = []
    duration = 0.0
    for f in files:
        rows = load(f)
        if rows:
            duration += float(rows[-1]["t_s"])
        for r in rows:
            if r["kind"] in ("session_start", "session_end"):
                continue
            counts[f"{r['mode']}:{r['kind']}"] += 1
            if r["latency_ms"]:
                lat_by_kind.setdefault(r["kind"], []).append(float(r["latency_ms"]))
            if r["fps"] and float(r["fps"]) > 0:
                fps.append(float(r["fps"]))
            if r["kind"] == "scrub_task":
                tasks.append(json.loads(r["details"]))

    print(f"Sessões: {len(files)} · duração registrada: {duration:.0f} s")
    if fps:
        print(f"FPS (amostrado nos eventos): média {statistics.mean(fps):.1f} · mínimo {min(fps):.1f}  [meta >= 25]")
    for kind, lats in sorted(lat_by_kind.items()):
        print(f"Latência {kind:>10}: mediana {statistics.median(lats):6.1f} ms · n={len(lats)}  [meta < 150 ms]")
    print("Contagem de eventos:")
    for k, v in sorted(counts.items()):
        print(f"  {k:<28} {v}")
    if tasks:
        errs = [t["error_s"] for t in tasks]
        durs = [t["duration_s"] for t in tasks]
        print(f"Tarefa de scrub: n={len(tasks)} · erro médio {statistics.mean(errs):.2f} s "
              f"(máx {max(errs):.2f}) · tempo médio {statistics.mean(durs):.1f} s  [meta erro < 0,5 s]")
    if a.free_move and duration > 0:
        n = sum(v for k, v in counts.items() if k.split(":")[1] in TRIGGERS)
        print(f"Falsos disparos: {n} em {duration / 60:.1f} min = {n / (duration / 60):.2f}/min  [meta <= 1/min]")


if __name__ == "__main__":
    main()
