"""Grava a webcam em arquivo, para repetir testes com --camera-file.

Uso: python tools/record_camera.py saida.mp4 [--seconds 30] [--camera 0]
Pressione Q para parar antes. A gravação NÃO é espelhada (o app espelha ao ler).
"""
import argparse
import os
import time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        ok, img = cap.read()
        if not ok:
            break
        out.write(img)
        cv2.imshow("Gravando (Q para parar)", cv2.flip(img, 1))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    out.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Salvo em {a.output}")


if __name__ == "__main__":
    main()
