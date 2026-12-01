"""Quiro — interface gestual com MediaPipe: controle de vídeo e de apresentações pela mão.

O nome vem do grego kheir (mão), como em quiromancia.
"""
import os

# Media Foundation com transformações de hardware demora segundos para entregar o
# primeiro quadro (ou entrega preto) em várias webcams. Precisa vir antes do import do cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
