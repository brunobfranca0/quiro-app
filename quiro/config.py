"""Parâmetros do sistema (valores iniciais da proposta, Seção 5.3).

Todos os limiares são calibráveis; ajuste aqui ou pela linha de comando.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


@dataclass
class CameraConfig:
    index: int | None = None   # None = a última escolhida (tecla W) ou a primeira que mostrar imagem
    width: int = 640           # 640 x 480 para manter >= 25 FPS em CPU
    height: int = 480
    fps: int = 60              # pedido ao driver; ele usa o mais próximo que a câmera suportar
    mirror: bool = True        # imagem espelhada: mover a mão para a direita = direita na tela
    file: str | None = None    # vídeo gravado no lugar da webcam (testes reprodutíveis)


@dataclass
class TrackerConfig:
    model_path: Path = ROOT / "models" / "hand_landmarker.task"
    num_hands: int = 2               # detecta até 2; o tracker segue sempre a mesma
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.4   # um pouco abaixo do padrão: segura a mão em movimentos rápidos
    min_tracking_confidence: float = 0.4
    # Filtro 1€ (Casiez et al., 2012) sobre coordenadas normalizadas [0, 1].
    use_filter: bool = True
    filter_min_cutoff: float = 1.2   # Hz — menor = mais suave quando a mão está parada
    filter_beta: float = 8.0         # maior = menos atraso em movimentos rápidos
    filter_d_cutoff: float = 1.0


@dataclass
class GestureConfig:
    # Pinça: d = ||p4 - p8|| / ||p0 - p9||, com histerese.
    pinch_on: float = 0.25
    pinch_off: float = 0.35
    pinch_grace: float = 0.30        # s sem mão antes de soltar a pinça (perdas curtas do tracking)
    # Scrub.
    #   "edge"   (padrão): a distância até a borda segura vale o resto do vídeo, então
    #            dá para chegar ao início ou ao fim sem a mão sair da câmera;
    #   "linear" (proposta): t = clamp(t0 + k * (x - x0) * D, 0, D).
    scrub_mode: str = "edge"
    scrub_gain: float = 1.5
    scrub_safe_left: float = 0.12    # faixa da imagem onde a mão é rastreada com segurança
    scrub_safe_right: float = 0.88
    scrub_min_room: float = 0.15     # espaço mínimo considerado (pinça começando na borda)
    # Swipe: traço com deslocamento e velocidade média mínimos.
    swipe_velocity: float = 1.0      # larguras/s (média do traço)
    swipe_min_displacement: float = 0.18
    swipe_window: float = 0.35       # s de histórico analisado
    swipe_cooldown: float = 0.60     # s (período refratário)
    swipe_gap: float = 0.25          # s de perda do tracking tolerados no meio do traço
    swipe_return_block: float = 1.0  # s ignorando o movimento de volta, se a mão não parar
    swipe_rearm_velocity: float = 0.4  # |vx| abaixo disso = mão parada


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    video_path: str | None = None
    slides_path: str | None = None
    send_keys: bool = False
    start_mode: str = "library"    # library | video | presentation
    fullscreen: bool = False
    log_dir: Path = ROOT / "logs"
    headless: bool = False
    no_log: bool = False
    max_frames: int | None = None
