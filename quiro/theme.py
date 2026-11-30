"""Tokens visuais da interface.

Direção: sala de projeção. O conteúdo ocupa a tela inteira; a interface é uma
camada fina por cima, como as marcas de um monitor de vídeo. Neutros puxados para
o azul (tinta), texto quase branco, e um único acento quente (tungstênio) reservado
para o estado "mão no controle": pinça ativa, seleção, contagem de punho.

Cores em BGR (OpenCV).
"""


def hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


INK = hex_bgr("#0B0E13")         # fundo
INK_2 = hex_bgr("#151A22")       # superfícies (cartões, painel)
LINE = hex_bgr("#2B323D")        # filetes
FG = hex_bgr("#ECEEF1")          # texto principal
FG_2 = hex_bgr("#A3ABB7")        # texto secundário
FG_3 = hex_bgr("#6A7380")        # rótulos, dicas
TUNGSTEN = hex_bgr("#F2B544")    # acento: mão no controle
SIGNAL = hex_bgr("#FF5A4E")      # alvo da tarefa de avaliação / alertas
OK = hex_bgr("#7BD389")          # meta atingida (diagnóstico)

# Tipografia (arquivos do Windows; text.py tem fallbacks para Linux/macOS).
# Bahnschrift: grotesca de sinalização no estilo DIN, com eixos de peso e largura.
STYLES = {
    "display": ("bahnschrift.ttf", b"SemiBold SemiCondensed"),
    "title": ("bahnschrift.ttf", b"SemiBold"),
    "label": ("bahnschrift.ttf", b"SemiBold"),
    "numeric": ("bahnschrift.ttf", b"Regular"),
    "numeric-light": ("bahnschrift.ttf", b"Light"),
    "body": ("segoeui.ttf", None),
    "body-strong": ("segoeuib.ttf", None),
}

BASE_W = 1280  # medidas do layout são definidas para 1280 px e escaladas
