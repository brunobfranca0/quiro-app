<div align="center">

# Quiro

**Controle vídeos e apresentações com a mão, pela webcam.**

Feche a pinça para segurar o tempo de um vídeo. Deslize a mão para trocar de slide.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand_Landmarker-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

<img src="docs/screenshots/video.png" alt="Quiro controlando o vídeo de um lançamento de foguete com o gesto de pinça" width="860">

</div>

O nome vem do grego *kheir*, mão (como em quiromancia). Projeto da disciplina
**Visão Computacional e Realidade Misturada** (PUC Minas, 2026), inspirado num demo em que o
autor "controla o tempo" de um vídeo com a mão.

## Rodar em 1 minuto

Precisa de **Windows 10/11**, **webcam** e **Python 3.12** ([python.org](https://www.python.org/downloads/),
marcando *Add python.exe to PATH* na instalação).

1. Baixe o repositório: botão **Code → Download ZIP** (e extraia) ou
   ```powershell
   git clone https://github.com/brunobfranca0/quiro-app.git
   ```
2. Dê dois cliques em **`rodar.bat`**.

Na primeira vez ele cria um ambiente Python e instala as bibliotecas (alguns minutos, precisa de
internet). Depois, abre direto em tela cheia. O passo a passo em texto está em
[COMO_RODAR.txt](COMO_RODAR.txt).

<details>
<summary>Prefere o terminal?</summary>

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m quiro --fullscreen
```

Outras opções: `--video arquivo.mp4`, `--slides arquivo.pdf`, `--keys` (controlar Google Slides
ou PowerPoint), `--help` (todos os limiares ajustáveis).
</details>

## O que dá para fazer

<table>
<tr>
<td width="50%"><img src="docs/screenshots/biblioteca.png" alt="Biblioteca com vídeos e apresentações"></td>
<td width="50%"><img src="docs/screenshots/galeria.png" alt="Galeria de fotos da NASA em tela cheia"></td>
</tr>
<tr>
<td><b>Biblioteca.</b> Deslize a mão para escolher; faça a pinça e segure para abrir.</td>
<td><b>Apresentação.</b> Swipe para a direita ou para a esquerda troca o slide.</td>
</tr>
<tr>
<td><img src="docs/screenshots/relogio-diagnostico.png" alt="Relógio de 24 horas com o painel de diagnóstico"></td>
<td><img src="docs/screenshots/controle-remoto.png" alt="Modo de controle de outro programa"></td>
</tr>
<tr>
<td><b>Relógio e diagnóstico.</b> Um dia inteiro em 1 minuto para girar com a pinça; a tecla
<code>D</code> mostra as grandezas e os limiares que o algoritmo usa.</td>
<td><b>Controlar outro programa.</b> Os swipes viram ← e → no Google Slides ou no PowerPoint.</td>
</tr>
</table>

Vem com seis vídeos curtos no estilo do demo de referência (flor, rosa, cogumelo, lançamento do
Falcon 9, Terra vista da ISS, nuvem lenticular) e uma galeria de fotos da NASA, todos com licença
aberta. A tecla `O` abre seus próprios vídeos, PDFs ou pastas de imagens.

## Gestos

| Onde | Gesto | Ação |
|---|---|---|
| Biblioteca | Deslizar a mão para o lado | escolhe o próximo / anterior |
| Biblioteca | Pinça parada por 0,6 s | abre o item |
| Vídeo | Fechar a pinça e arrastar | avança (direita) ou volta (esquerda) no tempo |
| Vídeo | Abrir a pinça | solta; o vídeo fica onde você deixou |
| Apresentação | Swipe rápido | próximo / anterior slide |
| Qualquer tela | Punho fechado por 1 s | volta à biblioteca |

**Teclado:** setas e Enter navegam · `Esc` volta · `Espaço` reproduz/pausa · `O` abre arquivo ·
`F` tela cheia · `C` câmera · `D` diagnóstico · `H` ajuda · `Q` sai.

## Como funciona

```mermaid
flowchart LR
    A[Webcam<br/>OpenCV] --> B[MediaPipe<br/>Hand Landmarker]
    B -->|21 landmarks| C[Filtro 1€]
    C --> D{Gestos}
    D -->|pinça + Δx| E[Vídeo: scrub]
    D -->|swipe| F[Slides / teclas ← →]
    D -->|punho| G[Voltar à biblioteca]
```

Um único pipeline de visão alimenta todos os modos; só muda o mapeamento gesto → comando.
As medidas usam as coordenadas normalizadas dos 21 pontos da mão, divididas pelo tamanho da mão
(‖p0 − p9‖) para não depender da distância à câmera.

- **Pinça:** d = ‖p4 − p8‖ / ‖p0 − p9‖. Ativa com d < 0,25 e solta com d > 0,35. A faixa entre
  os dois limiares (histerese) impede que o estado fique piscando.
- **Scrub até a borda:** a posição onde a pinça fecha vira a âncora x₀. Levar a mão até a borda
  segura da câmera percorre todo o tempo restante naquele sentido, então o início e o fim do vídeo
  sempre cabem na imagem. A fórmula linear da proposta, t = t₀ + k·(x − x₀)·D, fica em `--scrub linear`.
- **Swipe:** mede o traço inteiro do centro da palma (deslocamento > 18% da largura a mais de
  1 largura/s, em média), com período refratário de 600 ms. Perdas curtas do rastreamento no meio
  do movimento, comuns por causa do borrão, não cancelam o gesto.
- **Punho:** distância média das pontas dos dedos ao punho / tamanho da mão abaixo de 1,15.
- **Robustez:** filtro 1€ contra o tremor, pinça que tolera 0,3 s sem mão, uma mão seguida por
  vez, e câmera em MJPG a até 60 FPS quando a webcam suporta.
- **Desempenho:** o MediaPipe roda numa thread própria, no ritmo da câmera, sempre sobre o
  quadro mais recente; a tela é desenhada a até 60 FPS sem esperar o modelo. O painel `D`
  mostra separados os FPS da câmera, do tracking e da tela.

## Usar com o Google Slides ou o PowerPoint

1. Abra a apresentação no modo de exibição: **Apresentar** no Google Slides (Ctrl+F5) ou **F5** no
   PowerPoint. No editor, as setas não trocam de slide.
2. No Quiro, abra **Controlar outro programa** (ou rode com `--keys`). Ele vira uma janelinha da
   câmera no canto da tela e devolve o foco à apresentação.
3. Se a janelinha pedir, clique uma vez nos slides. A barra mostra para onde as teclas vão.

Para abrir um `.pptx` dentro do Quiro, exporte como PDF e use a tecla `O`.

## Estrutura

```
quiro/             código: câmera, tracking, gestos, modos, interface
media/             vídeos, galeria de fotos e créditos
models/            modelo de mão do MediaPipe (hand_landmarker.task)
tests/             testes da lógica de gestos e da navegação (sem câmera)
tools/             avaliação: resumo dos logs e gravação da câmera
docs/              capturas de tela e a proposta original do projeto
rodar.bat          instala na primeira vez e abre o programa
```

## Avaliação

Cada execução grava `logs/session_*.csv` com eventos e latências, e imprime um resumo ao sair.
As metas da proposta são ≥ 25 FPS, latência gesto → ação < 150 ms, ≥ 90% de acerto e ≤ 1 falso
disparo por minuto.

- `tools/summarize_logs.py` consolida as sessões; `--free-move` calcula falsos disparos por minuto.
- A tecla `T` no vídeo inicia a tarefa "leve o vídeo até o instante X" e registra o erro.
- `tools/record_camera.py` grava a webcam para repetir testes com `--camera-file`.

Testes automáticos (não precisam de câmera):

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Créditos

- Vídeos e fotos: Wikimedia Commons, em domínio público ou CC BY. Autores e links em
  [media/CREDITS.md](media/CREDITS.md); o crédito também aparece na tela durante a reprodução.
- Modelo de mão: [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), Google (Apache 2.0).
- Inspiração: demo *"I created a way to control time"*, de @_lifeofcg.
- Proposta original do projeto: [docs/proposta/](docs/proposta/).

**Autores:** Bruno Felipe Barretto de França e Martha Evangelista de Brito.

Código sob a [licença MIT](LICENSE).
