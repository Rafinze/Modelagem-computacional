# Detecção e análise espaço-temporal de plumas em vídeo

Trabalho da disciplina **Modelagem Computacional** (UNIFESP, Profa. Raquel Lobosco).

O pipeline faz o seguinte:
- detecta a pluma com **YOLO** e a segmenta com **SAM** (ou GrabCut);
- mede os atributos visuais da pluma e acompanha sua evolução no tempo, compensando o movimento da câmera;
- cruza o deslocamento observado com o vento do **ERA5**;
- liga a imagem à física pela **Lei de Beer-Lambert** e pelo **modelo de pluma gaussiana**.

Um vídeo **sintético**, gerado a partir do próprio modelo físico, serve de gabarito para medir o erro de cada etapa.

```
vídeo ──► quadros + UTC ──► YOLO ──► SAM ──► atributos ──► rastreamento ──► Δc (px/s)
            (metadados)                         │          (câmera compensada)    │
                                                ▼                                 ▼
                                      Beer-Lambert: τ = -ln(I/I0)        ERA5 u10,v10 → vento
                                      perfis gaussianos → σ(x) = a·x^b   projetado na imagem
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/pluma/` | código (um módulo por etapa, ver tabela abaixo) |
| `configs/` | `default.yaml` (vídeo real), `synthetic.yaml` (verificação), `video01_provisorio.yaml` |
| `data/metadata/` | metadados de cada vídeo (local, data, hora, câmera) |
| `data/raw/` | vídeos originais (fora do git) |
| `docs/` | [metodologia e equações](docs/metodologia.md), [como obter, documentar e anotar o vídeo](docs/video_e_anotacao.md) |
| `outputs/<video>/` | tabelas (CSV/JSON), figuras e `relatorio.md` gerado automaticamente |
| `runs/` | registro de cada execução: `config.yaml` + `run.json` + `experimentos.csv` |
| `tests/` | testes automatizados (`pytest`) |

| Módulo | Seção do guia | O que faz |
|---|---|---|
| `metadata.py`, `frames.py` | 3, 5 | metadados, conversão para UTC, extração de quadros com carimbo de tempo |
| `dataset.py` | 4 | divisão treino/val/teste **por grupo** (vídeo, bloco temporal, cenário) |
| `train.py`, `detect.py` | 6 | treino e avaliação do YOLO; YOLOE zero-shot só para pré-anotação |
| `segment.py`, `features.py` | 7 | SAM/GrabCut a partir das caixas; área, largura, altura, centroide, orientação |
| `camera_motion.py`, `tracking.py` | 8 | movimento da câmera (ORB + RANSAC), associação húngara, Δc, lacunas |
| `era5.py`, `wind.py` | 9 | ERA5 (CDS ou Open-Meteo), convenções u/v, projeção do vento na imagem |
| `beer_lambert.py` | extra | profundidade óptica, perfis transversais, ajuste σ(x) |
| `superres.py` | 5 | experimento com Real-ESRGAN × bicúbica × baixa resolução |
| `synthetic.py` | verificação | vídeo e dataset sintéticos com gabarito |
| `explog.py`, `report.py` | 10 | registro de experimentos e relatório |

## Como rodar

O código foi testado com Python 3.13 em CPU (Windows).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest -q
```

### 1. Verificação com o vídeo sintético (cerca de 15 min em CPU)

```powershell
python -m pluma synthetic --config configs/synthetic.yaml --n-images 400
python -m pluma dataset   --config configs/synthetic.yaml
python -m pluma train     --config configs/synthetic.yaml
python -m pluma run       --config configs/synthetic.yaml
python -m pluma superres  --config configs/synthetic.yaml
```

### 2. Vídeo real

1. Coloque o vídeo em `data/raw/` e preencha `data/metadata/video_metadata.yaml`: **local, data,
   hora, fuso** e, se possível, a direção da câmera. Ver [docs/video_e_anotacao.md](docs/video_e_anotacao.md).
2. Extraia os quadros e gere a pré-anotação:
   ```powershell
   python -m pluma extract
   python -m pluma pre-annotate
   ```
3. Revise as caixas num anotador (CVAT, Label Studio ou Roboflow) e salve em
   `data/annotations/<video>/labels/`. Para ~10 quadros, salve também máscaras em `.../masks/`.
4. Baixe o D-Fire, monte o dataset e treine:
   ```powershell
   python -m pluma dataset --dfire data/external/dfire
   python -m pluma train
   ```
5. Rode o pipeline completo e o experimento de super-resolução:
   ```powershell
   python -m pluma run
   python -m pluma superres
   ```

Cada etapa também pode ser chamada sozinha: `extract`, `detect`, `segment`, `track`, `era5`,
`beer-lambert`, `superres`, `evaluate` e `report`.

## Resultados

### Verificação com o vídeo sintético (gabarito conhecido)

Relatório completo em [outputs/synthetic/relatorio.md](outputs/synthetic/relatorio.md). As tabelas
de validação são geradas por `python scripts/validar_sintetico.py`.

| Etapa | Resultado | Gabarito / referência |
|---|---|---|
| Detector YOLOv8n (teste agrupado por cenário, 60 imagens) | mAP50 = 1,00; mAP50-95 = 0,79; P = 0,99; R = 1,00 | — |
| Detecção no vídeo (120 quadros) | P = R = 1,00; IoU médio das caixas = 0,88 | máscara verdadeira |
| Segmentação MobileSAM × GrabCut | IoU 0,64 × **0,86** | máscara verdadeira |
| Compensação da câmera (erro médio da posição) | 0,26 px (x), 0,10 px (y) | 5,4 / 6,9 px sem compensação |
| Deslocamento líquido do centroide | +155 px para a direita, em 8 s | a pluma avança para a direita |
| Vento × deslocamento | concordância de sinal 0,81 → **compatível** | vento de oeste, câmera apontando para o norte |
| Lei σ(x) = a·x^b com τ verdadeiro | b = **0,749** | b = 0,75 |
| Mesma lei com τ estimado da imagem (pipeline completo) | b = 0,63 a 0,65 | b = 0,75 |
| Super-resolução (redução ×4) | IoU da máscara: baixa resolução 0,90; bicúbica 0,88; Real-ESRGAN 0,73 | resolução original |

Leitura dos resultados:

- **Segmentação:** o SAM tende a recortar só o núcleo denso de uma pluma difusa (razão de área
  de cerca de 0,8). O GrabCut, inicializado pela caixa do YOLO, segue melhor as bordas difusas.
  No vídeo real é preciso revisar as máscaras nos dois casos.
- **Beer-Lambert:** o ajuste de perfis recupera b exatamente quando τ é o verdadeiro. O erro
  aparece na inversão τ = f(I, I₀), e o script de validação separa as duas causas:
  - o núcleo opaco **satura** (τ > 3 é lido como cerca de 2,7);
  - nas caudas, o fundo estimado sob nuvens **superestima** τ (0,07 é lido como 0,12).

  Modelar a radiância própria da fumaça (S) e excluir o núcleo saturado do ajuste sobe b de
  0,45 para cerca de 0,6. Esse é o limite do método com uma única câmera RGB.
- **Super-resolução:** numa pluma de bordas suaves, reduzir a resolução quase não muda o
  resultado. O Real-ESRGAN **piora** a máscara, porque inventa textura nas bordas. Isso confirma
  o alerta do guia: ampliar não recupera detalhe real.

### Vídeo real atual (`data/raw/Video.mp4`): execução provisória

O vídeo atual é uma gravação de tela de uma queimada, filmada com a câmera na mão, sem local,
data e hora. Ele foi rodado com o detector zero-shot (`configs/video01_provisorio.yaml`) só para
exercitar o pipeline. As saídas **não** estão versionadas, porque não são resultado. O que se
observou:

- o YOLOE com o texto "smoke" dá confiança abaixo de 0,15 e caixas do tamanho do quadro. O
  detector real precisa ser treinado (D-Fire e quadros anotados);
- a câmera faz panorâmicas de até 180 px por quadro. Em 14% dos pares a referência precisou ser
  trocada, e a análise de deslocamento perde sentido;
- chamas, um poste e a coloração alterada da gravação de tela confundem a segmentação e o fundo
  usado no Beer-Lambert.

Por isso o vídeo final deve ter **câmera apoiada**, **céu ao fundo** e **local, data e hora**
registrados. Ver [docs/video_e_anotacao.md](docs/video_e_anotacao.md).

## Perguntas de pesquisa e como são respondidas

| Pergunta (guia, seção 2) | Evidência produzida |
|---|---|
| 1. O detector funciona em diferentes condições? | precisão, revocação e mAP no teste agrupado; quadros anotados do vídeo próprio (`evaluate`) |
| 2. A segmentação é consistente? | IoU e Dice contra máscaras de referência; SAM × GrabCut |
| 3. Como área, orientação e centroide variam? | `main_track.csv`, `series_temporais.png`, CV da área, desvio-padrão da orientação |
| 4. O deslocamento é compatível com o vento? | `wind_comparison.json`: concordância de sinal entre Δu e o vento projetado na imagem |
| 5. A super-resolução ajuda? | `superres_resumo.csv`: detecção, IoU e PSNR (baixa resolução × bicúbica × Real-ESRGAN) |

## Limitações (resumo)

- Todas as medidas são **aparentes** (em pixels). Sem calibração da câmera não há metros nem m/s.
- O ERA5 tem resolução de 0,25° e 1 h: descreve a média da célula, não o vento junto à pluma.
- Concordância entre direções é evidência de associação, não de causa.
- O τ de Beer-Lambert é relativo e depende do fundo estimado. Fumaça clara espalha luz.
- Os dados sintéticos verificam o código, não o desempenho em cenas reais.

## Referências

- Ultralytics YOLO e SAM/MobileSAM — https://docs.ultralytics.com
- Kirillov et al. (2023). *Segment Anything*. ICCV.
- Venâncio et al. (2022). *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices* (D-Fire). Neural Computing and Applications.
- Hersbach et al. (2020). *The ERA5 global reanalysis*. QJRMS 146:1999–2049.
- Wang et al. (2021). *Real-ESRGAN*. ICCVW.
- Seinfeld & Pandis. *Atmospheric Chemistry and Physics* — modelo de pluma gaussiana e coeficientes de dispersão.
